"""Host contract tests and CUDA parity tests for jittor_verl.core_algos_cuda."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from _adapter_boundary import boundary_errors
from jittor_verl import core_algos_cuda
from jittor_verl._common import UnsupportedAdapterVersion

_FAKE_CORE_ALGOS_SRC = """
ADV_ESTIMATOR_REGISTRY = {}

def compute_gae_advantage_return(token_level_rewards, values, response_mask, gamma, lam):
    return ("orig_gae", token_level_rewards, values, response_mask, gamma, lam)

def compute_grpo_outcome_advantage(token_level_rewards, response_mask, index, epsilon=1e-6, norm_adv_by_std_in_grpo=True, config=None):
    return ("orig_grpo", token_level_rewards, response_mask, index, epsilon, norm_adv_by_std_in_grpo)

ADV_ESTIMATOR_REGISTRY["gae"] = compute_gae_advantage_return
ADV_ESTIMATOR_REGISTRY["grpo"] = compute_grpo_outcome_advantage
"""


class TestCoreAlgosCudaHostContracts(unittest.TestCase):
    def test_boundary_only_public_framework_access(self):
        path = Path(core_algos_cuda.__file__)
        self.assertEqual(boundary_errors(path.read_text()), [])

    def test_pack_groups_uniform_ragged_singleton_and_strings(self):
        ng, meta = core_algos_cuda._pack_groups(np.arange(12) // 4, 12)
        self.assertEqual(ng, 3)
        self.assertEqual(meta[:4].tolist(), [0, 4, 8, 12])
        self.assertEqual(meta[4:].tolist(), list(range(12)))

        rag = np.array(["b", "a", "b", "c", "a"], dtype=object)
        ng2, meta2 = core_algos_cuda._pack_groups(rag, 5)
        self.assertEqual(ng2, 3)
        offsets = meta2[:4]
        members = meta2[4:]
        groups = [members[offsets[i]:offsets[i + 1]].tolist() for i in range(3)]
        self.assertEqual(groups, [[0, 2], [1, 4], [3]])

        self.assertIsNone(core_algos_cuda._pack_groups(np.arange(3), 5))

    def _make_module(self, tmpdir):
        src_path = Path(tmpdir) / "core_algos.py"
        src_path.write_text(_FAKE_CORE_ALGOS_SRC)
        mod = types.ModuleType(core_algos_cuda.TARGET_MODULE)
        mod.__file__ = str(src_path)
        mod.torch = types.SimpleNamespace(float32="f32", no_grad=lambda: None)
        exec(compile(_FAKE_CORE_ALGOS_SRC, str(src_path), "exec"), vars(mod))
        root = types.ModuleType("verl")
        root.__version__ = "0.9.1"
        return root, mod, src_path

    def test_patch_verifies_source_replaces_registry_and_aliases_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, mod, src_path = self._make_module(tmpdir)
            orig_gae = mod.compute_gae_advantage_return
            orig_grpo = mod.compute_grpo_outcome_advantage
            alias = types.ModuleType("verl.trainer.alias_fixture")
            alias.compute_gae_advantage_return = orig_gae
            alias.compute_grpo_outcome_advantage = orig_grpo
            digests = core_algos_cuda._function_digests(_FAKE_CORE_ALGOS_SRC)
            file_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()

            def fake_replace(owner, name, value, expected):
                self.assertIs(getattr(owner, name), expected)
                setattr(owner, name, value)

            with (
                mock.patch.dict(sys.modules, {"verl": root, mod.__name__: mod, alias.__name__: alias}),
                mock.patch.object(core_algos_cuda, "SOURCE_SHA256", file_sha),
                mock.patch.object(core_algos_cuda, "FUNCTION_SHA256", digests),
                mock.patch.object(core_algos_cuda, "replace", side_effect=fake_replace),
                mock.patch("jittor_verl._common.replace", side_effect=fake_replace),
            ):
                self.assertTrue(core_algos_cuda.patch_core_algos(mod))
                self.assertFalse(core_algos_cuda.patch_core_algos(mod))
                self.assertIs(mod.ADV_ESTIMATOR_REGISTRY["gae"], mod.compute_gae_advantage_return)
                self.assertIs(mod.ADV_ESTIMATOR_REGISTRY["grpo"], mod.compute_grpo_outcome_advantage)
                self.assertIs(alias.compute_gae_advantage_return, mod.compute_gae_advantage_return)
                self.assertIs(alias.compute_grpo_outcome_advantage, mod.compute_grpo_outcome_advantage)

    def test_wrong_version_sha_or_foreign_owner_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root, mod, src_path = self._make_module(tmpdir)
            digests = core_algos_cuda._function_digests(_FAKE_CORE_ALGOS_SRC)
            file_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()

            # Wrong version
            root.__version__ = "0.9.9"
            with mock.patch.dict(sys.modules, {"verl": root}):
                with self.assertRaises(UnsupportedAdapterVersion):
                    core_algos_cuda.patch_core_algos(mod)

            # Wrong file SHA
            root.__version__ = "0.9.1"
            with mock.patch.dict(sys.modules, {"verl": root}):
                with self.assertRaises(UnsupportedAdapterVersion):
                    core_algos_cuda.patch_core_algos(mod)

            # Foreign owner
            mod.compute_grpo_outcome_advantage = lambda *a, **kw: None
            with (
                mock.patch.dict(sys.modules, {"verl": root}),
                mock.patch.object(core_algos_cuda, "SOURCE_SHA256", file_sha),
                mock.patch.object(core_algos_cuda, "FUNCTION_SHA256", digests),
            ):
                with self.assertRaises(UnsupportedAdapterVersion):
                    core_algos_cuda.patch_core_algos(mod)


@unittest.skipUnless(
    os.environ.get("JITTOR_TORCH_SHIM") == "1",
    "CUDA runtime parity test requires Jittor Torch shim",
)
class TestCoreAlgosCudaRuntimeParity(unittest.TestCase):
    def test_grpo_and_gae_cuda_parity_and_edge_cases(self):
        import jittor as jt
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        jt.flags.use_cuda = 1
        from jittor.compat.module_patcher import install_module_patches, register_module_patch
        import jittor_verl
        jittor_verl.register(register_module_patch)
        install_module_patches()
        from verl.trainer.ppo import core_algos

        orig_grpo = core_algos.compute_grpo_outcome_advantage.__wrapped__
        rng = np.random.default_rng(123)
        B, L = 32, 515  # non-multiple-of-4 width to test scalar tail path too
        rew_np = rng.standard_normal((B, L)).astype(np.float32)
        val_np = rng.standard_normal((B, L)).astype(np.float32)
        msk_np = (rng.random((B, L)) > 0.15).astype(np.float32)
        rew = torch.tensor(rew_np, device="cuda")
        val = torch.tensor(val_np, device="cuda")
        msk = torch.tensor(msk_np, device="cuda")
        msk_bool = torch.tensor(msk_np > 0.5, device="cuda")

        # GRPO: uniform, norm=True/False, bool mask, ragged string keys with singleton
        for norm in (True, False):
            for m in (msk, msk_bool):
                groups = np.arange(B) // 4
                got = core_algos.compute_grpo_outcome_advantage(rew, m, groups, norm_adv_by_std_in_grpo=norm)
                ref = orig_grpo(rew, m, groups, norm_adv_by_std_in_grpo=norm)
                self.assertEqual(got[0].device.type, "cuda")
                self.assertLess(float((got[0] - ref[0]).abs().max().item()), 1e-5)

        rag = np.array([f"uid_{i // 3 if i < B - 1 else 999}" for i in range(B)], dtype=object)
        got = core_algos.compute_grpo_outcome_advantage(rew, msk, rag)
        ref = orig_grpo(rew, msk, rag)
        self.assertLess(float((got[0] - ref[0]).abs().max().item()), 1e-5)

        # GAE: float64 reference parity + mask_sum==0 / mask_sum==1 ValueError
        adv, ret = core_algos.compute_gae_advantage_return(rew, val, msk, 0.99, 0.95)
        self.assertEqual(adv.device.type, "cuda")
        self.assertEqual(ret.device.type, "cuda")
        nextv = np.zeros(B, dtype=np.float64)
        lastg = np.zeros(B, dtype=np.float64)
        adv_np = np.zeros((B, L), dtype=np.float64)
        for t in range(L - 1, -1, -1):
            d = rew_np[:, t] + 0.99 * nextv - val_np[:, t]
            lg_ = d + 0.99 * 0.95 * lastg
            m_t = msk_np[:, t]
            nextv = val_np[:, t] * m_t + (1.0 - m_t) * nextv
            lastg = lg_ * m_t + (1.0 - m_t) * lastg
            adv_np[:, t] = lastg
        ret_ref = adv_np + val_np
        msum = msk_np.sum(dtype=np.float64)
        mean = (adv_np * msk_np).sum(dtype=np.float64) / (msum + 1e-8)
        var = (((adv_np - mean) ** 2) * msk_np).sum(dtype=np.float64) / (msum + 1e-8) * (msum / (msum - 1.0))
        adv_ref = (adv_np - mean) / np.sqrt(var + 1e-8)
        self.assertLess(float(np.max(np.abs(adv.cpu().numpy() - adv_ref))), 1e-4)
        self.assertLess(float(np.max(np.abs(ret.cpu().numpy() - ret_ref))), 1e-4)

        zero_mask = torch.zeros_like(msk)
        with self.assertRaisesRegex(ValueError, "At least one element"):
            core_algos.compute_gae_advantage_return(rew, val, zero_mask, 0.99, 0.95)
        one_mask = torch.zeros_like(msk)
        one_mask[0, 0] = 1.0
        with self.assertRaisesRegex(ValueError, "sum of the mask is one"):
            core_algos.compute_gae_advantage_return(rew, val, one_mask, 0.99, 0.95)


if __name__ == "__main__":
    unittest.main()


def test_registry_rollback_reinstall_partial_failure_and_foreign_owner(monkeypatch):
    """P1-7: ADV_ESTIMATOR_REGISTRY mutations roll back cleanly and respect foreign owners."""
    import importlib
    import types
    from _paths import compat_source
    from jittor_verl import core_algos_cuda as mod

    compat = types.ModuleType("_verl_core_algos_host_compat")
    compat.__path__ = [str(compat_source())]
    monkeypatch.setitem(sys.modules, compat.__name__, compat)
    mp = importlib.import_module(compat.__name__ + ".module_patcher")
    monkeypatch.setitem(sys.modules, "jittor.compat.module_patcher", mp)

    def orig_gae(*a, **kw): return "orig_gae"
    def orig_grpo(*a, **kw): return "orig_grpo"
    def foreign_grpo(*a, **kw): return "foreign"

    fake = types.ModuleType("verl.trainer.ppo.core_algos")
    fake.__file__ = str(Path(__file__).resolve())
    fake.compute_gae_advantage_return = orig_gae
    fake.compute_grpo_outcome_advantage = orig_grpo
    fake.ADV_ESTIMATOR_REGISTRY = {"gae": orig_gae, "grpo": orig_grpo}

    orig_verify_mod = mod._verify_module
    orig_verify_fn = mod._verify_function_owner
    def fake_verify_fn(m, name):
        fn = getattr(m, name)
        done = getattr(fn, "_jittor_verl_core_algos_cuda", None) == mod._PATCH_TAG
        return fn, done
    mod._verify_module = lambda m: None
    mod._verify_function_owner = fake_verify_fn
    try:
        # 1. Install under runtime_hook, then release -> both module attrs and registry restore.
        with mp.runtime_hook("test_verl_reg") as hook:
            assert mod.patch_core_algos(fake) is True
            assert fake.compute_gae_advantage_return is not orig_gae
            assert fake.ADV_ESTIMATOR_REGISTRY["gae"] is fake.compute_gae_advantage_return
            assert fake.ADV_ESTIMATOR_REGISTRY["grpo"] is fake.compute_grpo_outcome_advantage
        mp.release_runtime_hooks("test_verl_reg")
        assert fake.compute_gae_advantage_return is orig_gae
        assert fake.compute_grpo_outcome_advantage is orig_grpo
        assert fake.ADV_ESTIMATOR_REGISTRY["gae"] is orig_gae
        assert fake.ADV_ESTIMATOR_REGISTRY["grpo"] is orig_grpo

        # 2. Reinstall after rollback succeeds cleanly.
        with mp.runtime_hook("test_verl_reg2") as hook:
            assert mod.patch_core_algos(fake) is True
            assert fake.ADV_ESTIMATOR_REGISTRY["grpo"] is fake.compute_grpo_outcome_advantage
            # 3. Foreign overwrite after install is preserved on rollback.
            fake.ADV_ESTIMATOR_REGISTRY["grpo"] = foreign_grpo
        mp.release_runtime_hooks("test_verl_reg2")
        assert fake.ADV_ESTIMATOR_REGISTRY["gae"] is orig_gae
        assert fake.ADV_ESTIMATOR_REGISTRY["grpo"] is foreign_grpo

        # 4. Foreign owner before install is left untouched on install & rollback.
        with mp.runtime_hook("test_verl_reg3") as hook:
            assert mod.patch_core_algos(fake) is True
            assert fake.ADV_ESTIMATOR_REGISTRY["grpo"] is foreign_grpo
        mp.release_runtime_hooks("test_verl_reg3")
        assert fake.ADV_ESTIMATOR_REGISTRY["grpo"] is foreign_grpo

        # 5. Partial installation failure rolls back registry and module attrs cleanly.
        fake.ADV_ESTIMATOR_REGISTRY["grpo"] = orig_grpo
        orig_rba = mod.replace_bound_aliases
        def boom(*a, **kw):
            raise RuntimeError("injected partial failure")
        mod.replace_bound_aliases = boom
        try:
            with mp.runtime_hook("test_verl_fail"):
                try:
                    mod.patch_core_algos(fake)
                    raise AssertionError("expected RuntimeError")
                except RuntimeError:
                    pass
                raise RuntimeError("trigger rollback")
        except RuntimeError:
            pass
        finally:
            mod.replace_bound_aliases = orig_rba
        assert fake.compute_gae_advantage_return is orig_gae
        assert fake.compute_grpo_outcome_advantage is orig_grpo
        assert fake.ADV_ESTIMATOR_REGISTRY["gae"] is orig_gae
        assert fake.ADV_ESTIMATOR_REGISTRY["grpo"] is orig_grpo
    finally:
        mod._verify_module = orig_verify_mod
        mod._verify_function_owner = orig_verify_fn
