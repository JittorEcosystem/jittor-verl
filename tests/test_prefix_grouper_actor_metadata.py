"""Pure stdlib config/shape/source metadata contracts; no Tensor computation."""
from pathlib import Path
import hashlib
import json
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jittor_verl import prefix_grouper_actor as helper

BASE = dict(strategy='fsdp2',model_type='qwen3',attention='sdpa',dynamic=False,
            remove_padding=False,fused=False,sp_size=1,rollout_n=2,
            train_micro=2,infer_micro=2,pad_token_id=0)

class MetadataContracts(unittest.TestCase):
    def test_01_valid_policy_uses_real_scalar_contract(self):
        self.assertEqual(helper.validate_policy(**BASE), {'rollout_n':2,'pad_token_id':0})
    def test_02_architecture_backend_scope_is_explicit(self):
        for key,value in [('strategy','fsdp'),('model_type','qwen3_5'),('attention','eager')]:
            with self.subTest(key=key),self.assertRaises(NotImplementedError):helper.validate_policy(**dict(BASE,**{key:value}))
    def test_03_no_dynamic_remove_pad_fused_or_sp(self):
        for key,value in [('dynamic',True),('remove_padding',True),('fused',True),('sp_size',2)]:
            with self.subTest(key=key),self.assertRaises(NotImplementedError):helper.validate_policy(**dict(BASE,**{key:value}))
    def test_04_complete_real_group_micro_sizes(self):
        for key,value in [('rollout_n',1),('rollout_n',True),('train_micro',1),('infer_micro',3),('pad_token_id',None)]:
            with self.subTest(key=key),self.assertRaises(ValueError):helper.validate_policy(**dict(BASE,**{key:value}))
    def test_05_two_real_uid_groups(self):
        self.assertEqual(helper.group_slices(['a','a','b','b'],2),((0,2),(2,4)))
    def test_06_incomplete_group_is_not_shared_prefix(self):
        for rows in [['a'],['a','a','b'],['a','a','a']]:
            with self.subTest(rows=rows),self.assertRaises(ValueError):helper.group_slices(rows,2)
    def test_07_separated_duplicate_uid_rejected(self):
        with self.assertRaises(ValueError):helper.group_slices(['a','a','b','b','a','a'],2)
    def test_08_uid_metadata_type_is_not_duck_typed(self):
        for rows in [[],[1,1],['a',None],None]:
            with self.subTest(rows=rows),self.assertRaises(ValueError):helper.group_slices(rows,2)
    def test_09_original_dense_shapes(self):
        helper.validate_shapes((4,5),(4,4),(4,4),4)
    def test_10_mismatched_or_empty_shapes_rejected(self):
        for args in [((4,5),(3,4),(3,4),4),((4,5),(4,4),(4,3),4),((4,0),(4,4),(4,4),4),((4,5,1),(4,4),(4,4),4)]:
            with self.subTest(args=args),self.assertRaises(ValueError):helper.validate_shapes(*args)
    def test_11_explicit_opt_in_and_bad_flag(self):
        with patch.dict(os.environ,{},clear=True):self.assertIs(helper.enabled(),False)
        with patch.dict(os.environ,{helper.FLAG:'1'}):self.assertIs(helper.enabled(),True)
        with patch.dict(os.environ,{helper.FLAG:'yes'}),self.assertRaises(ImportError):helper.enabled()
    def test_12_no_framework_import_and_original_formula_untouched(self):
        # Other host fixtures may have already imported their own fake modules.
        # Audit import side effects in a fresh interpreter instead.
        import subprocess
        result = subprocess.run([sys.executable, '-c',
            "import sys; from jittor_verl import prefix_grouper_actor; "
            "assert not any(n == 'torch' or n == 'jittor' or n.startswith(('torch.', 'jittor.')) for n in sys.modules)"],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set(helper.FUNCTION_SOURCES),{
            helper.WORKERS+':TrainingWorker.set_loss_fn',
            helper.ENGINE+':FSDPEngineWithLMHead.prepare_model_inputs',
            helper.ENGINE+':FSDPEngineWithLMHead.prepare_model_outputs'})
        self.assertEqual(len(helper._ENGINE_POLICIES),0)

def test_native_padding_does_not_import_jittor(monkeypatch):
    import types
    class Dense:
        is_nested = False
        ndim = 2
        def to(self, *, device):
            self.target = device
            return self
    native = types.ModuleType("torch")
    native.Tensor = Dense
    monkeypatch.setitem(sys.modules, "torch", native)
    monkeypatch.delitem(sys.modules, "jittor.compat.torch", raising=False)
    value = Dense()
    assert helper._padded_rows(value, 0, "cuda:0") == (value, None)
    assert value.target == "cuda:0"
    assert "jittor.compat.torch" not in sys.modules


def test_jagged_padding_uses_public_frontend_identity(monkeypatch):
    import types
    calls = []
    class Dense:
        pass
    class Values:
        def tolist(self): return [2, 3]
    class Jagged:
        def to(self, *, device):
            calls.append(("device", device))
            return self
        def lengths(self): return Values()
        def to_padded_tensor(self, *, padding):
            calls.append(("padding", padding))
            return "original-public-padded-result"
    torch = types.ModuleType("torch")
    torch.Tensor = Dense
    frontend = types.ModuleType("jittor.compat.torch")
    def owner(module):
        assert module is torch
        calls.append("owner")
        return object()
    frontend.namespace_owner = owner
    frontend.nested_tensor_type = lambda: Jagged
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "jittor.compat.torch", frontend)
    assert helper._padded_rows(Jagged(), -1, "cuda:0") == ("original-public-padded-result", (2, 3))
    assert calls == ["owner", ("device", "cuda:0"), ("padding", -1)]


if __name__=='__main__':unittest.main(verbosity=2)
