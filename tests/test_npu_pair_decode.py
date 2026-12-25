"""Host checks for the private opt-in scheduler, not accelerator coverage."""
import asyncio
import os
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from jittor_verl import npu_pair_decode as pair
from jittor_verl.hf_async_rollout import _rollout_actor_runtime_env


class PrivateConvCache(unittest.TestCase):
    def test_pack_only_strided_convolution_state(self):
        packed = SimpleNamespace(is_contiguous=lambda: True)
        state = SimpleNamespace(is_contiguous=lambda: False, contiguous=lambda: packed)
        other = object()
        layer = SimpleNamespace(conv_states=state, recurrent_states=other)
        cache = SimpleNamespace(layers=[SimpleNamespace(), layer, SimpleNamespace(conv_states=None)])
        pair.pack_conv_cache(cache)
        self.assertIs(layer.conv_states, packed)
        self.assertIs(layer.recurrent_states, other)
        pair.pack_conv_cache(cache)
        self.assertIs(layer.conv_states, packed)

    def test_empty_cache_has_no_convolution_state(self):
        pair.pack_conv_cache(SimpleNamespace(layers=[]))
        pair.pack_conv_cache(object())


class PairScheduling(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        env = patch.dict(os.environ, JITTOR_VERL_HF_ASYNC_USE_CACHE="1",
                         JITTOR_VERL_NPU_PAIR_DECODE="1")
        env.start()
        self.addCleanup(env.stop)
        self.s = SimpleNamespace(
            backend="npu", is_teacher_model=False, profiler=None,
            model=SimpleNamespace(config=SimpleNamespace(model_type="qwen3_5")),
            config={"response_length": 32}, global_steps=2,
            _rejecting=False, _model_resident=True, _lock=asyncio.Lock(),
        )
        self.original = AsyncMock(return_value="serial")
        self.generate = pair.build_generate(self.original, None, 0.01)
        self.calls = []

        def decode(server, requests, sample):
            self.assertTrue(server._lock.locked())
            self.calls.append([r.request_id for r in requests])
            return self.calls[-1]

        mock = patch.object(pair, "generate_batch", side_effect=decode)
        self.decode = mock.start()
        self.addCleanup(mock.stop)

    def run_one(self, name, length=4, **opts):
        return self.generate(self.s, name, [1] * length, opts)

    async def test_interleaved_prompts(self):
        results = await asyncio.gather(self.run_one("a"), self.run_one("b", 7),
                                       self.run_one("c"), self.run_one("d", 7))
        self.assertEqual(results, list("abcd"))
        self.assertEqual(self.calls, [["a", "c"], ["b", "d"]])
        self.assertFalse(self.s._npu_pending_pairs)

    async def test_different_limits_and_timeout(self):
        await asyncio.gather(self.run_one("a"), self.run_one("b", max_tokens=3))
        self.assertEqual(self.calls, [["a"], ["b"]])

    async def test_original_scoring_and_sampling(self):
        for opts in ({"prompt_logprobs": 0}, {"temperature": .5}, {"max_tokens": 0},
                     {"top_p": .9}, {"top_k": 4}):
            self.assertEqual(await self.run_one("a", **opts), "serial")
        for attr, value in (("backend", "cuda"), ("is_teacher_model", True),
                            ("profiler", object())):
            with patch.object(self.s, attr, value):
                self.assertEqual(await self.run_one("b"), "serial")
        self.decode.assert_not_called()

    async def test_no_cache_or_disabled(self):
        for key in ("JITTOR_VERL_HF_ASYNC_USE_CACHE", "JITTOR_VERL_NPU_PAIR_DECODE"):
            with patch.dict(os.environ, {key: "0"}):
                self.assertEqual(await self.run_one("a"), "serial")
        self.decode.assert_not_called()

    async def test_generation_error_reaches_both(self):
        self.decode.side_effect = ValueError("missing cache")
        errors = await asyncio.gather(self.run_one("a"), self.run_one("b"), return_exceptions=True)
        self.assertEqual([str(e) for e in errors], ["missing cache"] * 2)
        self.assertFalse(self.s._npu_pending_pairs)

    async def test_reject_stale_weights(self):
        async with self.s._lock:
            a = asyncio.create_task(self.run_one("a"))
            await asyncio.sleep(0)
            self.s.global_steps += 1
        with self.assertRaisesRegex(RuntimeError, "weights changed"):
            await a
        self.decode.assert_not_called()

    async def test_cancellation_releases_slot(self):
        async with self.s._lock:
            owner = asyncio.create_task(self.run_one("a"))
            await asyncio.sleep(0)
            owner.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await owner
        self.assertFalse(self.s._npu_pending_pairs)
        self.assertEqual(await self.run_one("b"), "b")

    async def test_cancelled_peer_is_not_decoded(self):
        async with self.s._lock:
            owner = asyncio.create_task(self.run_one("a"))
            peer = asyncio.create_task(self.run_one("b"))
            await asyncio.sleep(0)
            peer.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await peer
        self.assertEqual(await owner, "a")
        self.assertEqual(self.calls, [["a"]])

    def test_forward_flags_to_npu_only(self):
        for backend in ("npu", "cuda"):
            env = _rollout_actor_runtime_env("0", backend)["env_vars"]
            for key in ("JITTOR_VERL_HF_ASYNC_USE_CACHE", "JITTOR_VERL_NPU_PAIR_DECODE"):
                self.assertEqual(env.get(key), "1" if backend == "npu" else None)
        with patch.dict(os.environ, JITTOR_VERL_NPU_PAIR_DECODE="typo"):
            with self.assertRaisesRegex(ValueError, "PAIR_DECODE"):
                pair.enabled("npu")

    def test_single_last_logit_is_independent(self):
        self.assertFalse(pair.last_logit("npu"))
        with patch.dict(os.environ, JITTOR_VERL_NPU_LAST_LOGIT="1",
                        JITTOR_VERL_NPU_PAIR_DECODE="0"):
            self.assertTrue(pair.last_logit("npu"))
            self.assertFalse(pair.last_logit("cuda"))
            self.assertFalse(pair.last_logit("npu", teacher=True))
            env = _rollout_actor_runtime_env("0", "npu")["env_vars"]
            self.assertEqual(env["JITTOR_VERL_NPU_LAST_LOGIT"], "1")
            self.assertNotIn("JITTOR_VERL_NPU_PAIR_DECODE", env)
            with patch.dict(os.environ, JITTOR_VERL_HF_ASYNC_USE_CACHE="0"):
                self.assertFalse(pair.last_logit("npu"))

    async def test_in_progress_update_rejects_requests(self):
        self.s._updating = True
        with self.assertRaises(RuntimeError):
            await self.run_one("a")
        self.decode.assert_not_called()

class PrivateStateScope(unittest.TestCase):
    def test_flags(self):
        with patch.dict(os.environ, JITTOR_VERL_HF_ASYNC_USE_CACHE="1",
                        JITTOR_VERL_NPU_PAIR_DECODE="1", JITTOR_VERL_NPU_PRIVATE_STATES="1"):
            self.assertEqual(_rollout_actor_runtime_env("0", "npu")["env_vars"]["JITTOR_VERL_NPU_PRIVATE_STATES"], "1")
            self.assertNotIn("JITTOR_VERL_NPU_PRIVATE_STATES", _rollout_actor_runtime_env("0", "cuda")["env_vars"])
            with patch.dict(os.environ, JITTOR_VERL_NPU_PRIVATE_STATES="bad"):
                with self.assertRaises(ValueError):
                    pair.private_state_enabled("npu")

    def test_inference_scope_unwinds_on_failure(self):
        from contextlib import ExitStack

        def torch_causal_conv1d_update():
            raise AssertionError("No convolution expected")

        block = SimpleNamespace(causal_conv1d_update=torch_causal_conv1d_update, layer_idx=0, training=False)
        model = SimpleNamespace(training=False, modules=lambda: [block])
        cache = SimpleNamespace(offloading=False, layers=[SimpleNamespace()])
        api = SimpleNamespace(is_grad_enabled=lambda: False)
        with self.assertRaisesRegex(ValueError, "cancel generation"), ExitStack() as stack:
            pair._bind_private_states(stack, model, cache, api, SimpleNamespace, SimpleNamespace)
            self.assertIsNot(block.causal_conv1d_update, torch_causal_conv1d_update)
            self.assertTrue(callable(cache.update_recurrent_state))
            raise ValueError("cancel generation")
        self.assertIs(block.causal_conv1d_update, torch_causal_conv1d_update)
        self.assertNotIn("update_recurrent_state", vars(cache))
        model.training = True
        with self.assertRaisesRegex(RuntimeError, "inference-only"), ExitStack() as stack:
            pair._bind_private_states(stack, model, cache, api, SimpleNamespace, SimpleNamespace)
