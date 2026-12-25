"""HOST completion ordering only: no framework, model values or real device."""
import asyncio
from contextlib import contextmanager
import os
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

from jittor_verl import hf_async_rollout as adapter


def module(name, **items):
    value = ModuleType(name)
    vars(value).update(items)
    return value


class DeviceCompletionError(RuntimeError):
    def __str__(self):
        raise AssertionError("device error must not be formatted")


@contextmanager
def server_fixture(backend, error=None, *, options=None):
    calls = []
    parameters = {"first": object(), "last": object()}
    model = SimpleNamespace(
        eval=lambda: None,
        named_parameters=lambda: list(parameters.items()),
        named_buffers=lambda: [], state_dict=lambda: parameters,
        get_output_embeddings=lambda: None,
        config=SimpleNamespace(tie_word_embeddings=False, eos_token_id=None),
    )
    model.to = lambda target: model
    server = None

    def synchronize():
        calls.append(("sync", backend, server.global_steps))
        if error is not None:
            raise error

    torch = module("torch", float32=object(), device=lambda name: SimpleNamespace(type=name))
    setattr(torch, backend, SimpleNamespace(
        is_available=lambda: True, set_device=lambda index: None,
        synchronize=synchronize,
    ))
    other = "npu" if backend == "cuda" else "cuda"
    setattr(torch, other, SimpleNamespace(synchronize=lambda: (
        _ for _ in ()).throw(AssertionError("wrong device completion"))))
    stubs = {
        "ray": module("ray"), "torch": torch,
        "torch.distributed.device_mesh": module("torch.distributed.device_mesh", DeviceMesh=object),
        "verl.workers.config": module("verl.workers.config", HFModelConfig=object, RolloutConfig=object),
        "verl.workers.rollout.base": module("verl.workers.rollout.base", BaseRollout=object),
        "verl.workers.rollout.replica": module("verl.workers.rollout.replica", RolloutReplica=object),
        "transformers": module("transformers", AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **k: SimpleNamespace(model_type="qwen3_5"))),
        "verl.utils": module("verl.utils", model=module("verl.utils.model", get_hf_auto_model_class=lambda **k: SimpleNamespace(from_pretrained=lambda *a, **k: model))),
    }
    visible = "CUDA_VISIBLE_DEVICES" if backend == "cuda" else "ASCEND_RT_VISIBLE_DEVICES"
    with mock.patch.object(adapter, "_check_source"), mock.patch.dict(sys.modules, stubs), mock.patch.dict(adapter.__dict__, {
        "_CLASSES_READY": False, "_CLASSES_BUILDING": False,
    }), mock.patch.dict(os.environ, {visible: "0"}):
        adapter._ensure_classes()
        server = adapter.HFAsyncServer({
            "config": {"tensor_model_parallel_size": 1, "pipeline_model_parallel_size": 1,
                       "dtype": "float32", "response_length": 1, **(options or {})},
            "model": {"local_path": "offline-public-stub", "path": "", "trust_remote_code": False},
            "visible_device": "0", "backend": backend,
            "rollout_mode": "async", "replica_rank": 0,
        })
        server.global_steps = 3
        yield server, calls


class TestFinishCompletion(unittest.TestCase):
    def test_fixed_response_budget_reaches_worker_but_preserves_model_eos(self):
        config = SimpleNamespace(tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
                                 dtype="float32", response_length=16, seed=46)
        for backend in ("cuda", "npu"):
            for ignore in (True, False):
                config.ignore_eos = ignore
                payload = adapter._server_init_payload(config, SimpleNamespace(path="offline"),
                                                       "async", 0, "0", backend)
                with self.subTest(backend=backend, ignore=ignore), mock.patch.object(
                    adapter, "_model_eos_ids", return_value={248044, 248046}
                ), server_fixture(backend, options=payload["config"]) as (server, _):
                    self.assertEqual(server._eos_ids, {248044, 248046})
                    self.assertEqual(server._stop_ids, set() if ignore else server._eos_ids)

    def test_ignore_eos_does_not_interpret_text_false_as_true(self):
        config = SimpleNamespace(tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
                                 response_length=16, seed=46, ignore_eos="false")
        with self.assertRaisesRegex(ValueError, "ignore_eos"):
            adapter._server_init_payload(config, SimpleNamespace(path="offline"), "async", 0, "0", "cuda")

    def test_cuda_residency_obeys_explicit_rollout_policy(self):
        config = SimpleNamespace(tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
                                 dtype="float32", response_length=16, seed=46)
        for backend, release in (("cuda", False), ("cuda", True), ("npu", False)):
            config.free_cache_engine = release
            payload = adapter._server_init_payload(config, SimpleNamespace(path="offline"),
                                                   "async", 0, "0", backend)
            with self.subTest(backend=backend, release=release), mock.patch.object(
                    adapter, "_move_model_storage") as move, server_fixture(
                    backend, options=payload["config"]) as (server, calls):
                asyncio.run(server.sleep())
                resident = backend == "cuda" and not release
                self.assertEqual(server._model_resident, resident)
                self.assertEqual(move.call_count, 0 if resident else 1)
                asyncio.run(server.wake_up(tags=["weights"]))
                self.assertTrue(server._model_resident)
                self.assertEqual(move.call_count, 0 if resident else 2)
                server._updated_names = {"first", "last"}
                asyncio.run(server.finish_weight_update(global_steps=4))
                self.assertEqual(calls, [("sync", backend, 3)])
                self.assertEqual(server.global_steps, 4)

    def test_complete_stream_waits_before_ack_and_step_publish(self):
        for backend in ("cuda", "npu"):
            with self.subTest(backend=backend), server_fixture(backend) as (server, calls):
                server._updated_names = {"first", "last"}
                self.assertEqual(asyncio.run(server.finish_weight_update(global_steps=4)), 2)
                self.assertEqual(calls, [("sync", backend, 3)])
                self.assertEqual(server.global_steps, 4)

    def test_device_error_propagates_identity_without_new_step(self):
        for backend in ("cuda", "npu"):
            error = DeviceCompletionError()
            with self.subTest(backend=backend), server_fixture(backend, error) as (server, calls):
                server._updated_names = {"first", "last"}
                with self.assertRaises(DeviceCompletionError) as caught:
                    asyncio.run(server.finish_weight_update(global_steps=4))
                self.assertIs(caught.exception, error)
                self.assertEqual(calls, [("sync", backend, 3)])
                self.assertEqual(server.global_steps, 3)

    def test_missing_stream_rejects_before_completion_and_publish(self):
        for backend in ("cuda", "npu"):
            for updated in (set(), {"first"}):
                with self.subTest(backend=backend, count=len(updated)), server_fixture(backend) as (server, calls):
                    server._updated_names = updated
                    with self.assertRaises(RuntimeError):
                        asyncio.run(server.finish_weight_update(global_steps=4))
                    self.assertEqual(calls, [])
                    self.assertEqual(server.global_steps, 3)


if __name__ == "__main__":
    unittest.main()
