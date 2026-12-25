"""Host-only HF weight transport contracts with deferred Ray acknowledgements."""
import asyncio
from contextlib import nullcontext
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from jittor_verl import cuda_weight_transport as transport
from jittor_verl import hf_async_rollout as adapter
from test_hf_async_completion import server_fixture


def test_cuda_mailbox_budget_is_explicit_and_bounded(monkeypatch):
    monkeypatch.delenv("JITTOR_VERL_CUDA_IPC_MIB", raising=False)
    assert transport._mailbox_size() == 16 << 20
    monkeypatch.setenv("JITTOR_VERL_CUDA_IPC_MIB", "128")
    assert transport._mailbox_size() == 128 << 20
    for value in ("0", "-1", "256", "auto"):
        monkeypatch.setenv("JITTOR_VERL_CUDA_IPC_MIB", value)
        with pytest.raises(ValueError, match="JITTOR_VERL_CUDA_IPC_MIB"):
            transport._mailbox_size()


def test_cuda_peers_agree_on_the_allocation_before_transfer(monkeypatch):
    small = ("node", "uuid")
    large = (*small, 128 << 20)
    for local, peer in ((small, large), (large, small)):
        monkeypatch.setattr(transport, "location", lambda: local)
        assert transport.can_send(local)
        assert not transport.can_send(None)
        assert not transport.can_send(("other", "uuid"))
        with pytest.raises(RuntimeError, match="mailbox size mismatch"):
            transport.can_send(peer)


class Weight:
    def __init__(self, values, dtype=np.float32):
        self.dtype = dtype
        self.values = values

    def detach(self):
        return self

    def to(self, device):
        assert device == "cpu"
        return self

    def float(self):
        assert self.dtype == "torch.bfloat16"
        return Weight(self.values, np.float32)

    def numpy(self):
        return np.asarray(self.values, dtype=self.dtype)


class Target:
    def __init__(self, dtype):
        self.dtype = dtype
        self.values = None

    def copy_(self, source):
        assert source.dtype == self.dtype
        self.values = source.copy()


@pytest.fixture
def rollout():
    with server_fixture("cuda") as (server, calls):
        torch = sys.modules["torch"]
        torch.no_grad = nullcontext

        def from_numpy(array):
            assert array.flags.c_contiguous

            def to(*, device, dtype):
                assert device is server.device
                return array.astype(dtype, copy=False)

            return SimpleNamespace(to=to)

        torch.from_numpy = from_numpy
        server._parameters = {"embed": Target(np.float16), "norm": Target(np.float32)}
        server._tied_output_weight = server._parameters["embed"]
        server._buffers = {"count": Target(np.int32), "cache": Target(np.float32)}
        server._persistent_weight_names = {"count"}
        handle = SimpleNamespace(
            begin_weight_update=SimpleNamespace(remote=server.begin_weight_update),
            update_weight=SimpleNamespace(remote=server.update_weight),
            update_weights_batch=SimpleNamespace(remote=server.update_weights_batch),
            finish_weight_update=SimpleNamespace(remote=server.finish_weight_update),
        )
        sender = adapter.HFAsyncServerAdapter.__new__(adapter.HFAsyncServerAdapter)
        sender._server = lambda: handle
        yield sender, server, handle, calls


def test_batch_budget_aliases_and_readonly_values(rollout, monkeypatch):
    sender, server, handle, calls = rollout
    monkeypatch.setattr(adapter, "_WEIGHT_BATCH_BYTES", 12)
    batches = []

    def submit(batch):
        batches.append(batch)
        for _, array in batch:
            array.setflags(write=False)
        return server.update_weights_batch(batch)

    handle.update_weights_batch.remote = submit
    weights = [
        ("lm_head.weight", Weight([1.5, -2.25], "torch.bfloat16")),
        ("model.count", Weight([7], np.int32)),
        ("model.norm", Weight([1, 2, 3, 4])),
        ("cache", Weight([9, 8])),
        ("norm", Weight([5, 6])),
    ]
    asyncio.run(sender.update_weights(iter(weights), global_steps=9))
    assert [[(name, a.nbytes) for name, a in batch] for batch in batches] == [
        [("lm_head.weight", 8), ("model.count", 4)],
        [("model.norm", 16)], [("cache", 8)], [("norm", 8)],
    ]
    assert batches[0][0][1].dtype == np.float32
    np.testing.assert_array_equal(server._parameters["embed"].values, [1.5, -2.25])
    np.testing.assert_array_equal(server._parameters["norm"].values, [5, 6])
    np.testing.assert_array_equal(server._buffers["count"].values, [7])
    np.testing.assert_array_equal(server._buffers["cache"].values, [9, 8])
    assert server._updated_names == {name for name, _ in weights}
    assert calls == [("sync", "cuda", 3)]
    assert server.global_steps == 9


def test_two_in_flight_fifo_and_drain_before_finish(rollout, monkeypatch):
    sender, _, handle, _ = rollout
    monkeypatch.setattr(adapter, "_WEIGHT_BATCH_BYTES", 4)
    events = []

    def weights():
        for i in range(4):
            events.append(("gather", i))
            yield i, Weight([i])

    def submit(batch):
        [(name, array)] = batch
        events.append(("submit", name))

        async def ack():
            events.append(("ack", name))
            assert batch[0][0] == name and array.item() == int(name)
            return []

        return ack()

    async def finish(global_steps):
        events.append(("finish", global_steps))

    handle.update_weights_batch.remote = submit
    handle.finish_weight_update.remote = finish
    asyncio.run(sender.update_weights(weights(), global_steps=5))
    assert events == [
        ("gather", 0), ("submit", "0"), ("gather", 1), ("submit", "1"), ("ack", "0"),
        ("gather", 2), ("submit", "2"), ("ack", "1"),
        ("gather", 3), ("submit", "3"), ("ack", "2"), ("ack", "3"), ("finish", 5),
    ]


@pytest.mark.parametrize("legacy", [False, True])
def test_unknowns_reported_in_order_after_drain(rollout, monkeypatch, legacy):
    sender, server, handle, calls = rollout
    if legacy:
        del handle.update_weights_batch
    monkeypatch.setattr(adapter, "_WEIGHT_BATCH_BYTES", 8)
    names = [f"bad{i}" for i in range(9)] + ["norm"]
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(sender.update_weights((name, Weight([i])) for i, name in enumerate(names)))
    assert str(caught.value) == "HF async rollout rejected actor weights: " + ", ".join(names[:8])
    assert server._updated_names == {"norm"}
    np.testing.assert_array_equal(server._parameters["norm"].values, [9])
    assert not calls and server.global_steps == 3


def test_single_weight_fallback_and_persistent_buffer_requirement(rollout):
    sender, server, handle, calls = rollout
    del handle.update_weights_batch
    weights = [("embed", Weight([0.5], "torch.bfloat16")), ("norm", Weight([2]))]
    with pytest.raises(RuntimeError, match="^HF async rollout received incomplete actor weights: count$"):
        asyncio.run(sender.update_weights(weights))
    assert not calls and server.global_steps == 3
    asyncio.run(sender.update_weights(weights + [("count", Weight([3]))], global_steps=4))
    np.testing.assert_array_equal(server._parameters["embed"].values, [0.5])
    assert calls == [("sync", "cuda", 3)] and server.global_steps == 4


@pytest.mark.parametrize("teacher", [True, False])
def test_update_guards_precede_any_copy(rollout, teacher):
    _, server, _, _ = rollout
    server.is_teacher_model = teacher
    server._model_resident = False
    message = ("immutable teacher cannot receive actor weight updates" if teacher
               else "HF async rollout weight update requires resumed weights")
    with pytest.raises(RuntimeError, match=f"^{message}$"):
        asyncio.run(server.update_weights_batch([("norm", None)]))
    with pytest.raises(RuntimeError, match=f"^{message}$"):
        asyncio.run(server.update_weight("norm", None))
    assert not server._updated_names


def test_failed_gather_drains_submitted_batch_without_finishing(rollout, monkeypatch):
    sender, server, _, calls = rollout
    monkeypatch.setattr(adapter, "_WEIGHT_BATCH_BYTES", 4)

    def weights():
        yield "norm", Weight([3])
        raise ValueError("gather failed")

    with pytest.raises(ValueError, match="gather failed"):
        asyncio.run(sender.update_weights(weights()))
    assert server._updated_names == {"norm"}
    assert not calls and server.global_steps == 3


def test_oversized_payload_released_before_next_gather(rollout, monkeypatch):
    import weakref

    sender, server, handle, _ = rollout
    monkeypatch.setattr(adapter, "_WEIGHT_BATCH_BYTES", 4)
    payloads = []

    def submit(batch):
        payloads.append(weakref.ref(batch[0][1]))
        return server.update_weights_batch(batch)

    def weights():
        for name in ("embed", "count", "norm"):
            assert all(ref() is None for ref in payloads)
            yield name, Weight([1, 2])

    handle.update_weights_batch.remote = submit
    asyncio.run(sender.update_weights(weights()))
    assert len(payloads) == 3 and all(ref() is None for ref in payloads)


def test_empty_tensors_still_have_a_bounded_batch_count(rollout, monkeypatch):
    sender, server, handle, _ = rollout
    monkeypatch.setattr(adapter, "_WEIGHT_BATCH_ITEMS", 2)
    sizes = []

    def submit(batch):
        sizes.append(len(batch))
        return server.update_weights_batch(batch)

    handle.update_weights_batch.remote = submit
    asyncio.run(sender.update_weights((name, Weight([])) for name in ("embed", "count", "norm")))
    assert sizes == [2, 1]


def test_cuda_weight_chunks_share_a_bucket_and_preserve_aliases(rollout, monkeypatch):
    import ctypes
    from contextlib import contextmanager

    sender, server, handle, calls = rollout
    storage = ctypes.create_string_buffer(16)
    batches = []

    @contextmanager
    def export(driver):
        yield ctypes.addressof(storage), b"handle"

    @contextmanager
    def mapping(driver, token):
        assert token == b"handle"
        yield ctypes.addressof(storage)

    class Buffer:
        device = SimpleNamespace(type="cuda", index=0)

        def __init__(self, values):
            self.values = np.asarray(values)
            self.shape = self.values.shape
            self.dtype = self.values.dtype

        def data_ptr(self):
            return self.values.ctypes.data

        def numel(self):
            return self.values.size

        def is_contiguous(self):
            return True

        def copy_(self, other):
            self.values[:] = other.values

    async def apply(token, batch):
        batches.append([(name, offset, start, length) for name, _, _, offset, start, length in batch])
        return await server.update_cuda_batch(token, batch)

    monkeypatch.setattr(transport, "_CAPACITY", len(storage))
    monkeypatch.setattr(transport, "location", lambda: ("node", "uuid"))
    monkeypatch.setattr(transport, "_export", export)
    monkeypatch.setattr(transport, "_import", mapping)
    monkeypatch.setattr(transport, "_copy", lambda driver, *args: ctypes.memmove(*args))
    driver = SimpleNamespace(cuCtxSynchronize=lambda: 0)
    monkeypatch.setattr(transport, "ctypes", SimpleNamespace(CDLL=lambda _: driver))
    torch = sys.modules["torch"]
    torch.cuda.current_device = lambda: 0
    torch.float32 = np.float32
    torch.empty = lambda shape, dtype, device: Buffer(np.empty(shape, dtype=dtype))
    handle.update_cuda_batch = SimpleNamespace(remote=apply)
    server._parameters = {"embed": Buffer(np.zeros(9)), "norm": Buffer(np.zeros(2))}
    server._tied_output_weight = server._parameters["embed"]
    server._buffers = {}
    server._persistent_weight_names = set()
    values = np.arange(9, dtype=np.float32)
    asyncio.run(sender.update_weights(iter([
        ("lm_head.weight", Buffer(values)), ("norm", Buffer(values[1:3]))
    ]), global_steps=4))
    assert batches == [
        [("lm_head.weight", 0, 0, 16)], [("lm_head.weight", 0, 16, 16)],
        [("lm_head.weight", 0, 32, 4), ("norm", 4, 0, 8)],
    ]
    np.testing.assert_array_equal(server._tied_output_weight.values, values)
    np.testing.assert_array_equal(server._parameters["norm"].values, values[1:3])
    assert server._partial_weight is None and server.global_steps == 4
    assert calls == [("sync", "cuda", 3)]


def test_cuda_partial_weight_cannot_publish_step(rollout):
    _, server, _, calls = rollout
    server._partial_weight = object()
    with pytest.raises(RuntimeError, match="partial CUDA weight"):
        asyncio.run(server.finish_weight_update(global_steps=5))
    assert not calls and server.global_steps == 3
