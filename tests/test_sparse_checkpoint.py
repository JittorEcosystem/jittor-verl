"""Check the on-disk bytes, sparse ranges and failure handling."""
import hashlib
import os
import pickle
import types

import numpy as np
import pytest

from jittor_verl import checkpoint_protocol, sparse_checkpoint


def _dump(state, file, *, pickle_protocol):
    if hasattr(file, 'write'):
        pickle.dump(state, file, protocol=pickle_protocol)
    else:
        with open(file, 'wb') as output:
            pickle.dump(state, output, protocol=pickle_protocol)


def test_manager_output_matches_regular_serializer(monkeypatch, tmp_path):
    def save(model_state_dict, model_path, optimizer_state_dict, optim_path, extra_state_dict, extra_path):
        torch.save(model_state_dict, model_path)
        torch.save(optimizer_state_dict, optim_path)
        torch.save(extra_state_dict, extra_path)

    monkeypatch.setitem(save.__globals__, 'torch', types.SimpleNamespace(save=_dump))
    updated = checkpoint_protocol._build(save, sparse=True)
    data = np.zeros(2**21 + 17, dtype=np.float32)
    data[[0, 16383, 524287, 1048576, -1]] = [np.nan, -0.0, 2, -7, 0.25]
    states = [dict(a=data, tied=data), dict(m=np.zeros_like(data)), dict(step=3)]
    paths = [tmp_path / name for name in ('model', 'optim', 'extra')]
    updated(*[x for pair in zip(states, paths) for x in pair])
    for dest, state in zip(paths, states):
        assert hashlib.sha256(dest.read_bytes()).digest() == hashlib.sha256(
            pickle.dumps(state, protocol=5)).digest()
    restored = pickle.loads(paths[0].read_bytes())
    assert restored['a'] is restored['tied']
    assert paths[1].stat().st_size > data.nbytes


def test_failure_does_not_replace_previous_checkpoint(monkeypatch, tmp_path):
    target = tmp_path / 'state'
    target.write_bytes(b'original')

    def fail(*args):
        raise OSError('mock disk full')

    monkeypatch.setattr(sparse_checkpoint, '_write_chunk', fail)
    with pytest.raises(OSError, match='disk full'):
        sparse_checkpoint.save_state(_dump, np.ones(1 << 18), target, pickle_protocol=5)
    assert target.read_bytes() == b'original'
    assert list(tmp_path.iterdir()) == [target]


def test_zero_blocks_and_partial_writes(monkeypatch, tmp_path):
    data = bytearray(4 * 65536 + 5)
    data[65536] = 1
    data[-1] = 129
    calls = []
    original = os.pwrite

    def partial(fd, payload, offset):
        calls.append(offset)
        return original(fd, payload[:8192], offset)

    monkeypatch.setattr(os, 'pwrite', partial)
    path = tmp_path / 'state'
    with path.open('wb') as stream:
        sparse_checkpoint._write_chunk(stream.fileno(), 0, memoryview(data))
    assert min(calls) == 65536 and max(calls) == 4 * 65536
    assert path.read_bytes() == data

def test_snapshot_and_metadata_overlap_model_write(monkeypatch, tmp_path):
    from threading import Event, get_ident

    caller = get_ident()
    started, metadata = Event(), Event()
    paths = [tmp_path / name for name in ('model', 'optim', 'extra')]
    barriers = []
    original = sparse_checkpoint._write_chunk

    def wait_for_metadata(fd, offset, data):
        assert caller != get_ident()
        started.set()
        assert metadata.wait(5)
        original(fd, offset, data)

    def barrier():
        barriers.append([path.is_file() for path in paths])

    def save(model_state_dict, model_path, optimizer_state_dict, optim_path, extra_state_dict, extra_path):
        torch.distributed.barrier()
        torch.save(model_state_dict, model_path)
        assert started.wait(5)
        assert get_ident() == caller
        torch.save(optimizer_state_dict, optim_path)
        torch.save(extra_state_dict, extra_path)
        metadata.set()
        torch.distributed.barrier()

    # Compiled manager functions access module globals, like the real manager.
    monkeypatch.setattr(sparse_checkpoint, '_write_chunk', wait_for_metadata)
    env = dict(save.__globals__, started=started, caller=caller, get_ident=get_ident,
               metadata=metadata, torch=types.SimpleNamespace(
                   save=_dump, distributed=types.SimpleNamespace(barrier=barrier)))
    manager = types.FunctionType(save.__code__, env, closure=save.__closure__)
    updated = checkpoint_protocol._build(manager, sparse=True)
    array = np.arange(100000, dtype=np.float32)
    updated(array, paths[0], array, paths[1], {}, paths[2])
    assert barriers == [[False] * 3, [True] * 3]
    for path in paths[:2]:
        np.testing.assert_array_equal(pickle.loads(path.read_bytes()), array)


def test_second_write_failure_preserves_existing_pair(monkeypatch, tmp_path):
    paths = [tmp_path / name for name in ('model', 'optim')]
    for path in paths:
        path.write_bytes(b'previous')
    put = sparse_checkpoint._write_chunk

    def reject_optimizer(fd, offset, data):
        if data[0] == 2:
            raise OSError("optimizer write failed")
        put(fd, offset, data)

    monkeypatch.setattr(sparse_checkpoint, '_write_chunk', reject_optimizer)
    with pytest.raises(OSError, match="optimizer write failed"):
        with sparse_checkpoint.pending_saves() as submit:
            for i, path in enumerate(paths, start=1):
                submit(_dump, np.full(100000, i, dtype=np.uint8), path, pickle_protocol=5)
    assert set(tmp_path.iterdir()) == set(paths)
    assert all(path.read_bytes() == b'previous' for path in paths)


@pytest.mark.parametrize('version', [1, 2])
def test_sharded_save_after_gathered_critic(version, tmp_path, monkeypatch):
    from contextlib import nullcontext

    calls = []

    class Module:
        def __init__(self, name):
            self.name = name

        def reshard(self):
            calls.append(self.name)

        def modules(self):
            return [self, object(), Module('child')]

        def state_dict(self):
            calls.append('save')
            return {'n': len(calls)}

    def save(self, model_path, optim_path, extra_path):
        model_state_dict = self.model.state_dict()
        optimizer_state_dict = extra_state_dict = {}
        torch.save(model_state_dict, model_path)
        torch.save(optimizer_state_dict, optim_path)
        torch.save(extra_state_dict, extra_path)

    api = types.SimpleNamespace
    torch_api = api(distributed=api(fsdp=api(FSDPModule=Module)), no_grad=nullcontext, save=_dump)
    monkeypatch.setitem(save.__globals__, 'torch', torch_api)
    monkeypatch.setitem(save.__globals__, 'fsdp_version', lambda _: version)
    checkpoint_protocol._build(save, sparse=True)(
        api(model=Module('root')), tmp_path / 'm', tmp_path / 'o', tmp_path / 'e')
    assert calls == (['child', 'root', 'save'] if version == 2 else ['save'])
    assert pickle.loads((tmp_path / 'm').read_bytes()) == {'n': len(calls)}


@pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="requires file allocation")
def test_reserve_error_keeps_old_checkpoint(monkeypatch, tmp_path):
    target = tmp_path / 'model'
    target.write_bytes(b'previous')

    def full(fd, offset, size):
        raise OSError('reserve failed')

    monkeypatch.setattr(os, 'posix_fallocate', full)
    with pytest.raises(OSError, match='reserve failed'):
        sparse_checkpoint.save_state(_dump, np.ones(5 << 20, np.uint8), target, pickle_protocol=5)
    assert target.read_bytes() == b'previous'
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="requires file allocation")
def test_mapped_payload_preserves_interior_bits_and_tail(monkeypatch, tmp_path):
    original = os.posix_fallocate
    reserved = []

    def reserve(fd, offset, size):
        original(fd, offset, size)
        reserved.append(size)

    monkeypatch.setattr(os, 'posix_fallocate', reserve)
    payload = np.zeros((5 << 20) + 33, np.uint8)
    payload[[19355, (2 << 20) - 3, (4 << 20) + 17, -1]] = [1, 2, 3, 4]
    target = tmp_path / 'model'
    sparse_checkpoint.save_state(_dump, payload, target, pickle_protocol=5)
    assert 0 < sum(reserved) < payload.nbytes // 2
    assert target.read_bytes() == pickle.dumps(payload, protocol=5)


def test_processor_runtime_methods_do_not_copy_the_tokenizer():
    import copy

    class Tokenizer:
        def __deepcopy__(self, memo):
            raise AssertionError("tokenizer should not be copied")

    class Processor:
        def __init__(self, size=16):
            self.size = size
            self.tokenizer = Tokenizer()

        @classmethod
        def get_attributes(cls):
            return ['tokenizer']

    processor = Processor()
    method = types.MethodType(lambda owner: owner.size, processor)
    processor.get_rope_index = processor.get_vision_position_ids = method
    with pytest.raises(AssertionError, match="tokenizer"):
        copy.deepcopy({k: v for k, v in vars(processor).items() if k != 'tokenizer'})
    view = checkpoint_protocol._without_bound_methods(processor)
    assert view.tokenizer is processor.tokenizer
    assert copy.deepcopy({k: v for k, v in vars(view).items() if k != 'tokenizer'}) == {'size': 16}
    assert processor.get_rope_index() == processor.get_vision_position_ids() == 16
    assert view is not processor and vars(view) is not vars(processor)
    processor.get_rope_index = lambda: 1
    assert checkpoint_protocol._without_bound_methods(processor) is processor
    processor.get_rope_index = method
    Processor.get_attributes = classmethod(lambda cls: ['get_vision_position_ids'])
    assert checkpoint_protocol._without_bound_methods(processor) is processor


def test_custom_processor_keeps_own_serialization(tmp_path):
    class Other:
        def save_pretrained(self, path):
            return self, path

    other = Other()
    assert checkpoint_protocol._save_processor(other, tmp_path) == (other, tmp_path)

@pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="requires file allocation")
def test_dense_reserve_and_copy_can_overlap_caller_metadata(monkeypatch, tmp_path):
    from threading import Event, get_ident
    caller = get_ident()
    entered = Event()
    ready = Event()
    allocations = []
    reserve = os.posix_fallocate

    def allocate(fd, offset, size):
        allocations.append((get_ident(), size))
        entered.set()
        if get_ident() == caller:
            raise AssertionError("dense reservation blocks the serializer")
        assert ready.wait(5)
        reserve(fd, offset, size)

    monkeypatch.setattr(os, "posix_fallocate", allocate)
    data = np.full((19 << 20) + 17, 5, dtype=np.uint8)
    dest = tmp_path / "model"
    with sparse_checkpoint.pending_saves() as submit:
        submit(_dump, data, dest, pickle_protocol=5)
        assert entered.wait(5)
        assert not dest.exists()
        ready.set()
    assert dest.read_bytes() == pickle.dumps(data, protocol=5)
    assert 1 <= len(allocations) < 10
    assert sum(n for _, n in allocations) == data.nbytes


@pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="requires file allocation")
def test_dense_model_reserves_one_extent(monkeypatch, tmp_path):
    calls = []
    reserve = os.posix_fallocate

    def counted(fd, offset, size):
        calls.append((offset, size))
        reserve(fd, offset, size)

    monkeypatch.setattr(os, "posix_fallocate", counted)
    dense = [np.ones((3 << 20) + 17, np.uint8) for _ in range(3)]
    target = tmp_path / 'model'
    sparse_checkpoint.save_state(_dump, dense, target, pickle_protocol=5)
    assert len(calls) == 1 and calls[0][1] >= sum(x.nbytes for x in dense)
    assert target.read_bytes() == pickle.dumps(dense, protocol=5)


@pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="requires file allocation")
def test_dense_runs_do_not_bridge_sparse_arrays(monkeypatch, tmp_path):
    calls = []
    reserve = os.posix_fallocate

    def counted(fd, offset, size):
        calls.append((offset, size))
        reserve(fd, offset, size)

    monkeypatch.setattr(os, "posix_fallocate", counted)
    parts = [np.full(5 << 20, value, np.uint8) for value in (1, 0, 2)]
    parts[1][17431] = 255
    target = tmp_path / 'mixed'
    sparse_checkpoint.save_state(_dump, parts, target, pickle_protocol=5)
    assert sum(n for _, n in calls) < (11 << 20)
    assert target.read_bytes() == pickle.dumps(parts, protocol=5)

@pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="requires file allocation")
def test_model_queue_cannot_starve_optimizer(monkeypatch, tmp_path):
    from threading import Event

    # Enough groups to fill all writer threads even with a small fixture.
    monkeypatch.setattr(sparse_checkpoint, "_CHUNK", 65536)
    first, second, release = Event(), Event(), Event()
    original = sparse_checkpoint._write_group

    def observed(target, chunks):
        if chunks[0][1][0] == 1:
            first.set()
            assert release.wait(10)
        else:
            second.set()
        original(target, chunks)

    monkeypatch.setattr(sparse_checkpoint, "_write_group", observed)
    model, optim = np.ones(6 << 20, np.uint8), np.full(5 << 20, 2, np.uint8)
    paths = [tmp_path / name for name in ("model", "optim")]
    with sparse_checkpoint.pending_saves() as submit:
        try:
            submit(_dump, model, paths[0], pickle_protocol=5)
            assert first.wait(5)
            submit(_dump, optim, paths[1], pickle_protocol=5)
            assert second.wait(3), "optimizer queued behind every model extent"
            assert not any(p.exists() for p in paths)
        finally:
            release.set()
    for path, array in zip(paths, (model, optim)):
        assert path.read_bytes() == pickle.dumps(array, protocol=5)


def test_pwrite_without_mmap(monkeypatch, tmp_path):
    monkeypatch.setenv("JITTOR_VERL_CHECKPOINT_IO", "pwrite")
    def forbid(*args, **kwargs):
        pytest.fail("pwrite must not map or reserve extents")
    monkeypatch.setattr(sparse_checkpoint, "mmap", types.SimpleNamespace(mmap=forbid))
    monkeypatch.setattr(os, "posix_fallocate", forbid, raising=False)
    test_manager_output_matches_regular_serializer(monkeypatch, tmp_path)


def test_pwrite_failure_and_invalid_mode(monkeypatch, tmp_path):
    path = tmp_path / "prior"
    path.write_bytes(b"keep")
    monkeypatch.setenv("JITTOR_VERL_CHECKPOINT_IO", "invalid")
    with pytest.raises(ValueError, match="CHECKPOINT_IO"):
        sparse_checkpoint.save_state(_dump, np.ones(8), path, pickle_protocol=5)
    assert path.read_bytes() == b"keep"
    monkeypatch.setenv("JITTOR_VERL_CHECKPOINT_IO", "pwrite")
    def fail(*args):
        raise OSError("write failed")
    monkeypatch.setattr(sparse_checkpoint, "_write_chunk", fail)
    with pytest.raises(OSError, match="write failed"):
        sparse_checkpoint.save_state(_dump, np.ones(1 << 20), path, pickle_protocol=5)
    assert path.read_bytes() == b"keep"
    assert list(tmp_path.iterdir()) == [path]
