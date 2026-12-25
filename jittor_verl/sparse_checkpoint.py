"""Lossless sparse output for the opt-in, local FSDP protocol-5 writer."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import mmap
import os
from pathlib import Path
import tempfile

import numpy as np


_BLOCK = 65536
_CHUNK = 2 << 20


class _MappedTarget:
    """Reserve only nonzero extents before touching their mapped pages."""

    def __init__(self, fd, mapped, *, reserved=False):
        self.reserved = reserved
        self.fd = fd
        self.mapped = mapped


def _put(fd, offset, data):
    if isinstance(fd, _MappedTarget):
        # Exhausted storage must be reported before the first page fault.
        if not fd.reserved:
            os.posix_fallocate(fd.fd, offset, len(data))
        dest = np.ndarray(len(data), dtype=np.uint8, buffer=fd.mapped, offset=offset)
        np.copyto(dest, np.frombuffer(data, dtype=np.uint8), casting="no")
        return
    while data:
        written = os.pwrite(fd, data, offset)
        if written <= 0:
            raise OSError("short checkpoint write")
        offset += written
        data = data[written:]


def _words(data):
    # Never compare as floats. Negative zero, NaNs and subnormal bits matter.
    count = len(data) // _BLOCK
    blocks = np.frombuffer(data, dtype=np.uint64, count=count * (_BLOCK // 8))
    return blocks.reshape(count, _BLOCK // 8)


def _dense(words):
    return (words[:, 0] | words[:, 128] | words[:, -1]).all()


def _reserve_runs(target, chunks):
    """Reserve adjacent dense buffers together before independent mapped writes.

    Short gaps between payloads contain pickle headers already written by the
    caller. A block without a nonzero sample still needs a full bitwise scan.
    """
    ready = _MappedTarget(target.fd, target.mapped, reserved=True)
    start = 0
    while start < len(chunks):
        offset, view = chunks[start]
        if not _dense(_words(view)):
            yield target, offset, view
            start += 1
            continue
        stop = start + 1
        end = offset + len(view)
        while stop < len(chunks):
            pos, buf = chunks[stop]
            if pos - end >= _BLOCK or not _dense(_words(buf)):
                break
            end = pos + len(buf)
            stop += 1
        os.posix_fallocate(target.fd, offset, end - offset)
        for i in range(start, stop):
            yield ready, *chunks[i]
        start = stop


def _write_chunk(fd, offset, data):
    if isinstance(fd, _MappedTarget) and fd.reserved:
        _put(fd, offset, data)
        return
    words = _words(data)
    if _dense(words):
        _put(fd, offset, data)
        return
    present = words.any(axis=1)
    start = 0
    for index in np.flatnonzero(~present):
        end = int(index) * _BLOCK
        if end > start:
            _put(fd, offset + start, data[start:end])
        start = end + _BLOCK
    if start < len(data):
        _put(fd, offset + start, data[start:])


def _write_group(target, chunks):
    # Reservation may itself block on the inode. Keep it on the writer,
    # bounded to eight chunks so other workers can copy in parallel.
    for dest, offset, view in _reserve_runs(target, chunks):
        _write_chunk(dest, offset, view)


def _write_plain_group(fd, group):
    for position, view in group:
        _write_chunk(fd, position, view)


class _Output:
    def __init__(self, fd, pool):
        self.fd = fd
        self.pool = pool
        self.jobs = []
        self.chunks = []
        self.offset = 0

    def write(self, payload):
        view = memoryview(payload).cast("B")
        if len(view) < _BLOCK:
            _put(self.fd, self.offset, view)
        else:
            # Only portable.save's private snapshots reach this writer.
            # Keep each exporting array alive until its final write completes.
            for pos in range(0, len(view), _CHUNK):
                self.chunks.append((self.offset + pos, view[pos:pos + _CHUNK]))
        self.offset += len(view)
        return len(view)

    def dispatch(self, files):
        # Finish the synchronous pickle headers first. Otherwise small writes
        # wait for the same inode lock as concurrent multi-megabyte writes.
        os.ftruncate(self.fd, self.offset)
        # Memory-mapped page faults can dominate checkpoint time on a
        # distributed filesystem. This opt-in keeps all protocol-5 bytes,
        # sparse zero ranges, the same writer limit and failure handling.
        mode = os.environ.get("JITTOR_VERL_CHECKPOINT_IO", "auto")
        if mode not in ("auto", "pwrite"):
            raise ValueError("JITTOR_VERL_CHECKPOINT_IO must be auto or pwrite")
        if mode == "pwrite":
            for start in range(0, len(self.chunks), 8):
                group = self.chunks[start:start + 8]
                self.jobs.append(self.pool.submit(_write_plain_group, self.fd, group))
            self.chunks.clear()
            return
        target = self.fd
        if self.offset >= 4 << 20 and self.chunks and hasattr(os, "posix_fallocate"):
            mapped = files.enter_context(mmap.mmap(self.fd, self.offset, access=mmap.ACCESS_WRITE))
            target = _MappedTarget(self.fd, mapped)
        if isinstance(target, _MappedTarget):
            for start in range(0, len(self.chunks), 8):
                group = self.chunks[start:start + 8]
                self.jobs.append(self.pool.submit(_write_group, target, group))
        else:
            for offset, view in self.chunks:
                self.jobs.append(self.pool.submit(_write_chunk, target, offset, view))
        self.chunks.clear()


@contextmanager
def _local_target(path):
    dest = Path(path)
    fd, temp = tempfile.mkstemp(dir=dest.parent, prefix="." + dest.name + ".")
    try:
        with os.fdopen(fd, "wb") as stream:
            yield stream.fileno()
        os.replace(temp, dest)
    finally:
        Path(temp).unlink(missing_ok=True)


@contextmanager
def pending_saves():
    """Overlap rank-local file I/O with subsequent caller-thread snapshots.

    The serializer and all accelerator access stay on the caller. Only byte
    ranges are sent to workers, which finish before the manager's barrier.
    Keep temporary files open until all writes succeed, even on exceptions.
    """
    outputs = []
    with ExitStack() as files:
        # Give model and optimizer independent queues. A long run of model
        # extents must not block every optimizer write on the same inode.
        # Keep the original eight-thread limit and join before closing maps.
        with ExitStack() as workers:
            pools = [workers.enter_context(ThreadPoolExecutor(
                max_workers=4, thread_name_prefix=f"verl-fsdp-{i}")) for i in range(2)]

            def submit(save, state, path, *, pickle_protocol):
                if pickle_protocol != 5 or not hasattr(os, "pwrite"):
                    raise RuntimeError("sparse FSDP output requires protocol 5 and os.pwrite")
                fd = files.enter_context(_local_target(path))
                output = _Output(fd, pools[len(outputs) % len(pools)])
                outputs.append(output)
                save(state, output, pickle_protocol=pickle_protocol)
                output.dispatch(files)

            yield submit
            for output in outputs:
                for job in output.jobs:
                    job.result()


def save_state(save, state, path, *, pickle_protocol):
    """Serialize one state and finish its writes before returning."""
    with pending_saves() as submit:
        submit(save, state, path, pickle_protocol=pickle_protocol)
