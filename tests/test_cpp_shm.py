"""Real process attachment, framing, backpressure and peer failure on Linux."""

import multiprocessing as mp
import os
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from nano_dycp._C import ShmBroadcast
from nano_dycp.core.abi import unpack_step_plan
from nano_dycp.core.types import Completion
from nano_dycp.scheduler.cpp_scheduler import CppSchedulerCore
from nano_dycp.scheduler.interface import EventBatch, RequestSpec


def _frames() -> Iterator[bytes]:
    # Coprime lengths force both headers and payloads to wrap around a 37-byte ring.
    for i in range(240):
        yield bytes((i * 17 + j) % 256 for j in range(i % 30))


def _reader(name: str, rank: int, crash: bool) -> None:
    reader = ShmBroadcast.attach(name, rank)
    if crash:
        os._exit(7)
    copies = [reader.recv(timeout_ms=20_000) for _ in _frames()]
    assert copies == list(_frames())
    reader.ack(10 + rank)
    reader.ack(1)
    reader.close()


@pytest.mark.parametrize("crash", [False, True])
def test_shm_spmc_wraparound_and_peer_death(crash: bool) -> None:
    count = 1 if crash else 3
    writer = ShmBroadcast.create(count, capacity=37)
    path = Path("/dev/shm", writer.name.removeprefix("/"))
    ctx = mp.get_context("spawn")
    children = [
        ctx.Process(target=_reader, args=(writer.name, rank, crash))
        for rank in range(count)
    ]
    try:
        assert path.exists()
        for child in children:
            child.start()
        writer.unlink_name(timeout_ms=20_000)
        assert not path.exists()
        writer.unlink_name()
        if not crash:
            for frame in _frames():
                writer.send(frame)
        for child in children:
            child.join(timeout=10)
            assert child.exitcode == (7 if crash else 0)
        if crash:
            writer.send(bytes(29))  # Full ring with no live consumer.
            start = time.monotonic()
            with pytest.raises(TimeoutError, match="send"):
                writer.send(b"", timeout_ms=50)
            assert time.monotonic() - start < 2
            assert writer.aborted and writer.completion(0) == -1
        else:
            assert [writer.completion(rank) for rank in range(count)] == [10, 11, 12]
    finally:
        writer.abort()
        for child in children:
            if child.is_alive():
                child.kill()
                child.join(timeout=5)
        writer.close()
    assert not path.exists()


def test_shm_backpressure_and_execution_ack_are_independent() -> None:
    writer = ShmBroadcast.create(2, capacity=12)
    fast, slow = [ShmBroadcast.attach(writer.name, i) for i in range(2)]
    with pytest.raises(RuntimeError, match="already attached"):
        ShmBroadcast.attach(writer.name, 0)
    writer.unlink_name()
    with pytest.raises(ValueError, match="capacity"):
        writer.send(bytes(5))
    writer.send(b"\xff\0\0\x80")
    assert fast.recv() == b"\xff\0\0\x80"
    fast.ack(0)
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(writer.send, b"next")
        with pytest.raises(TimeoutError):
            pending.result(timeout=0.02)
        assert slow.recv() == b"\xff\0\0\x80"
        pending.result(timeout=2)
    assert fast.recv() == slow.recv() == b"next"
    assert writer.completion(0) == 0 and writer.completion(1) == -1
    slow.ack(6)
    slow.ack(4)
    assert writer.completion(1) == 6
    writer.abort()
    with pytest.raises(RuntimeError, match="aborted"):
        fast.recv()
    with pytest.raises(RuntimeError, match="aborted"):
        writer.send(b"")


def test_shm_recv_timeout_aborts_cohort() -> None:
    writer = ShmBroadcast.create(2)
    first, second = [ShmBroadcast.attach(writer.name, i) for i in range(2)]
    writer.unlink_name()
    writer.close()
    start = time.monotonic()
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(second.recv, timeout_ms=5000)
        with pytest.raises(TimeoutError, match="recv"):
            first.recv(timeout_ms=50)
        with pytest.raises(RuntimeError, match="aborted"):
            pending.result(timeout=2)
    assert second.aborted and time.monotonic() - start < 2


def test_shm_unique_names_and_cleanup_on_failed_startup() -> None:
    first = ShmBroadcast.create(1)
    second = ShmBroadcast.create(1)
    names = first.name, second.name
    assert names[0] != names[1]
    with pytest.raises(TimeoutError, match="attach"):
        first.unlink_name(timeout_ms=10)
    for ring, name in zip((first, second), names, strict=True):
        assert name.startswith("/nano_dycp_")
        ring.close()
        ring.close()
        assert not Path("/dev/shm", name[1:]).exists()


def test_shm_advance_bytes_to_workers_and_back() -> None:
    core = CppSchedulerCore(2)
    handle = core.submit(RequestSpec(7, (1, 2, 3, 4, 5), 4, home_rank=1, target_team=(0, 1)))
    writer = ShmBroadcast.create(2, capacity=1024)
    readers = [ShmBroadcast.attach(writer.name, rank) for rank in range(2)]
    writer.unlink_name()
    events = EventBatch()
    saved: list[bytes] = []
    for tick in range(1, 6):
        wire = core.advance_bytes(events)
        writer.send(wire)
        left, right = [reader.recv() for reader in readers]
        assert left == right == wire
        saved.extend((wire, left))
        plan = unpack_step_plan(right)
        assert plan.tick == tick
        if tick < 5:
            (query,) = plan.rank_plans[1].queries
            events = EventBatch((Completion(query.key, 1, 0, (42,)),))
        else:
            assert plan.empty
        for reader in readers:
            reader.ack(tick)
    # Earlier plans survive both scheduler advancement and repeated ring reuse.
    assert [unpack_step_plan(frame).tick for frame in saved] == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    assert core.snapshot().outputs == ((handle, (42, 42, 42, 42)),)
