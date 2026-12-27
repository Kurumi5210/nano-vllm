"""Topology, rendezvous checks, and communication buffer lifetimes."""

import socket
from dataclasses import replace

import pytest
import torch
import torch.multiprocessing as torch_mp

from nano_dycp.backends.cpu.comm_gloo import GlooComm
from nano_dycp.backends.cpu.comm_inproc import InProcessComm
from nano_dycp.backends.cpu.stream_event import CpuStreamEventBackend
from nano_dycp.backends.protocols import CommBackend
from nano_dycp.core.collective import BuddyGroupRegistry, CollectiveOp, CollectiveSchedule
from nano_dycp.core.types import GraphKey, TensorSpec


def test_buddy_tree_and_order() -> None:
    with pytest.raises(ValueError):
        BuddyGroupRegistry(3)
    groups = BuddyGroupRegistry(4)
    assert groups.groups == ((0,), (1,), (2,), (3,), (0, 1), (2, 3), (0, 1, 2, 3))
    assert groups.group_id_for_team((3, 2)) == 5
    assert groups.local_rank(5, 3) == 1
    with pytest.raises(ValueError):
        groups.group_id_for_team((1, 2))
    op = CollectiveOp(1, 0, 1, 5, 0, "broadcast_", 1, (1,), "float32")
    with pytest.raises(ValueError):
        CollectiveSchedule((op, op))
    with pytest.raises(ValueError):
        CollectiveSchedule((op, replace(op, phase=0, layer_id=0)))
    sig = CollectiveSchedule((op,)).signature()
    assert sig == CollectiveSchedule((replace(op, tick=99),)).signature()
    assert sig != CollectiveSchedule((replace(op, group_src=0),)).signature()


def test_subgroup_then_world_rendezvous() -> None:
    comm = InProcessComm(BuddyGroupRegistry(4))
    schedule = CollectiveSchedule(
        (
            CollectiveOp(1, 0, 0, 4, 0, "all_reduce_", None, (1,), "float32"),
            CollectiveOp(1, 0, 0, 5, 0, "broadcast_", 1, (1,), "float32"),
            CollectiveOp(1, 0, 0, 6, 0, "all_gather_into", None, (1,), "float32"),
        )
    )

    def run(rank: int, endpoint: CommBackend) -> list[float]:
        value = torch.tensor([float(rank)])
        if rank < 2:
            endpoint.all_reduce_(4, value).wait()
        else:
            endpoint.broadcast_(5, value, 1).wait()
        out = torch.empty(4)
        endpoint.all_gather_into(6, out, value).wait()
        return out.tolist()

    assert comm.run(schedule, run) == [[1, 1, 3, 3]] * 4
    with pytest.raises(AssertionError, match="order"):
        comm.run(schedule, run)
    assert comm.bytes_transferred_by_op == {
        "all_reduce_": 8,
        "broadcast_": 4,
        "all_gather_into": 48,
    }


@pytest.mark.parametrize("error", ["group", "kind", "shape", "dtype", "source", "skip"])
def test_bad_member_wakes_peers(error: str) -> None:
    comm = InProcessComm(BuddyGroupRegistry(4))
    schedule = CollectiveSchedule(
        (
            CollectiveOp(1, 0, 0, 4, 0, "broadcast_", 0, (1,), "float32"),
            CollectiveOp(1, 0, 0, 6, 0, "all_reduce_", None, (1,), "float32"),
        )
    )

    def run(rank: int, endpoint: CommBackend) -> None:
        value = torch.zeros(1)
        if rank == 0:
            endpoint.broadcast_(4, value, 0)
        elif rank == 1:
            if error == "skip":
                return
            if error == "kind":
                endpoint.all_reduce_(4, value)
            else:
                if error == "shape":
                    value = value.expand(2)
                if error == "dtype":
                    value = value.double()
                endpoint.broadcast_(6 if error == "group" else 4, value, int(error == "source"))
        endpoint.all_reduce_(6, value)

    with pytest.raises(AssertionError, match="rank 1"):
        comm.run(schedule, run)


def test_all_to_all_variable_splits_and_empty_output() -> None:
    comm = InProcessComm(BuddyGroupRegistry(2))
    op = CollectiveOp(1, 0, 0, 2, 0, "all_to_all_v", None, (2,), "int64")

    def run(rank: int, endpoint: CommBackend) -> list[int]:
        inp = torch.tensor([rank * 2, rank * 2 + 1])
        out = torch.empty(4 * rank, dtype=torch.int64)
        endpoint.all_to_all_v(2, out, inp, [rank * 2] * 2, [0, 2]).wait()
        return out.tolist()

    assert comm.run(CollectiveSchedule((op,)), run) == [[], [0, 1, 2, 3]]
    assert comm.bytes_transferred_by_op["all_to_all_v"] == 16


def _gloo_collectives(rank: int) -> None:
    torch.set_num_threads(1)
    comm = GlooComm(rank, BuddyGroupRegistry(2), timeout_s=10)
    try:
        assert isinstance(comm, CommBackend)
        for op, expected in (("sum", 5), ("max", 3), ("min", 2), ("prod", 6)):
            value = torch.tensor([rank + 2])
            comm.all_reduce_(2, value, op).wait()
            assert value.item() == expected

        # Rank 0 sees no zero splits locally in the second example. Both
        # ranks must still choose the same transport. The third has a sender
        # with no output and a receiver with no input.
        for sends in ([[1, 2], [3, 1]], [[2, 1], [1, 0]], [[0, 0], [1, 0]], [[0, 0], [0, 0]]):
            inputs = [torch.arange(sum(row)) + src * 10 for src, row in enumerate(sends)]
            incoming = [row[rank] for row in sends]
            out = torch.empty(sum(incoming), dtype=torch.long)
            comm.all_to_all_v(2, out, inputs[rank], incoming, sends[rank]).wait()
            assert out.equal(torch.cat([x.split(s)[rank] for x, s in zip(inputs, sends)]))
    finally:
        comm.close()


def test_gloo_reductions_and_variable_splits(monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(port))
    if "lo" in dict(socket.if_nameindex()).values():
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    torch_mp.spawn(_gloo_collectives, nprocs=2)


def test_scratch_waits_for_last_consumer() -> None:
    streams = CpuStreamEventBackend(delay=2)
    comm = InProcessComm(BuddyGroupRegistry(1))
    schedule = CollectiveSchedule()

    def use_scratch(rank: int, endpoint: CommBackend) -> None:
        with endpoint.session(0, 1) as scratch:
            done = streams.record(streams.stream("comm"))
            streams.wait(streams.stream("compute"), done)
            consumed = streams.record(streams.stream("compute"))
            scratch.retain_until(consumed)
            scratch.retain_until(done)
        streams.synchronize(done)
        assert streams.query(done) and not streams.query(consumed)

    comm.run(schedule, use_scratch)
    with pytest.raises(AssertionError, match="scratch"):
        comm.run(schedule, use_scratch)
    streams.advance(2)
    comm.run(schedule, use_scratch)
    streams.advance(2)
    comm.close()


def test_stream_dependencies_and_graph_replay() -> None:
    backend = CpuStreamEventBackend(delay=1)
    src = torch.ones(3)
    stage = backend.allocate(TensorSpec((3,)), pinned=True).zero_()
    dst = torch.zeros(3)
    copied = backend.copy_(stage, src, backend.stream("copy"))
    compute = backend.stream("compute")
    backend.wait(compute, copied)
    complete = backend.copy_(dst, stage, compute)
    assert not stage.any() and not dst.any()
    backend.synchronize(copied)
    assert stage.equal(src) and not dst.any()
    backend.synchronize(complete)
    assert dst.equal(src)
    key = GraphKey("target", 1, 3, "mla", "float32", 0, 1, 0)

    def update() -> None:
        dst.add_(1)

    handle = backend.capture(key, update)
    backend.replay(handle)
    assert dst.equal(src + 1)
