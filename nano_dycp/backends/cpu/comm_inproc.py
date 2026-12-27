"""Threaded in-process collectives driven by a global operation schedule."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Condition, Lock, local
from typing import TypeVar

import torch
from torch import Tensor

from nano_dycp.backends.protocols import CommBackend, CommSession, WorkHandle
from nano_dycp.core.collective import BuddyGroupRegistry, CollectiveSchedule

from ._comm import CompletedWork, ScratchSession, check_collective

T = TypeVar("T")


@dataclass(frozen=True)
class _Call:
    group_id: int
    kind: str
    out: Tensor
    inp: Tensor
    src: int | None = None
    reduction: str = "sum"
    out_splits: tuple[int, ...] = ()
    in_splits: tuple[int, ...] = ()


def _exchange(calls: list[_Call]) -> int:
    """Validate the whole split matrix before writing any destination."""
    width = len(calls)
    for call in calls:
        assert len(call.out_splits) == len(call.in_splits) == width
        assert min(*call.out_splits, *call.in_splits) >= 0
        assert call.inp.ndim and sum(call.in_splits) == call.inp.size(0)
        assert call.out.shape == (sum(call.out_splits), *call.inp.shape[1:])
    chunks = [torch.split(c.inp, list(c.in_splits), dim=0) for c in calls]
    for dst, call in enumerate(calls):
        assert call.out_splits == tuple(c.in_splits[dst] for c in calls), "split mismatch"
    traffic = 0
    for dst, call in enumerate(calls):
        incoming = [parts[dst] for parts in chunks]
        call.out.copy_(torch.cat(incoming, dim=0))
        traffic += sum(x.nbytes for src, x in enumerate(incoming) if src != dst)
    return traffic


def _execute(calls: list[_Call]) -> int:
    """Count payload bytes on all non-self edges, using a ring for reductions."""
    first = calls[0]
    width = len(calls)
    size = first.inp.nbytes
    if first.kind == "all_gather_into":
        stacked = torch.stack([c.inp for c in calls])
        flat = stacked.flatten(0, 1) if first.inp.ndim else stacked
        for c in calls:
            assert c.out.shape in (stacked.shape, flat.shape), "incorrect gather output shape"
            c.out.copy_(stacked if c.out.shape == stacked.shape else flat)
        return width * (width - 1) * size
    if first.kind == "broadcast_":
        assert first.src is not None and 0 <= first.src < width, "invalid group source"
        for c in calls:
            c.out.copy_(calls[first.src].inp)
        return (width - 1) * size
    if first.kind == "all_reduce_":
        assert all(c.reduction == first.reduction for c in calls), "reduction mismatch"
        reducers: dict[str, Callable[..., Tensor]] = {
            "sum": torch.sum,
            "max": torch.amax,
            "min": torch.amin,
            "prod": torch.prod,
        }
        result = reducers[first.reduction](torch.stack([c.inp for c in calls]), dim=0)
        for c in calls:
            c.out.copy_(result)
        return 2 * (width - 1) * size
    assert first.kind == "all_to_all_v"
    return _exchange(calls)


class _Rendezvous:
    """Compare calls with each rank's subsequence, execute in global order."""

    def __init__(
        self, groups: BuddyGroupRegistry, schedule: CollectiveSchedule, traffic: Counter[str]
    ):
        self.ops = schedule.ops
        self.groups = groups
        self.traffic = traffic
        self.pending: list[deque[int]] = [deque() for _ in range(groups.world_size)]
        for index, op in enumerate(self.ops):
            for rank in groups.members(op.group_id):
                self.pending[rank].append(index)
        self.condition = Condition()
        self.cursor = 0
        self.arrivals: dict[int, _Call] = {}
        self.error: BaseException | None = None

    def abort(self, error: BaseException) -> None:
        with self.condition:
            if self.error is None:
                self.error = error
            self.condition.notify_all()

    def post(self, rank: int, call: _Call) -> WorkHandle:
        assert self.pending[rank], f"rank {rank} entered an extra collective"
        index = self.pending[rank][0]
        op = self.ops[index]
        check_collective(rank, op, call.group_id, call.kind, call.inp, call.src)
        assert call.out.dtype == call.inp.dtype, "output dtype mismatch"

        with self.condition:
            self.condition.wait_for(lambda: self.error is not None or self.cursor == index)
            if self.error is not None:
                raise RuntimeError("peer failed")
            self.arrivals[rank] = call
            team = self.groups.members(op.group_id)
            if len(self.arrivals) == len(team):
                self.traffic[op.op_kind] += _execute([self.arrivals[r] for r in team])
                self.arrivals.clear()
                self.cursor += 1
                self.condition.notify_all()
            else:
                self.condition.wait_for(lambda: self.error is not None or self.cursor > index)
                if self.error is not None:
                    raise RuntimeError("peer failed")
            self.pending[rank].popleft()
        return CompletedWork()


class _RankContext(local):
    rank: int
    rendezvous: _Rendezvous


class InProcessComm:
    """Run the same blocking rank program on every member of the domain.

    Every call must match its predeclared group, input layout and source.
    Returning early or failing a check wakes peers even in unrelated groups.
    """

    def __init__(self, registry: BuddyGroupRegistry):
        self.bytes_transferred_by_op: Counter[str] = Counter()
        self._local = _RankContext()
        self._last_key: tuple[int, int, int, int, int] | None = None
        self._lock = Lock()
        self._scratch: dict[tuple[int, int, int], ScratchSession] = {}
        self.create_groups(registry)

    def create_groups(self, registry: BuddyGroupRegistry) -> None:
        self.registry = registry

    def run(self, schedule: CollectiveSchedule, fn: Callable[[int, CommBackend], T]) -> list[T]:
        if schedule.ops and self._last_key is not None:
            assert schedule.ops[0].order_key > self._last_key, "collective order regressed"
        rendezvous = _Rendezvous(self.registry, schedule, self.bytes_transferred_by_op)

        def launch(rank: int) -> T:
            self._local.rank = rank
            self._local.rendezvous = rendezvous
            try:
                result = fn(rank, self)
                assert not rendezvous.pending[rank], f"rank {rank} skipped a collective"
                return result
            except BaseException as exc:
                rendezvous.abort(exc)
                raise

        width = self.registry.world_size
        with ThreadPoolExecutor(max_workers=width) as pool:
            futures = [pool.submit(launch, rank) for rank in range(width)]
        if rendezvous.error is not None:
            raise rendezvous.error
        if schedule.ops:
            self._last_key = schedule.ops[-1].order_key
        return [future.result() for future in futures]

    @contextmanager
    def session(self, group_id: int, slot_id: int) -> Iterator[CommSession]:
        rank = self._local.rank
        assert rank in self.registry.members(group_id)
        key = rank, group_id, slot_id
        with self._lock:
            previous = self._scratch.get(key)
            if previous is not None:
                assert previous.reusable(), "scratch still in use"
            session = ScratchSession()
            self._scratch[key] = session
        try:
            yield session
        finally:
            with self._lock:
                session.active = False

    def _post(self, call: _Call) -> WorkHandle:
        return self._local.rendezvous.post(self._local.rank, call)

    def all_gather_into(self, group_id: int, out: Tensor, inp: Tensor) -> WorkHandle:
        return self._post(_Call(group_id, "all_gather_into", out, inp))

    def broadcast_(self, group_id: int, tensor: Tensor, group_src: int) -> WorkHandle:
        return self._post(_Call(group_id, "broadcast_", tensor, tensor, group_src))

    def all_to_all_v(
        self,
        group_id: int,
        out: Tensor,
        inp: Tensor,
        out_splits: list[int],
        in_splits: list[int],
    ) -> WorkHandle:
        return self._post(
            _Call(
                group_id,
                "all_to_all_v",
                out,
                inp,
                out_splits=tuple(out_splits),
                in_splits=tuple(in_splits),
            )
        )

    def all_reduce_(self, group_id: int, tensor: Tensor, op: str = "sum") -> WorkHandle:
        return self._post(_Call(group_id, "all_reduce_", tensor, tensor, reduction=op))

    def close(self) -> None:
        with self._lock:
            assert all(s.reusable() for s in self._scratch.values()), "scratch still in use"
            self._scratch.clear()
