"""CPU streams with a deterministic virtual clock for lifetime tests."""

from __future__ import annotations

import heapq
from collections.abc import Callable
from dataclasses import dataclass
from itertools import count
from typing import Literal

import torch
from torch import Tensor

from nano_dycp.backends.protocols import EventHandle, GraphHandle, StreamHandle
from nano_dycp.core.types import GraphKey, TensorSpec


@dataclass
class _Stream:
    backend: CpuStreamEventBackend
    ready_at: int = 0


@dataclass(frozen=True)
class _Event:
    backend: CpuStreamEventBackend
    ready_at: int

    def query(self) -> bool:
        return self.ready_at <= self.backend.clock


@dataclass(frozen=True)
class _Graph:
    backend: CpuStreamEventBackend
    key: GraphKey
    fn: Callable[[], None]


class CpuStreamEventBackend:
    """Each queued copy or record takes 'delay' ticks on its own stream.

    Dependencies advance a stream's tail without blocking the caller.
    Advance time explicitly with advance() or synchronize(). With the
    default delay of zero, operations complete immediately.
    """

    def __init__(self, delay: int = 0):
        if delay < 0:
            raise ValueError("negative delay")
        self.delay = delay
        self.clock = 0
        self._streams = {kind: _Stream(self) for kind in ("compute", "comm", "copy", "io")}
        self._copies: list[tuple[int, int, Tensor, Tensor]] = []
        self._sequence = count()

    def allocate(self, spec: TensorSpec, pinned: bool = False) -> Tensor:
        # CPU-only torch builds have no page-locked host allocator.
        return torch.empty(
            spec.shape,
            dtype=getattr(torch, spec.dtype),
            pin_memory=pinned and torch.cuda.is_available(),
        )

    def stream(self, kind: Literal["compute", "comm", "copy", "io"]) -> StreamHandle:
        return self._streams[kind]

    def _stream(self, handle: StreamHandle) -> _Stream:
        if not isinstance(handle, _Stream) or handle.backend is not self:
            raise ValueError("foreign stream")
        return handle

    def _event(self, handle: EventHandle) -> _Event:
        if not isinstance(handle, _Event) or handle.backend is not self:
            raise ValueError("foreign event")
        return handle

    def record(self, stream: StreamHandle) -> _Event:
        queue = self._stream(stream)
        queue.ready_at = max(queue.ready_at, self.clock) + self.delay
        return _Event(self, queue.ready_at)

    def copy_(self, dst: Tensor, src: Tensor, stream: StreamHandle) -> EventHandle:
        event = self.record(stream)
        heapq.heappush(self._copies, (event.ready_at, next(self._sequence), dst, src))
        self.advance(0)
        return event

    def wait(self, stream: StreamHandle, event: EventHandle) -> None:
        queue = self._stream(stream)
        queue.ready_at = max(queue.ready_at, self._event(event).ready_at)

    def query(self, event: EventHandle) -> bool:
        return self._event(event).query()

    def synchronize(self, event: EventHandle) -> None:
        self.advance(max(0, self._event(event).ready_at - self.clock))

    def advance(self, ticks: int = 1) -> None:
        if ticks < 0:
            raise ValueError("time cannot run backwards")
        self.clock += ticks
        while self._copies and self._copies[0][0] <= self.clock:
            _, _, dst, src = heapq.heappop(self._copies)
            dst.copy_(src)

    def capture(self, key: GraphKey, fn: Callable[[], None]) -> GraphHandle:
        return _Graph(self, key, fn)

    def replay(self, handle: GraphHandle) -> None:
        if not isinstance(handle, _Graph) or handle.backend is not self:
            raise ValueError("foreign graph")
        handle.fn()
