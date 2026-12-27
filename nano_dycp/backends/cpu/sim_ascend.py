"""Restrictive CPU plugin for exercising the Ascend runtime contracts."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from math import prod
from typing import TypeVar
from weakref import WeakValueDictionary

import torch
from torch import Tensor

from nano_dycp.backends.protocols import (
    CommBackend,
    CommSession,
    EventHandle,
    GraphHandle,
    StreamHandle,
)
from nano_dycp.core.collective import BuddyGroupRegistry, CollectiveSchedule
from nano_dycp.core.types import (
    AttentionCapabilities,
    DeviceFeedback,
    GraphKey,
    KVRegion,
    KVRegionSpec,
    ModelSpec,
    PeerCopyCmd,
    PreparedStep,
    RankPlan,
    RegionHandles,
    TensorSpec,
    TransferGetCmd,
    TransferPutCmd,
    TransferReceipt,
)
from nano_dycp.model.deepseek_mla import TinyDeepSeekAdapter

from .attention import CpuMlaAttentionBackend
from .comm_inproc import InProcessComm
from .kv_pool_shm import LocalShmKVPool
from .peer_transfer import InProcessPeerTransfer
from .stream_event import CpuStreamEventBackend, _Graph


class SimAscendStreamEventBackend(CpuStreamEventBackend):
    """Delay every operation, including host copies and compute consumers."""

    def __init__(self, delay: int = 2, alignment: int = 64):
        if delay < 1 or alignment < 1 or alignment & (alignment - 1):
            raise ValueError("require a positive delay and power-of-two alignment")
        super().__init__(delay)
        self.alignment = alignment
        self.schedule_signature = CollectiveSchedule().signature()
        self.graph_key: GraphKey | None = None
        self.writes: dict[int, EventHandle] = {}
        # Both CPU transports issue disjoint tickets. A timeout retains the
        # hazard until a second receipt confirms the DMA has stopped.
        self.loading: dict[int, int] = {}
        self.sending: dict[int, int] = {}
        self._copies_to_host: WeakValueDictionary[int, EventHandle] = WeakValueDictionary()
        self._synced: WeakValueDictionary[int, EventHandle] = WeakValueDictionary()

    def allocate(self, spec: TensorSpec, pinned: bool = False) -> Tensor:
        # Keep the base allocation alive through the aligned view.
        size = prod(spec.shape)
        item = getattr(torch, spec.dtype).itemsize
        raw = super().allocate(TensorSpec((size + self.alignment // item,), spec.dtype), pinned)
        offset = (-raw.data_ptr() % self.alignment) // item
        return raw.narrow(0, offset, size).view(spec.shape)

    def copy_(self, dst: Tensor, src: Tensor, stream: StreamHandle) -> EventHandle:
        event = super().copy_(dst, src, stream)
        if stream is self.stream("copy") and dst.ndim == 1 and dst.dtype == torch.long:
            self._copies_to_host[id(event)] = event
        return event

    def synchronize(self, event: EventHandle) -> None:
        super().synchronize(event)
        if self._copies_to_host.get(id(event)) is event:
            self._synced[id(event)] = event

    def synchronized(self, event: EventHandle | None) -> bool:
        # A different event on the same stream can advance the virtual clock
        # past this fence. Require the explicit D2H dependency as well.
        return event is not None and self._synced.get(id(event)) is event and event.query()

    def replay(self, handle: GraphHandle) -> None:
        if isinstance(handle, _Graph):
            if handle.key.collective_schedule_sig != self.schedule_signature:
                raise ValueError("graph collective schedule signature mismatch")
            if self.graph_key is not None and handle.key != self.graph_key:
                raise ValueError("graph key mismatch")
        super().replay(handle)


@dataclass
class _StaticGraph:
    metadata: dict[str, Tensor]
    scratch: dict[int, Tensor]
    handle: GraphHandle


class SimAscendAttentionBackend(CpuMlaAttentionBackend):
    """Stage HOST_EXACT metadata at fixed addresses for each graph signature."""

    def __init__(
        self,
        spec: ModelSpec,
        pre_w_uv: bool = True,
        *,
        supported_block_sizes: tuple[int, ...] = (4, 128),
        streams: SimAscendStreamEventBackend | None = None,
    ):
        if spec.block_size not in supported_block_sizes:
            raise ValueError("unsupported Ascend block size")
        super().__init__(spec, pre_w_uv)
        self.supported_block_sizes = supported_block_sizes
        self.streams = streams or SimAscendStreamEventBackend()
        self.graphs: dict[GraphKey, _StaticGraph] = {}
        self._last_use: dict[int, EventHandle] = {}
        self._inputs: PreparedStep
        self._active: GraphKey

    def capabilities(self) -> AttentionCapabilities:
        return AttentionCapabilities("HOST_EXACT", self.supported_block_sizes, supports_graphs=True)

    def kv_layout(self, model_spec: ModelSpec) -> list[KVRegionSpec]:
        if model_spec.block_size not in self.supported_block_sizes:
            raise ValueError("unsupported Ascend block size")
        return [
            replace(region, alignment=self.streams.alignment)
            for region in super().kv_layout(model_spec)
        ]

    def _capture(self, key: GraphKey, step: PreparedStep) -> _StaticGraph:
        fields = (
            "token_ids",
            "positions",
            "local_kv_lens",
            "write_slots",
            "block_tables",
            "is_padding",
        )
        metadata = {name: torch.empty_like(getattr(step, name)) for name in fields}
        plan = step.rank_plan
        groups = BuddyGroupRegistry(plan.world_size)
        width = self.spec.v_head_dim if self.pre_w_uv else self.spec.kv_lora_rank
        scratch = {}
        for gid, rows in plan.per_group_merge_indices:
            shape = (
                len(groups.members(gid)),
                len(rows),
                self.spec.num_heads,
                width + 1,
            )
            scratch[gid] = self.streams.allocate(TensorSpec(shape, self.spec.dtype))

        def stage() -> None:
            for name, dst in metadata.items():
                src = getattr(self._inputs, name)
                if src.shape != dst.shape or src.dtype != dst.dtype:
                    raise ValueError("static graph input layout changed")
                dst.copy_(src)

        return _StaticGraph(metadata, scratch, self.streams.capture(key, stage))

    def prepare(
        self, rank_plan: RankPlan, prev_feedback: DeviceFeedback | None, slot_id: int
    ) -> PreparedStep:
        if slot_id not in (0, 1):
            raise ValueError("graph slot must belong to the double buffer")
        if slot_id in self._last_use and not self._last_use[slot_id].query():
            raise RuntimeError("graph metadata still in use")
        if self.streams.loading and any(
            page in self.streams.loading.values()
            for table in rank_plan.block_tables
            for page in table
        ):
            raise RuntimeError("cannot consume a page before DMA completes")
        if prev_feedback is not None or any(q.remap_key for q in rank_plan.queries):
            if prev_feedback is None or not self.streams.synchronized(prev_feedback.d2h_event):
                raise RuntimeError("HOST_EXACT requires synchronized D2H accepted counts")
            device = prev_feedback.accepted_counts_device
            if device is not None and tuple(device.tolist()) != prev_feedback.accepted_counts_host:
                raise RuntimeError("D2H accepted counts do not match the device")
        step = super().prepare(rank_plan, prev_feedback, slot_id)
        if self.streams.sending and any(
            slot // self.spec.block_size in self.streams.sending.values()
            for slot in step.write_slots.tolist()
            if slot >= 0
        ):
            raise RuntimeError("cannot overwrite a page before DMA completes")
        key = GraphKey(
            "target",
            int(any(q.is_prefill for q in rank_plan.queries)),
            rank_plan.num_tokens,
            f"mla-b{self.spec.block_size}-cols{step.block_tables.shape[1]}",
            self.spec.dtype,
            self.streams.schedule_signature,
            rank_plan.ep_capacity,
            slot_id,
        )
        if key not in self.graphs:
            self.graphs[key] = self._capture(key, step)
        self._inputs, self._active = step, key
        self.streams.graph_key = key
        graph = self.graphs[key]
        self.streams.replay(graph.handle)
        return replace(
            step,
            token_ids=graph.metadata["token_ids"],
            positions=graph.metadata["positions"],
            local_kv_lens=graph.metadata["local_kv_lens"],
            write_slots=graph.metadata["write_slots"],
            block_tables=graph.metadata["block_tables"],
            is_padding=graph.metadata["is_padding"],
        )

    def _gather_buffer(self, prepared: PreparedStep, gid: int, count: int, pack: Tensor) -> Tensor:
        key = self._active
        if (
            key.buffer_slot != prepared.slot_id
            or key.collective_schedule_sig != self.streams.schedule_signature
            or prepared.block_tables is not self.graphs[key].metadata["block_tables"]
        ):
            raise RuntimeError("scratch belongs to a different graph")
        scratch = self.graphs[key].scratch[gid]
        if scratch.shape != (count, *pack.shape) or scratch.dtype != pack.dtype:
            raise ValueError("static scratch layout mismatch")
        return scratch

    def write_kv(
        self,
        prepared: PreparedStep,
        kv_regions: RegionHandles,
        k_nope: Tensor,
        k_pe: Tensor,
        layer_id: int,
    ) -> None:
        super().write_kv(prepared, kv_regions, k_nope, k_pe, layer_id)
        fence = self.streams.record(self.streams.stream("compute"))
        self._last_use[prepared.slot_id] = fence
        for slot in prepared.write_slots.tolist():
            if slot >= 0:
                self.streams.writes[slot // self.spec.block_size] = fence


T = TypeVar("T")


class _SimComm(InProcessComm):
    def __init__(self, registry: BuddyGroupRegistry, streams: list[SimAscendStreamEventBackend]):
        super().__init__(registry)
        self.streams = streams
        self.consumers: dict[tuple[int, int, int], EventHandle] = {}

    def run(self, schedule: CollectiveSchedule, fn: Callable[[int, CommBackend], T]) -> list[T]:
        signature = schedule.signature()
        for streams in self.streams:
            streams.schedule_signature = signature
        return super().run(schedule, fn)

    @contextmanager
    def session(self, group_id: int, slot_id: int) -> Iterator[CommSession]:
        rank = self._local.rank
        streams = self.streams[rank]
        key = rank, group_id, slot_id
        if key in self.consumers:
            streams.synchronize(self.consumers[key])
        with super().session(group_id, slot_id) as session:
            yield session
            # The gather is complete, but reduction still reads the buffer.
            compute = streams.stream("compute")
            streams.wait(compute, streams.record(streams.stream("comm")))
            self.consumers[key] = streams.record(compute)
            session.retain_until(self.consumers[key])


class _SimPool(LocalShmKVPool):
    def __init__(self, backend: SimAscendRestrictiveBackend):
        super().__init__(delay_ticks=backend.delay)
        self.backend = backend

    def register(self, regions: list[KVRegion]) -> None:
        self.backend.check_regions(regions, self.regions)
        super().register(regions)

    def submit_put(self, cmd: TransferPutCmd) -> int:
        self.backend.check_write(cmd.src_rank, cmd.src_block)
        ticket = super().submit_put(cmd)
        self.backend.streams(cmd.src_rank).sending[ticket] = cmd.src_block
        return ticket

    def submit_get(self, cmd: TransferGetCmd) -> int:
        self.backend.check_write(cmd.dst_rank, cmd.dst_block, destination=True)
        ticket = super().submit_get(cmd)
        self.backend.streams(cmd.dst_rank).loading[ticket] = cmd.dst_block
        return ticket

    def poll(self) -> list[TransferReceipt]:
        return self.backend.retire_dma(super().poll())


class _SimPeer(InProcessPeerTransfer):
    def __init__(self, backend: SimAscendRestrictiveBackend):
        super().__init__(delay_ticks=backend.delay)
        self.backend = backend

    def register(self, regions: list[KVRegion]) -> None:
        self.backend.check_regions(regions, self.regions)
        super().register(regions)

    def submit_peer_copy(self, cmd: PeerCopyCmd) -> int:
        self.backend.check_write(cmd.src_rank, cmd.src_block)
        self.backend.check_write(cmd.dst_rank, cmd.dst_block, destination=True)
        ticket = super().submit_peer_copy(cmd)
        self.backend.streams(cmd.src_rank).sending[ticket] = cmd.src_block
        self.backend.streams(cmd.dst_rank).loading[ticket] = cmd.dst_block
        return ticket

    def poll(self) -> list[TransferReceipt]:
        return self.backend.retire_dma(super().poll())


class SimAscendRestrictiveBackend:
    """One domain's backend factories, registered transports and rank streams."""

    def __init__(
        self,
        *,
        supported_block_sizes: tuple[int, ...] = (4, 128),
        alignment: int = 64,
        delay: int = 2,
    ):
        self.supported_block_sizes = supported_block_sizes
        self.alignment, self.delay = alignment, delay
        self._streams: dict[int, SimAscendStreamEventBackend] = {}
        self.streams(0)
        self.kv_pool = _SimPool(self)
        self.peer_transfer = _SimPeer(self)

    def streams(self, rank: int) -> SimAscendStreamEventBackend:
        if rank not in self._streams:
            self._streams[rank] = SimAscendStreamEventBackend(self.delay, self.alignment)
        return self._streams[rank]

    def comm(self, registry: BuddyGroupRegistry) -> InProcessComm:
        return _SimComm(registry, [self.streams(r) for r in range(registry.world_size)])

    def attention(
        self, rank: int, spec: ModelSpec, pre_w_uv: bool = True
    ) -> SimAscendAttentionBackend:
        return SimAscendAttentionBackend(
            spec,
            pre_w_uv,
            supported_block_sizes=self.supported_block_sizes,
            streams=self.streams(rank),
        )

    def model(self, spec: ModelSpec) -> TinyDeepSeekAdapter:
        return TinyDeepSeekAdapter(spec)

    def check_regions(self, regions: list[KVRegion], registered: dict[int, KVRegion]) -> None:
        buffers = dict(registered)
        for region in regions:
            if region.alignment < self.alignment or region.storage.data_ptr() % self.alignment:
                raise ValueError("KVRegion alignment does not satisfy Ascend registration")
            if region.component not in ("k_nope", "k_pe"):
                raise ValueError("Ascend requires separate MLA component buffers")
            if region.storage.ndim != 3 or region.storage.size(1) not in self.supported_block_sizes:
                raise ValueError("unsupported Ascend region block size")
            buffers[region.region_id] = region
        intervals = sorted(
            (r.storage.data_ptr(), r.storage.data_ptr() + r.storage.nbytes)
            for r in buffers.values()
        )
        if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
            raise ValueError("MLA component buffers overlap")

    def check_write(self, rank: int, block: int, *, destination: bool = False) -> None:
        streams = self.streams(rank)
        if block in streams.loading.values() or destination and block in streams.sending.values():
            raise RuntimeError("overlapping DMA writes")
        fence = streams.writes.get(block)
        if fence is not None and not fence.query():
            raise RuntimeError("DMA attempted before KV compute fence")

    def retire_dma(self, receipts: list[TransferReceipt]) -> list[TransferReceipt]:
        for receipt in receipts:
            if receipt.status not in ("timeout", "unquiesced"):
                for streams in self._streams.values():
                    streams.loading.pop(receipt.ticket, None)
                    streams.sending.pop(receipt.ticket, None)
        return receipts
