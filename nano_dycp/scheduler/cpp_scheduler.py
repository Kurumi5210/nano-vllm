"""Python transport driver for the single-writer C++ scheduler."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from time import sleep

from nano_dycp import _C
from nano_dycp.backends.protocols import EventHandle, KVPoolBackend, PeerTransferBackend
from nano_dycp.core.abi import unpack_step_plan
from nano_dycp.core.types import (
    MigrationChannel,
    ModelSpec,
    PeerCopyCmd,
    RequestHandle,
    RequestKey,
    StepPlan,
    Team,
    TransferGetCmd,
    TransferPutCmd,
)
from nano_dycp.memory.migration import PromotionCostModel

from .interface import CanonicalState, EventBatch, PrefixLookup, RequestSpec
from .py_scheduler import _lookup


class CppSchedulerCore:
    """Keep Python backend objects outside native transitions and continuations."""

    def __init__(
        self,
        world_size: int = 1,
        spec: ModelSpec = ModelSpec(),
        *,
        blocks_per_rank: int = 128,
        max_tokens_per_rank: int = 128,
        long_threshold: int = 32,
        long_width: int | None = None,
        pre_w_uv: bool = True,
        zos_enabled: bool = False,
        kv_pool: KVPoolBackend | None = None,
        peer_transfer: PeerTransferBackend | None = None,
        prefix_caching: bool = False,
        write_through_l2: bool = False,
        migration_channel: MigrationChannel = MigrationChannel.AUTO,
        promote_threshold: int | None = None,
        max_num_seqs: int | None = None,
        also_persist_l2: bool = False,
        promotion_cost: PromotionCostModel | None = None,
        model_ver: str = "tiny",
    ) -> None:
        self.spec = spec
        self.max_tokens_per_rank = max_tokens_per_rank
        self.long_threshold = long_threshold
        self.long_width = world_size if long_width is None else long_width
        self.pre_w_uv = pre_w_uv
        self.zos_enabled = zos_enabled
        self.prefix_caching = prefix_caching
        self.write_through_l2 = write_through_l2
        self.migration_channel = MigrationChannel(migration_channel)
        self.promote_threshold = promote_threshold
        self.max_num_seqs = max_num_seqs
        self.also_persist_l2 = also_persist_l2
        self.promotion_cost = promotion_cost
        cost = None
        if promotion_cost is not None:
            cost = (
                promotion_cost.dp_step - promotion_cost.cp_step,
                promotion_cost.migration[self.migration_channel],
            )
        self._native = _C.SchedulerCore(
            world_size,
            spec,
            blocks_per_rank=blocks_per_rank,
            max_tokens_per_rank=max_tokens_per_rank,
            long_threshold=long_threshold,
            long_width=self.long_width,
            pre_w_uv=pre_w_uv,
            zos_enabled=zos_enabled,
            has_pool=kv_pool is not None,
            has_peer=peer_transfer is not None,
            prefix_caching=prefix_caching,
            write_through_l2=write_through_l2,
            migration_channel=self.migration_channel.value,
            promote_threshold=promote_threshold,
            max_num_seqs=max_num_seqs,
            also_persist_l2=also_persist_l2,
            promotion_cost=cost,
            model_ver=model_ver,
        )
        self.pages = self._native.pages
        self.registry = self.pages.registry
        self.prefix_dir = self._native.prefix_dir
        self.io = self._native.io
        self.io.pool = kv_pool
        self.io.peer = peer_transfer
        self.io.directory = self.prefix_dir
        self.migrations: dict[RequestHandle, _C.MigrationTransaction] = {}
        self._fences: dict[RequestHandle, EventHandle] = {}
        self._lookups: dict[RequestHandle, tuple[RequestKey, Future[PrefixLookup]]] = {}
        self._lookup_thread = ThreadPoolExecutor(max_workers=1)

    @property
    def tick(self) -> int:
        return self._native.tick

    @property
    def has_pending(self) -> bool:
        return self._native.has_pending

    @property
    def waiting(self) -> bool:
        return self._native.waiting

    @property
    def outputs(self) -> dict[RequestHandle, tuple[int, ...]]:
        return self._native.outputs

    def snapshot(self) -> CanonicalState:
        return self._native.snapshot()

    def submit(self, request: RequestSpec) -> RequestHandle:
        handle, names = self._native.submit(request)
        if names:
            assert self.io.pool is not None
            key = RequestKey(*handle, 0, self.tick)
            future = self._lookup_thread.submit(_lookup, self.io.pool, key, names)
            self._lookups[handle] = key, future
        return handle

    def abort(self, handle: RequestHandle) -> None:
        self._native.abort(handle)
        self._service_actions()

    def record_fence(self, key: RequestKey, fence: EventHandle) -> None:
        if self._native.record_fence(key):
            self._fences[key.handle] = fence

    def promote(
        self,
        handle: RequestHandle,
        team: Team,
        *,
        channel: MigrationChannel | None = None,
        also_persist_l2: bool | None = None,
    ) -> _C.MigrationTransaction:
        selected = MigrationChannel(channel or self.migration_channel)
        persist = self.also_persist_l2 if also_persist_l2 is None else also_persist_l2
        try:
            self._native.promote(handle, team, selected.value, persist)
        except IndexError:
            raise KeyError(handle) from None
        self._collect_migrations()
        return self.migrations[handle]

    def _collect_migrations(self) -> None:
        self.migrations.update(self._native.take_migrations())

    def _transfer(self, cmd: PeerCopyCmd | TransferGetCmd | TransferPutCmd) -> int:
        try:
            if isinstance(cmd, PeerCopyCmd):
                assert self.io.peer is not None
                return self.io.peer.submit_peer_copy(cmd)
            assert self.io.pool is not None
            if isinstance(cmd, TransferGetCmd):
                return self.io.pool.submit_get(cmd)
            return self.io.pool.submit_put(cmd)
        except (ValueError, OSError, RuntimeError):
            # The coordinator releases the pins and reports a failed submission.
            return -1

    def _dispatch(self, action: _C.Action) -> int:
        if action[0] == "transfer":
            return self._transfer(action[1])
        if action[0] == "route":
            assert self.io.peer is not None
            return int(self.io.peer.can_direct_transfer(action[1], action[2]))
        if action[0] == "fence":
            handle = action[1].handle
            fence = self._fences.get(handle)
            self.migrations[handle].compute_fence = fence
            return int(fence is None or fence.query())
        if action[0] == "cancel":
            assert self.io.pool is not None
            self.io.pool.cancel(action[1])
        elif action[0] == "forget":
            handle = action[1]
            self._fences.pop(handle, None)
            lookup = self._lookups.pop(handle, None)
            if lookup is not None:
                lookup[1].cancel()
        return 0

    def _service_actions(self) -> None:
        # A route decision or upload completion may queue another transfer.
        while actions := self._native.actions():
            self._native.acknowledge([self._dispatch(action) for action in actions])

    def _poll_io(self, *, include_lookups: bool = True) -> EventBatch:
        lookups: tuple[PrefixLookup, ...] = ()
        if include_lookups and self._lookups:
            pending = self._lookups.values()
            if not any(f.done() for _, f in pending):
                sleep(0)
            lookups = tuple(f.result() for _, f in pending if f.done())
        return EventBatch(
            lookups=lookups,
            pool_receipts=tuple(self.io.pool.poll()) if self.io.pool is not None else (),
            peer_receipts=tuple(self.io.peer.poll()) if self.io.peer is not None else (),
        )

    def _retire(self, events: EventBatch, *, begin_tick: bool) -> None:
        self._native.retire(events, begin_tick)
        for lookup in events.lookups:
            handle = lookup.key.handle
            pending = self._lookups.get(handle)
            if pending is not None and pending[0] == lookup.key:
                del self._lookups[handle]
        self._service_actions()

    def retire(self, events: EventBatch) -> None:
        self._retire(events, begin_tick=False)

    def advance_bytes(
        self, events: EventBatch = EventBatch(), *, overlap: EventBatch = EventBatch()
    ) -> bytes:
        """Return an owned Plan v1 frame after completing a single tick."""
        self._retire(events, begin_tick=True)
        self.retire(self._poll_io())
        frame = self._native.advance_bytes(overlap.completions)
        while True:
            self._collect_migrations()
            self._service_actions()
            if frame is not None:
                return frame
            frame = self._native.advance_bytes()

    def advance(
        self, events: EventBatch = EventBatch(), *, overlap: EventBatch = EventBatch()
    ) -> StepPlan:
        return unpack_step_plan(self.advance_bytes(events, overlap=overlap))

    def drain(self) -> StepPlan:
        return self.advance()

    def drain_io(self) -> None:
        """Quiesce every transfer, including GETs chained from relay PUTs."""
        while wave := self.io.tickets():
            for backend in (self.io.pool, self.io.peer):
                if backend is not None:
                    backend.drain()
            self.retire(self._poll_io(include_lookups=False))
            if not set(wave).isdisjoint(self.io.tickets()):
                raise RuntimeError("backend drained without a terminal receipt")
        self._native.progress_prefixes()

    def close(self) -> None:
        self._native.abort_all()
        self._service_actions()
        self._lookup_thread.shutdown(cancel_futures=True)
        self.drain_io()
