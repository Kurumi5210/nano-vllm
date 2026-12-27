"""Domain driver for synchronous and one-step overlapped execution."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, Protocol, TypeVar

from nano_dycp.backends.cpu.attention import CpuMlaAttentionBackend, LengthMode
from nano_dycp.backends.cpu.comm_inproc import InProcessComm
from nano_dycp.backends.cpu.stream_event import CpuStreamEventBackend
from nano_dycp.backends.protocols import (
    AttentionBackend,
    CommBackend,
    KVPoolBackend,
    ModelAdapter,
    PeerTransferBackend,
    StreamEventBackend,
)
from nano_dycp.core.collective import BuddyGroupRegistry, CollectiveSchedule
from nano_dycp.core.types import (
    Completion,
    MigrationChannel,
    ModelSpec,
    PeerCopyCmd,
    RequestHandle,
    StepPlan,
    Team,
    TransferReceipt,
)
from nano_dycp.memory.migration import MigrationTransaction, PromotionCostModel
from nano_dycp.model.deepseek_mla import TinyDeepSeekAdapter, TinyWeights
from nano_dycp.scheduler.interface import EventBatch, RequestSpec
from nano_dycp.scheduler.py_scheduler import PythonSchedulerCore

from .worker import Worker

if TYPE_CHECKING:
    from nano_dycp import _C

T = TypeVar("T")


class DomainComm(CommBackend, Protocol):
    """The in-process domain also drives the lockstep rank programs."""

    def run(self, schedule: CollectiveSchedule, fn: Callable[[int, CommBackend], T]) -> list[T]: ...


class DomainBackend(Protocol):
    """Factories for the six runtime protocols, with shared domain transports."""

    @property
    def kv_pool(self) -> KVPoolBackend | None: ...
    @property
    def peer_transfer(self) -> PeerTransferBackend | None: ...
    def comm(self, registry: BuddyGroupRegistry) -> DomainComm: ...
    def model(self, spec: ModelSpec) -> ModelAdapter: ...
    def attention(self, rank: int, spec: ModelSpec, pre_w_uv: bool) -> AttentionBackend: ...
    def streams(self, rank: int) -> StreamEventBackend: ...


class DomainDriver(ABC):
    """Single-writer request and page lifecycle shared by both execution modes."""

    def __init__(
        self,
        world_size: int = 1,
        spec: ModelSpec = ModelSpec(),
        *,
        seed: int = 0,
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
        scheduler_backend: Literal["python", "cpp"] = "python",
    ) -> None:
        if scheduler_backend == "cpp":
            from nano_dycp.scheduler.cpp_scheduler import CppSchedulerCore

            scheduler_cls: type[PythonSchedulerCore | CppSchedulerCore] = CppSchedulerCore
        elif scheduler_backend == "python":
            scheduler_cls = PythonSchedulerCore
        else:
            raise ValueError("scheduler_backend must be 'python' or 'cpp'")

        self.zos_enabled = zos_enabled
        self.prev_step_state: EventBatch | None = None
        self.kv_pool = kv_pool
        self.peer_transfer = peer_transfer
        if model_ver == "tiny" and seed:
            model_ver = f"tiny-{seed}"
        self.scheduler = scheduler_cls(
            world_size,
            spec,
            blocks_per_rank=blocks_per_rank,
            max_tokens_per_rank=max_tokens_per_rank,
            long_threshold=long_threshold,
            long_width=long_width,
            pre_w_uv=pre_w_uv,
            zos_enabled=zos_enabled,
            kv_pool=self.kv_pool,
            peer_transfer=self.peer_transfer,
            prefix_caching=prefix_caching,
            write_through_l2=write_through_l2,
            migration_channel=MigrationChannel(migration_channel),
            promote_threshold=promote_threshold,
            max_num_seqs=max_num_seqs,
            also_persist_l2=also_persist_l2,
            promotion_cost=promotion_cost,
            model_ver=model_ver,
        )
        self.last_events = EventBatch()

    def submit(self, request: RequestSpec) -> RequestHandle:
        return self.scheduler.submit(request)

    def abort(self, handle: RequestHandle) -> None:
        self.scheduler.abort(handle)

    def promote(
        self,
        handle: RequestHandle,
        team: Team,
        *,
        channel: MigrationChannel | str | None = None,
        also_persist_l2: bool | None = None,
    ) -> "MigrationTransaction | _C.MigrationTransaction":
        selected = None if channel is None else MigrationChannel(channel)
        return self.scheduler.promote(
            handle, team, channel=selected, also_persist_l2=also_persist_l2
        )

    def _copy_prompt_pages(self, plan: StepPlan) -> tuple[TransferReceipt, ...]:
        """Synchronous DP prefill handoff, before any rank reads or writes KV."""
        receipts = []
        for local in plan.rank_plans:
            for cmd in local.transfer_cmds:
                if not isinstance(cmd, PeerCopyCmd):
                    raise ValueError("prompt handoff requires a peer copy")
                pools = self.scheduler.pages.pools
                if (
                    pools[cmd.src_rank].blocks[cmd.src_block].generation != cmd.src_generation
                    or pools[cmd.dst_rank].blocks[cmd.dst_block].generation != cmd.dst_generation
                ):
                    raise ValueError("stale handoff generation")
                receipt = self._copy_prompt(cmd)
                if receipt != TransferReceipt(
                    cmd.key,
                    cmd.src_block,
                    cmd.expected_bytes,
                    cmd.expected_bytes,
                    "ok",
                    cmd.dst_generation,
                ):
                    raise RuntimeError("invalid prompt handoff receipt")
                receipts.append(receipt)
        return tuple(receipts)

    @abstractmethod
    def _copy_prompt(self, cmd: PeerCopyCmd) -> TransferReceipt: ...

    def _check_capacity(self, plan: StepPlan, pending_io: bool) -> None:
        if (
            plan.empty
            and self.scheduler.has_pending
            and not self.scheduler.waiting
            and self.prev_step_state is None
            and not pending_io
        ):
            raise MemoryError("no request fits the available per-rank KV page capacity")

    @abstractmethod
    def step(self) -> StepPlan: ...

    def run(self) -> dict[RequestHandle, tuple[int, ...]]:
        """Drain the domain and return generated tokens keyed by incarnation."""
        while self.scheduler.has_pending or self.prev_step_state is not None:
            plan = self.step()
            if plan.empty and self.scheduler.io.stalled:
                self.scheduler.drain_io()
        self.scheduler.drain_io()
        return self.scheduler.outputs.copy()


class DomainEngine(DomainDriver):
    def __init__(
        self,
        world_size: int = 1,
        spec: ModelSpec = ModelSpec(),
        *,
        seed: int = 0,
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
        length_mode: LengthMode = "HOST_EXACT",
        backend: DomainBackend | None = None,
        scheduler_backend: Literal["python", "cpp"] = "python",
    ) -> None:
        if backend is not None:
            if kv_pool is None:
                kv_pool = backend.kv_pool
            if peer_transfer is None:
                peer_transfer = backend.peer_transfer
        super().__init__(
            world_size,
            spec,
            seed=seed,
            scheduler_backend=scheduler_backend,
            blocks_per_rank=blocks_per_rank,
            max_tokens_per_rank=max_tokens_per_rank,
            long_threshold=long_threshold,
            long_width=long_width,
            pre_w_uv=pre_w_uv,
            zos_enabled=zos_enabled,
            kv_pool=kv_pool,
            peer_transfer=peer_transfer,
            prefix_caching=prefix_caching,
            write_through_l2=write_through_l2,
            migration_channel=migration_channel,
            promote_threshold=promote_threshold,
            max_num_seqs=max_num_seqs,
            also_persist_l2=also_persist_l2,
            promotion_cost=promotion_cost,
            model_ver=model_ver,
        )
        registry = self.scheduler.registry
        self.comm: DomainComm = (
            InProcessComm(registry) if backend is None else backend.comm(registry)
        )
        checkpoint = TinyWeights.random(spec, seed) if backend is None else seed
        self.workers = []
        for rank in range(world_size):
            model = TinyDeepSeekAdapter(spec) if backend is None else backend.model(spec)
            model.load_weights(checkpoint, rank, world_size)
            attention = (
                CpuMlaAttentionBackend(spec, pre_w_uv, length_mode)
                if backend is None
                else backend.attention(rank, spec, pre_w_uv)
            )
            if attention.capabilities().length_mode != length_mode:
                raise ValueError("requested FIA length mode unavailable on this backend")
            self.workers.append(
                Worker(
                    rank,
                    registry,
                    model,
                    attention,
                    CpuStreamEventBackend() if backend is None else backend.streams(rank),
                    self.comm,
                    blocks_per_rank,
                )
            )
        regions = [region for worker in self.workers for region in worker.kv_regions]
        for transport in (self.kv_pool, self.peer_transfer):
            if transport is not None:
                transport.register(regions)

    def _copy_prompt(self, cmd: PeerCopyCmd) -> TransferReceipt:
        src, dst = self.workers[cmd.src_rank], self.workers[cmd.dst_rank]
        if self.prev_step_state is not None:
            src.streams.synchronize(src.sample_end_evt)
        stream = dst.streams.stream("copy")
        total = 0
        for key, region in src.regions.items():
            data = region[cmd.src_block]
            event = dst.streams.copy_(dst.regions[key][cmd.dst_block], data, stream)
            dst.streams.synchronize(event)
            total += data.nbytes
        if total != cmd.expected_bytes:
            raise ValueError("incomplete prompt transfer")
        # A single DP source uniquely identifies each block within
        # this request, epoch and tick.
        return TransferReceipt(
            cmd.key, cmd.src_block, cmd.expected_bytes, total, "ok", cmd.dst_generation
        )

    def _retire_previous(self, *, flush: bool) -> None:
        if self.prev_step_state is None:
            return
        for worker in self.workers:
            worker.streams.synchronize(worker.sample_end_evt)
            if flush:
                worker.finish_feedback()
                worker.feedback = None
                worker.last_broadcasts = {}
        self.scheduler.retire(self.prev_step_state)
        self.prev_step_state = None

    def _overlap(self, plan: StepPlan) -> tuple[Completion, ...]:
        if not any(rank.queries for rank in plan.rank_plans):
            self._retire_previous(flush=True)
            return ()

        # The sampling broadcasts follow all forward collectives globally.
        # Split at that boundary so only the scheduler thread retires N-1.
        ops = plan.schedule.ops
        layers = self.scheduler.spec.num_layers
        split = next((i for i, op in enumerate(ops) if op.layer_id == layers), len(ops))
        self.comm.run(
            CollectiveSchedule(ops[:split]),
            lambda rank, comm: self.workers[rank].forward_tick(plan),
        )
        self._retire_previous(flush=False)
        by_rank = self.comm.run(
            CollectiveSchedule(ops[split:]), lambda rank, comm: self.workers[rank].sample_tick()
        )
        completions = tuple(c for batch in by_rank for c in batch)
        for worker in self.workers:
            worker.stage_feedback(completions)
        self.prev_step_state = EventBatch(completions)
        return completions

    def run_tick(self, plan: StepPlan) -> EventBatch:
        if plan.world_size != len(self.workers):
            raise ValueError("plan belongs to a different domain")
        receipts = self._copy_prompt_pages(plan)

        if self.zos_enabled:
            if receipts:
                self.scheduler.retire(EventBatch(receipts=receipts))
            completions = self._overlap(plan)
        else:
            by_rank = self.comm.run(
                plan.schedule, lambda rank, comm: self.workers[rank].run_tick(plan)
            )
            completions = tuple(c for batch in by_rank for c in batch)
        for c in completions:
            self.scheduler.record_fence(c.key, self.workers[c.rank].sample_end_evt)
        return EventBatch(completions, receipts)

    def step(self) -> StepPlan:
        pending_io = self.scheduler.io.pending
        plan = self.scheduler.advance(overlap=self.prev_step_state or EventBatch())
        self._check_capacity(plan, pending_io)
        # Both schedulers describe an attention gather as one [T_g,H,D+1]
        # payload. Bind it to the worker's wire layout before launching ranks.
        layout = self.workers[0].attention.capabilities().gather_layout
        if layout is not None:
            ops = []
            for op in plan.schedule.ops:
                if op.op_kind != "all_gather_into":
                    ops.append(op)
                elif layout == "packed_fp32":
                    ops.append(replace(op, dtype="float32"))
                else:
                    t, h, width = op.shape
                    ops.append(replace(op, shape=(t, h, width - 1)))
                    ops.append(replace(op, shape=(t, h), dtype="float32", ordinal=1))
            plan = replace(plan, schedule=CollectiveSchedule(tuple(ops)))
        self.last_events = self.run_tick(plan)
        if not self.zos_enabled:
            self.scheduler.retire(self.last_events)
        return plan

    def close(self) -> None:
        """Quiesce all operations before dropping registered buffers."""
        self._retire_previous(flush=True)
        self.scheduler.close()
        for transport in (self.kv_pool, self.peer_transfer):
            if transport is not None:
                transport.unregister()
        self.comm.close()
