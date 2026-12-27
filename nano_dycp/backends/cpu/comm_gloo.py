"""Spawned CPU ranks with canonical Buddy groups and blocking Gloo collectives."""

from __future__ import annotations

import multiprocessing as mp
import os
import socket
import traceback
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from datetime import timedelta
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from select import PIPE_BUF
from threading import Lock, Thread
from time import monotonic
from types import TracebackType
from typing import Literal, Self

import torch
import torch.distributed as dist
from torch import Tensor

from nano_dycp._C import ShmBroadcast
from nano_dycp.backends.protocols import CommSession, KVPoolBackend, WorkHandle
from nano_dycp.core.abi import (
    pack_completions,
    pack_step_plan,
    unpack_completions,
    unpack_step_plan,
)
from nano_dycp.core.collective import BuddyGroupRegistry, CollectiveOp, CollectiveSchedule
from nano_dycp.core.types import (
    Completion,
    MigrationChannel,
    ModelSpec,
    PeerCopyCmd,
    StepPlan,
    TransferReceipt,
)
from nano_dycp.engine.engine import DomainDriver
from nano_dycp.engine.worker import Worker
from nano_dycp.memory.migration import PromotionCostModel
from nano_dycp.model.deepseek_mla import TinyDeepSeekAdapter
from nano_dycp.scheduler.cpp_scheduler import CppSchedulerCore
from nano_dycp.scheduler.interface import EventBatch

from ._comm import CompletedWork, ScratchSession, check_collective
from .attention import CpuMlaAttentionBackend, LengthMode
from .kv_pool_shm import LocalShmKVPool
from .peer_transfer import ShmKVArena, ShmPeerTransfer
from .stream_event import CpuStreamEventBackend


class GlooComm:
    """A rank endpoint. All world ranks enter group construction in Buddy id order."""

    def __init__(self, rank: int, registry: BuddyGroupRegistry, *, timeout_s: float = 30.0) -> None:
        self.rank = rank
        self.registry = registry
        self._timeout = timedelta(seconds=timeout_s)
        self._groups: dict[int, dist.ProcessGroup] = {}
        self._scratch: dict[tuple[int, int], ScratchSession] = {}
        self._pending: Iterator[CollectiveOp] | None = None
        self._last_key: tuple[int, int, int, int, int] | None = None
        self._owns_world = not dist.is_initialized()
        if self._owns_world:
            dist.init_process_group(
                "gloo", rank=rank, world_size=registry.world_size, timeout=self._timeout
            )
        elif dist.get_rank() != rank or dist.get_world_size() != registry.world_size:
            raise ValueError("Gloo rank or world size disagrees with the domain")
        try:
            self.create_groups(registry)
        except BaseException:
            self.close()
            raise

    def create_groups(self, registry: BuddyGroupRegistry) -> None:
        if registry.groups != self.registry.groups:
            raise ValueError("cannot replace a live Buddy topology")
        if self._groups:
            return
        for gid, members in enumerate(registry.groups):
            group = dist.new_group(list(members), backend="gloo", timeout=self._timeout)
            if self.rank in members:
                self._groups[gid] = group

    @contextmanager
    def scheduled(self, schedule: CollectiveSchedule) -> Iterator[None]:
        """Check each call against this rank's subsequence of the global schedule."""
        assert self._pending is None, "nested collective schedule"
        if schedule.ops and self._last_key is not None:
            assert schedule.ops[0].order_key > self._last_key, "collective order regressed"
        self._pending = (op for op in schedule.ops if op.group_id in self._groups)
        try:
            yield
            assert next(self._pending, None) is None, f"rank {self.rank} skipped a collective"
            if schedule.ops:
                self._last_key = schedule.ops[-1].order_key
        finally:
            self._pending = None

    def _group(
        self, group_id: int, kind: str, inp: Tensor, src: int | None = None
    ) -> dist.ProcessGroup:
        if self._pending is not None:
            op = next(self._pending, None)
            assert op is not None, f"rank {self.rank} entered an extra collective"
            check_collective(self.rank, op, group_id, kind, inp, src)
        return self._groups[group_id]

    @contextmanager
    def session(self, group_id: int, slot_id: int) -> Iterator[CommSession]:
        assert group_id in self._groups
        key = group_id, slot_id
        previous = self._scratch.get(key)
        assert previous is None or previous.reusable(), "scratch still in use"
        session = self._scratch[key] = ScratchSession()
        try:
            yield session
        finally:
            session.active = False

    def all_gather_into(self, group_id: int, out: Tensor, inp: Tensor) -> WorkHandle:
        group = self._group(group_id, "all_gather_into", inp)
        width = len(self.registry.members(group_id))
        stacked = (width, *inp.shape)
        flat = (width * inp.size(0), *inp.shape[1:]) if inp.ndim else stacked
        if out.shape not in (stacked, flat) or out.dtype != inp.dtype:
            raise ValueError("incorrect gather output layout")
        if inp.numel():
            buf = out.contiguous()
            dist.all_gather_into_tensor(buf.view(-1), inp.contiguous().view(-1), group=group)
            if buf is not out:
                out.copy_(buf)
        return CompletedWork()

    def broadcast_(self, group_id: int, tensor: Tensor, group_src: int) -> WorkHandle:
        group = self._group(group_id, "broadcast_", tensor, group_src)
        src = dist.get_global_rank(group, group_src)
        buf = tensor.contiguous()
        dist.broadcast(buf, src=src, group=group)
        if buf is not tensor:
            tensor.copy_(buf)
        return CompletedWork()

    def all_reduce_(self, group_id: int, tensor: Tensor, op: str = "sum") -> WorkHandle:
        group = self._group(group_id, "all_reduce_", tensor)
        reductions = {
            "sum": dist.ReduceOp.SUM,
            "max": dist.ReduceOp.MAX,
            "min": dist.ReduceOp.MIN,
            "prod": dist.ReduceOp.PRODUCT,
        }
        buf = tensor.contiguous()
        dist.all_reduce(buf, op=reductions[op], group=group)
        if buf is not tensor:
            tensor.copy_(buf)
        return CompletedWork()

    def all_to_all_v(
        self,
        group_id: int,
        out: Tensor,
        inp: Tensor,
        out_splits: list[int],
        in_splits: list[int],
    ) -> WorkHandle:
        group = self._group(group_id, "all_to_all_v", inp)
        width = len(self.registry.members(group_id))
        if (
            len(in_splits) != width
            or len(out_splits) != width
            or min(*in_splits, *out_splits) < 0
            or inp.ndim == 0
            or sum(in_splits) != inp.size(0)
            or out.shape != (sum(out_splits), *inp.shape[1:])
            or out.dtype != inp.dtype
        ):
            raise ValueError("invalid all-to-all layout")

        # A local zero is not a group-wide decision. Agree on the split matrix
        # before choosing a collective, including ranks with no input or output.
        sizes = torch.tensor([in_splits, out_splits], dtype=torch.long)
        matrix = sizes.new_empty((width, 2, width))
        dist.all_gather_into_tensor(matrix.flatten(), sizes.flatten(), group=group)
        sends = matrix[:, 0]
        if not torch.equal(sends, matrix[:, 1].T):
            raise ValueError("all-to-all split mismatch")
        if (sends == 0).any():
            local = self.registry.local_rank(group_id, self.rank)
            rows = max(1, int(sends.sum(dim=1).max()))
            padded = inp.new_zeros((rows, *inp.shape[1:]))
            padded[: inp.size(0)].copy_(inp)
            gathered = inp.new_empty((width, *padded.shape))
            dist.all_gather_into_tensor(gathered.flatten(0, 1), padded, group=group)
            starts = sends[:, :local].sum(dim=1).tolist()
            for src, part in enumerate(out.split(out_splits)):
                part.copy_(gathered[src].narrow(0, starts[src], out_splits[src]))
        else:
            buf = out.contiguous()
            dist.all_to_all_single(buf, inp.contiguous(), out_splits, in_splits, group=group)
            if buf is not out:
                out.copy_(buf)
        return CompletedWork()

    def close(self) -> None:
        assert all(s.reusable() for s in self._scratch.values()), "scratch still in use"
        self._scratch.clear()
        if dist.is_initialized():
            if self._owns_world:
                # PyTorch shuts down every subgroup before clearing WORLD.
                dist.destroy_process_group()
                self._owns_world = False
            else:
                for group in reversed(self._groups.values()):
                    dist.destroy_process_group(group)
        self._groups.clear()


@dataclass(frozen=True)
class _WorkerConfig:
    name: str
    port: int
    world_size: int
    spec: ModelSpec
    seed: int
    blocks_per_rank: int
    pre_w_uv: bool
    length_mode: LengthMode
    zos_enabled: bool
    timeout_s: float


def _send_reply(pipe: Connection, data: bytes) -> None:
    # Each write, including Connection's four-byte length, must be atomic.
    # Otherwise a process stopped mid-reply could strand recv_bytes() past
    # the supervisor deadline even after wait() reported a readable pipe.
    chunk = PIPE_BUF - 5
    for start in range(0, len(data), chunk):
        end = start + chunk
        pipe.send_bytes((b"+" if end < len(data) else b".") + data[start:end])


def _worker_main(rank: int, cfg: _WorkerConfig, arena: ShmKVArena, replies: Connection) -> None:
    """Only the bootstrap uses spawn serialization. All tick traffic is binary."""
    os.environ.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(cfg.port),
    )
    if any(name == "lo" for _, name in socket.if_nameindex()):
        os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.set_num_threads(1)
    with replies, ExitStack() as resources:
        resources.callback(arena.close)
        try:
            ring = ShmBroadcast.attach(cfg.name, rank)
            resources.callback(ring.close)
            _send_reply(replies, b"ATTACHED")
            registry = BuddyGroupRegistry(cfg.world_size)
            comm = GlooComm(rank, registry, timeout_s=cfg.timeout_s)
            resources.callback(comm.close)
            model = TinyDeepSeekAdapter(cfg.spec)
            model.load_weights(cfg.seed, rank, cfg.world_size)
            worker = Worker(
                rank,
                registry,
                model,
                CpuMlaAttentionBackend(cfg.spec, cfg.pre_w_uv, cfg.length_mode),
                CpuStreamEventBackend(),
                comm,
                cfg.blocks_per_rank,
                kv_regions=arena.regions,
            )
            _send_reply(replies, b"READY")
            while True:
                # A user can pause between steps much longer than a collective.
                frame = ring.recv(timeout_ms=max(300_000, int(cfg.timeout_s * 2000)))
                if frame == b"STOP":
                    worker.finish_feedback()
                    return
                plan = unpack_step_plan(frame)
                if plan.world_size != cfg.world_size:
                    raise ValueError("plan belongs to a different domain")
                with comm.scheduled(plan.schedule):
                    events = worker.run_tick(plan, zos_enabled=cfg.zos_enabled)
                ring.ack(plan.tick)
                _send_reply(replies, pack_completions(plan.tick, events))
        except Exception:
            with suppress(OSError):
                _send_reply(replies, b"ERROR" + traceback.format_exc().encode())
            raise


@dataclass(frozen=True)
class _ExecutionFence:
    """Snapshot the acquire load of the rank's post-sampling acknowledgement."""

    tick: int
    completed: int

    def query(self) -> bool:
        return self.completed >= self.tick


class MultiProcessDomainEngine(DomainDriver):
    """Single-writer driver with one spawned Gloo worker per rank.

    Results arrive on one dedicated pipe per rank. A sentinel watcher also
    aborts the ring on a worker death between calls to step(). It never touches
    the scheduler or its page leases.
    """

    def __init__(
        self,
        world_size: int = 4,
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
        peer_transfer: ShmPeerTransfer | None = None,
        prefix_caching: bool = False,
        write_through_l2: bool = False,
        migration_channel: MigrationChannel | str = MigrationChannel.AUTO,
        promote_threshold: int | None = None,
        max_num_seqs: int | None = None,
        also_persist_l2: bool = False,
        promotion_cost: PromotionCostModel | None = None,
        model_ver: str = "tiny",
        length_mode: LengthMode = "HOST_EXACT",
        scheduler_backend: Literal["python", "cpp"] = "python",
        timeout_s: float = 30.0,
        ring_capacity: int = 1 << 20,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout must be positive")
        if ring_capacity < 12:
            raise ValueError("ring capacity must fit the STOP frame")
        pool = LocalShmKVPool() if kv_pool is None else kv_pool
        peer = ShmPeerTransfer() if peer_transfer is None else peer_transfer
        super().__init__(
            world_size,
            spec,
            seed=seed,
            blocks_per_rank=blocks_per_rank,
            max_tokens_per_rank=max_tokens_per_rank,
            long_threshold=long_threshold,
            long_width=long_width,
            pre_w_uv=pre_w_uv,
            zos_enabled=zos_enabled,
            kv_pool=pool,
            peer_transfer=peer,
            prefix_caching=prefix_caching,
            write_through_l2=write_through_l2,
            migration_channel=MigrationChannel(migration_channel),
            promote_threshold=promote_threshold,
            max_num_seqs=max_num_seqs,
            also_persist_l2=also_persist_l2,
            promotion_cost=promotion_cost,
            model_ver=model_ver,
            scheduler_backend=scheduler_backend,
        )
        self._peer = peer
        self.processes: list[BaseProcess] = []
        self._pipes: list[Connection] = []
        self._resources = ExitStack()
        self._timeout_s = timeout_s
        self._stop_lock = Lock()
        self._stopped = self._closed = self.aborted = False
        self._watcher: Thread | None = None
        try:
            layouts = CpuMlaAttentionBackend(spec, pre_w_uv, length_mode).kv_layout(spec)
            arenas = []
            for rank in range(world_size):
                arena = ShmKVArena(rank, layouts, blocks_per_rank)
                self._resources.callback(arena.close)
                arenas.append(arena)
            regions = [r for arena in arenas for r in arena.regions]
            for transport in (pool, peer):
                transport.register(regions)
                self._resources.callback(transport.unregister)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            self.ring = ShmBroadcast.create(world_size, ring_capacity)
            self._resources.callback(self.ring.close)
            cfg = _WorkerConfig(
                self.ring.name,
                port,
                world_size,
                spec,
                seed,
                blocks_per_rank,
                pre_w_uv,
                length_mode,
                zos_enabled,
                timeout_s,
            )
            self._spawn(cfg, arenas)
        except BaseException:
            self._shutdown(failed=True)
            raise

    def _spawn(self, cfg: _WorkerConfig, arenas: list[ShmKVArena]) -> None:
        ctx = mp.get_context("spawn")
        for rank, arena in enumerate(arenas):
            incoming, outgoing = ctx.Pipe(duplex=False)
            self._resources.callback(incoming.close)
            self._pipes.append(incoming)
            with outgoing:
                proc = ctx.Process(
                    target=_worker_main,
                    name=f"nano_dycp-rank-{rank}",
                    args=(rank, cfg, arena, outgoing),
                    daemon=True,
                )
                proc.start()
                self.processes.append(proc)
        watcher = Thread(target=self._supervise, name="nano_dycp-supervisor", daemon=True)
        watcher.start()
        self._watcher = watcher
        if self._receive_all() != [b"ATTACHED"] * cfg.world_size:
            raise RuntimeError("invalid ring attachment response")
        self.ring.unlink_name()
        if self._receive_all() != [b"READY"] * cfg.world_size:
            raise RuntimeError("invalid Gloo startup response")

    def _supervise(self) -> None:
        wait([proc.sentinel for proc in self.processes])
        self._stop_workers(failed=True)

    def _receive_all(self) -> list[bytes]:
        """Read ready pipes in any order, then retire results in rank order."""
        deadline = monotonic() + self._timeout_s
        pending = {pipe: rank for rank, pipe in enumerate(self._pipes)}
        replies = [bytearray() for _ in pending]
        while pending:
            ready = wait(list(pending), timeout=max(0, deadline - monotonic()))
            if not ready:
                raise TimeoutError(f"no response from ranks {list(pending.values())}")
            for pipe in ready:
                assert isinstance(pipe, Connection)
                rank = pending[pipe]
                try:
                    data = pipe.recv_bytes()
                except (EOFError, OSError) as exc:
                    raise RuntimeError(f"Gloo worker {rank} exited unexpectedly") from exc
                replies[rank].extend(data[1:])
                if data[:1] == b"+":
                    continue
                if data[:1] != b".":
                    raise RuntimeError(f"invalid reply from worker {rank}")
                if replies[rank].startswith(b"ERROR"):
                    raise RuntimeError(f"Gloo worker {rank} failed\n{replies[rank][5:].decode()}")
                del pending[pipe]
        return [bytes(reply) for reply in replies]

    def _copy_prompt(self, cmd: PeerCopyCmd) -> TransferReceipt:
        return self._peer.copy_prompt(cmd)

    def _collect(self, plan: StepPlan) -> tuple[Completion, ...]:
        completions: list[Completion] = []
        for rank, data in enumerate(self._receive_all()):
            events = unpack_completions(data, plan.tick, rank)
            expected = tuple(
                q.key
                for q in plan.rank_plans[rank].queries
                if q.placement.home_rank == rank and not q.is_padding
            )
            fence = _ExecutionFence(plan.tick, self.ring.completion(rank))
            if not fence.query() or tuple(c.key for c in events) != expected:
                raise RuntimeError(f"invalid worker {rank} completion for tick {plan.tick}")
            for c in events:
                self.scheduler.record_fence(c.key, fence)
            completions.extend(events)
        return tuple(completions)

    def run_tick(self, plan: StepPlan, *, frame: bytes | None = None) -> EventBatch:
        if plan.world_size != len(self.processes):
            raise ValueError("plan belongs to a different domain")
        receipts: tuple[TransferReceipt, ...] = ()
        try:
            receipts = self._copy_prompt_pages(plan)
            self.ring.send(
                pack_step_plan(plan) if frame is None else frame,
                timeout_ms=int(self._timeout_s * 1000),
            )
            if self.zos_enabled:
                # The previous tick has sampled on every rank. Retire its
                # pinned window on the driver while workers run the next one.
                if receipts:
                    self.scheduler.retire(EventBatch(receipts=receipts))
                if self.prev_step_state is not None:
                    self.scheduler.retire(self.prev_step_state)
                    self.prev_step_state = None
            completions = self._collect(plan)
            if self.zos_enabled and completions:
                self.prev_step_state = EventBatch(completions)
            return EventBatch(completions, receipts)
        except BaseException:
            self._shutdown(failed=True, interrupted=plan, receipts=receipts)
            raise

    def step(self) -> StepPlan:
        if self._closed or self.aborted:
            self._shutdown(failed=True)
            raise RuntimeError("Gloo domain closed or aborted")
        pending_io = self.scheduler.io.pending
        overlap = self.prev_step_state or EventBatch()
        frame = None
        if isinstance(self.scheduler, CppSchedulerCore):
            frame = self.scheduler.advance_bytes(overlap=overlap)
            plan = unpack_step_plan(frame)
        else:
            plan = self.scheduler.advance(overlap=overlap)
        self._check_capacity(plan, pending_io)
        self.last_events = self.run_tick(plan, frame=frame)
        if not self.zos_enabled:
            self.scheduler.retire(self.last_events)
        return plan

    def _join_until(self, deadline: float) -> None:
        for proc in self.processes:
            proc.join(timeout=max(0, deadline - monotonic()))

    def _stop_workers(self, *, failed: bool) -> None:
        with self._stop_lock:
            if self._stopped:
                return
            self._stopped = True
            if not hasattr(self, "ring"):
                return
            if not failed:
                try:
                    self.ring.send(b"STOP", timeout_ms=500)
                    self._join_until(monotonic() + min(self._timeout_s, 5.0))
                    if all(proc.exitcode == 0 for proc in self.processes):
                        return
                except (RuntimeError, TimeoutError):
                    pass
            # Never ask a broken collective group to rendezvous in a barrier.
            self.ring.abort()
            self.aborted = self.ring.aborted
            for proc in self.processes:
                if proc.is_alive():
                    proc.terminate()
            self._join_until(monotonic() + 0.5)
            for proc in self.processes:
                if proc.is_alive():
                    proc.kill()
            self._join_until(monotonic() + 1.0)

    def _cancel_interrupted(self, plan: StepPlan, receipts: tuple[TransferReceipt, ...]) -> None:
        # Only process exit proves that the interrupted windows have stopped
        # writing. Retire their leases without publishing tokens or fences.
        if any(p.exitcode is None for p in self.processes):
            return
        cancelled = []
        for local in plan.rank_plans:
            for q in local.queries:
                if local.rank == q.placement.home_rank and not q.is_padding:
                    self.scheduler.abort(q.key.handle)
                    cancelled.append(Completion(q.key, local.rank, 0, status="cancelled"))
        self.scheduler.retire(EventBatch(tuple(cancelled), receipts))

    def _shutdown(
        self,
        *,
        failed: bool,
        interrupted: StepPlan | None = None,
        receipts: tuple[TransferReceipt, ...] = (),
    ) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_workers(failed=failed)
        if self._watcher is not None:
            self._watcher.join(timeout=1)
        with self._resources:
            self._resources.callback(self.scheduler.close)
            if self.prev_step_state is not None:
                self.scheduler.retire(self.prev_step_state)
                self.prev_step_state = None
            if interrupted is not None:
                self._cancel_interrupted(interrupted, receipts)

    def close(self) -> None:
        """Drain the final sampled window and release every registered mapping."""
        self._shutdown(failed=False)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, typ: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()
