"""Run the same immutable events through independent schedulers and transports."""

from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from queue import Queue
from typing import Any

import pytest
import torch

from nano_dycp import DomainEngine, MigrationChannel, RequestHandle, RequestSpec
from nano_dycp.backends.cpu.kv_pool_shm import LocalShmKVPool
from nano_dycp.backends.cpu.peer_transfer import InProcessPeerTransfer
from nano_dycp.backends.cpu.stream_event import CpuStreamEventBackend
from nano_dycp.core.abi import committed_prefix_keys, pack_step_plan, serialize_snapshot
from nano_dycp.core.types import (
    Completion,
    KVRegion,
    PeerCopyCmd,
    RequestKey,
    StepPlan,
    TransferGetCmd,
    TransferReceipt,
)
from nano_dycp.memory.migration import MigrationState
from nano_dycp.model.dense_oracle import DenseOracle
from nano_dycp.scheduler.cpp_scheduler import CppSchedulerCore
from nano_dycp.scheduler.interface import CanonicalState, EventBatch, PrefixLookup
from nano_dycp.scheduler.py_scheduler import PythonSchedulerCore

WORLD = (0, 1, 2, 3)
PROMPT = tuple(range(16))


class _Pool(LocalShmKVPool):
    """Expose each lookup result so both traces can consume it on the same tick."""

    def __init__(self) -> None:
        super().__init__(capacity_blocks=4, delay_ticks=3)
        self.results: Queue[tuple[tuple[str, ...], tuple[bool, ...]]] = Queue()

    def lookup(self, keys: list[str]) -> list[bool]:
        hits = super().lookup(keys)
        self.results.put((tuple(keys), tuple(hits)))
        return hits


def _feedback(plan: StepPlan) -> EventBatch:
    """Request i accepts i drafts up to its width and remaining token budget."""
    completions = []
    receipts = []
    for local in plan.rank_plans:
        for cmd in local.transfer_cmds:
            assert isinstance(cmd, PeerCopyCmd)
            receipts.append(
                TransferReceipt(
                    cmd.key,
                    cmd.src_block,
                    cmd.expected_bytes,
                    cmd.expected_bytes,
                    "ok",
                    cmd.dst_generation,
                )
            )
        for q in local.queries:
            if q.placement.home_rank != local.rank:
                continue
            accepted = min(q.key.request_id, len(q.spec_tokens))
            emitted = q.spec_tokens[:accepted] + (40 + plan.tick,) if q.sample else ()
            drafts = tuple(range(70, 70 + q.draft_width)) if q.sample else ()
            if q.eos_token_id is not None and q.eos_token_id in emitted:
                emitted = emitted[: emitted.index(q.eos_token_id) + 1]
                accepted = min(accepted, len(emitted))
                drafts = ()
            completions.append(Completion(q.key, local.rank, accepted, emitted, drafts))
    return EventBatch(tuple(completions), tuple(receipts))


@dataclass
class _Trace:
    py: PythonSchedulerCore
    cpp: CppSchedulerCore
    pools: tuple[_Pool, _Pool]
    peers: tuple[InProcessPeerTransfer, InProcessPeerTransfer]
    first_frame: tuple[bytes, bytes] | None = None

    def check(self) -> CanonicalState:
        expected = self.py.snapshot()
        actual = self.cpp.snapshot()
        assert serialize_snapshot(actual) == serialize_snapshot(expected), expected.tick
        assert actual == expected
        assert self.cpp.has_pending == self.py.has_pending
        assert self.cpp.waiting == self.py.waiting
        assert self.cpp.outputs == self.py.outputs
        return expected

    def submit(self, request: RequestSpec) -> RequestHandle:
        handle = self.py.submit(request)
        assert self.cpp.submit(request) == handle
        state = self.check()
        if (
            self.py.prefix_caching
            and len(request.prompt_token_ids) >= state.pages.block_size
        ):
            # No wall-clock races between the independent admission threads.
            left, right = (pool.results.get(timeout=5) for pool in self.pools)
            assert left == right
            key = RequestKey(*handle, 0, state.tick)
            self.retire(EventBatch(lookups=(PrefixLookup(key, *left),)))
        return handle

    def abort(self, handle: RequestHandle) -> None:
        self.py.abort(handle)
        self.cpp.abort(handle)
        self.check()

    def retire(self, events: EventBatch) -> None:
        self.py.retire(events)
        self.cpp.retire(events)
        self.check()

    def tick(
        self, events: EventBatch = EventBatch(), *, overlap: EventBatch = EventBatch()
    ) -> StepPlan:
        plan = self.py.advance(events, overlap=overlap)
        expected = pack_step_plan(plan)
        frame = self.cpp.advance_bytes(events, overlap=overlap)
        assert type(frame) is bytes and frame == expected, plan.tick
        if self.first_frame is None:
            self.first_frame = frame, expected
        self.check()
        return plan

    def finish(self, plan: StepPlan | None = None) -> None:
        for _ in range(50):
            if not self.py.has_pending:
                break
            plan = self.tick(_feedback(plan) if plan is not None else EventBatch())
        assert not self.py.has_pending
        for core in (self.py, self.cpp):
            core.drain_io()
        self.check()
        empty = self.py.drain()
        assert empty.empty and pack_step_plan(self.cpp.drain()) == pack_step_plan(empty)
        state = self.check()
        assert not state.pages.leases
        assert all(not any(b[1:]) for rank in state.pages.pools for b in rank)
        # A caller may retain a plan while a later window is being scheduled.
        assert (
            self.first_frame is not None and self.first_frame[0] == self.first_frame[1]
        )


@contextmanager
def _trace(*, blocks_per_rank: int = 8, **options: Any) -> Iterator[_Trace]:
    pools = _Pool(), _Pool()
    peers = InProcessPeerTransfer(delay_ticks=1), InProcessPeerTransfer(delay_ticks=1)
    with (
        closing(
            PythonSchedulerCore(
                4,
                blocks_per_rank=blocks_per_rank,
                kv_pool=pools[0],
                peer_transfer=peers[0],
                **options,
            )
        ) as py,
        closing(
            CppSchedulerCore(
                4,
                blocks_per_rank=blocks_per_rank,
                kv_pool=pools[1],
                peer_transfer=peers[1],
                **options,
            )
        ) as cpp,
    ):
        # The scheduler only needs a registered byte span of the correct size per page.
        size = py.io.block_bytes
        for pool, peer in zip(pools, peers, strict=True):
            regions = [
                KVRegion(
                    rank,
                    1,
                    "target",
                    0,
                    "kv",
                    "uint8",
                    blocks_per_rank,
                    size,
                    1,
                    torch.full((blocks_per_rank, size), rank, dtype=torch.uint8),
                    rank,
                )
                for rank in WORLD
            ]
            pool.register(regions)
            peer.register(regions)
        yield _Trace(py, cpp, pools, peers)


@pytest.mark.parametrize("k", range(4))
@pytest.mark.parametrize("zos", [False, True])
def test_mixed_buddy_teams_every_rejection_and_zos(k: int, zos: bool) -> None:
    with _trace(zos_enabled=zos, pre_w_uv=not zos) as t:
        for request in (
            RequestSpec(0, (2, 3), 11, 2, (2,), draft_tokens=k),
            RequestSpec(1, (7, 8, 9), 11, 3, (2, 3), "home_only", k),
            RequestSpec(2, (4, 5, 6), 11, 1, (0, 1), "replicated", k),
            RequestSpec(3, (1, 2, 3), 11, 3, WORLD, "home_only", k, rng_seed=1 << 40),
            RequestSpec(4, (8, 9), 8, 2, (2, 3), "home_only", 3, 71),
        ):
            t.submit(request)
        previous = EventBatch()
        accepted = set()
        overlap_teams = set()
        for _ in range(30):
            if zos:
                plan = t.tick(overlap=previous)
                t.retire(previous)
            else:
                plan = t.tick(previous)
            if not t.py.has_pending:
                assert plan.empty
                break
            current = _feedback(plan)
            counts = {c.key: c.accepted_count for c in current.completions}
            for local in plan.rank_plans:
                for q in local.queries:
                    if q.remap_key is not None:
                        assert q.remap_key == q.key._replace(prev_tick=plan.tick - 1)
                        assert q.remap_key in {c.key for c in previous.completions}
                        overlap_teams.add(q.placement.target_team)
                    if q.key.request_id < 4 and not q.is_prefill and q.q_len == k + 1:
                        accepted.add(counts[q.key])
            previous = current
        else:
            pytest.fail("mixed trace did not flush")
        assert accepted == set(range(k + 1))
        assert overlap_teams == ({(2,), (0, 1), (2, 3), WORLD} if zos else set())
        assert t.py.outputs[RequestHandle(4, 1)][1:] == (70, 71)
        t.finish()


@pytest.mark.parametrize("budget,blocks", [(5, 8), (16, 2)])
def test_short_bypass_and_first_fit_reuse(budget: int, blocks: int) -> None:
    with _trace(blocks_per_rank=blocks, max_tokens_per_rank=budget) as t:
        for request, n in ((8, 4), (5, 5), (3, 1)):
            t.submit(RequestSpec(request, (1,) * n, 1, 0))
        first = t.tick()
        assert [q.key.request_id for q in first.rank_plans[0].queries] == [8, 3]
        second = t.tick(_feedback(first))
        assert second.rank_plans[0].block_tables == ((0, 1),)
        t.finish(second)


def test_chunked_prefill_and_full_cp_budget_on_each_rank() -> None:
    with _trace(max_tokens_per_rank=4) as t:
        t.submit(RequestSpec(0, PROMPT[:10], 7, 3, (2, 3), "home_only", 3))
        events = EventBatch()
        for start in (0, 4, 8):
            plan = t.tick(events)
            (q,) = plan.rank_plans[3].queries
            assert q.token_ids == PROMPT[start : min(10, start + 4)]
            assert q.is_prefill and q.sample == (start == 8)
            events = _feedback(plan)
        for rank in WORLD:
            t.submit(RequestSpec(rank + 1, (1,), 2, rank))
        decode = t.tick(events)
        assert [r.num_tokens for r in decode.rank_plans] == [1, 1, 4, 4]
        assert decode.rank_plans[2].queries == decode.rank_plans[3].queries
        t.finish(decode)


def test_copy_only_handoff_and_optimistic_abort_reentry() -> None:
    with _trace(blocks_per_rank=2, zos_enabled=True) as t:
        # Rank 0 must release the second DP source before it can extend CP.
        t.submit(RequestSpec(5, PROMPT[:8], 2, 0, (0, 1)))
        copy = t.tick(_feedback(t.tick()))
        assert not any(rank.queries for rank in copy.rank_plans)
        assert copy.rank_plans[1].transfer_cmds
        t.finish(copy)

        request = RequestSpec(0, (1, 2), 9, 3, (2, 3), "home_only", 3)
        old = t.submit(request)
        first = t.tick(_feedback(t.tick()))
        events = _feedback(first)
        following = t.tick(overlap=events)
        (q,) = following.rank_plans[3].queries
        assert q.reserved_kv_frontier == q.committed_kv_frontier + 8
        t.abort(old)
        new = t.submit(replace(request, max_new_tokens=1))
        assert new.incarnation == old.incarnation + 1
        t.retire(events)
        replacement = t.tick()
        assert [lease.handle for lease in t.check().pages.leases] == [old, new]
        t.retire(_feedback(following))
        (active,) = _feedback(replacement).completions
        key = active.key
        before = t.check()
        stale = tuple(
            replace(active, key=k)
            for k in (
                key._replace(request_id=99),
                key._replace(incarnation=old.incarnation),
                key._replace(placement_epoch=key.placement_epoch + 1),
                key._replace(prev_tick=key.prev_tick - 1),
                key._replace(model_role="draft"),
            )
        )
        t.retire(EventBatch((*stale, replace(active, rank=2))))
        assert t.check() == before
        t.finish(replacement)
        assert new in t.py.outputs and old not in t.py.outputs


def test_l1_buddy_scoring_and_l2_lease_reuse_at_admission_limit() -> None:
    with _trace(
        prefix_caching=True,
        write_through_l2=True,
        max_num_seqs=1,
        long_threshold=8,
        long_width=2,
    ) as t:
        t.submit(RequestSpec(1, PROMPT, 1, 2, (2,)))
        t.finish()
        auto = t.submit(RequestSpec(2, PROMPT, 2))
        assert t.check().requests[0].decode_team == (2, 3)
        t.abort(auto)
        t.submit(RequestSpec(2, PROMPT, 3, 3, WORLD))
        assert t.tick().empty
        waiting = t.check()
        assert waiting.requests[0].status == "LOADING_KV"
        t.submit(RequestSpec(3, (99,), 1, 1))
        for _ in range(3):
            assert t.tick().empty
        replay = t.tick()
        (query,) = replay.rank_plans[3].queries
        assert query.read_only_kv and query.token_ids == PROMPT[-1:]
        assert t.check().pages.leases == waiting.pages.leases
        assert all(pool.get_blocks == 3 for pool in t.pools)
        t.finish(replay)


def test_rejected_get_submission_falls_back_in_same_tick(monkeypatch: pytest.MonkeyPatch) -> None:
    def reject(pool: _Pool, cmd: TransferGetCmd) -> int:
        raise OSError("GET queue full")

    with _trace(prefix_caching=True, write_through_l2=True) as t:
        t.submit(RequestSpec(1, PROMPT, 1, 2))
        t.finish()
        monkeypatch.setattr(_Pool, "submit_get", reject)
        t.submit(RequestSpec(2, PROMPT, 1, 3, WORLD))
        plan = t.tick()
        (query,) = plan.rank_plans[3].queries
        assert query.is_prefill and query.token_ids == PROMPT
        assert not t.cpp.io.pending
        t.finish(plan)


def test_striped_miss_cannot_block_unrelated_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    # A stale positive lookup lets the striped request fit at admission.
    # Once GETs miss, its DP prompt exceeds the home rank's capacity.
    def stale(pool: LocalShmKVPool, keys: list[str]) -> list[bool]:
        return [True] * len(keys)

    monkeypatch.setattr(LocalShmKVPool, "lookup", stale)
    with _trace(blocks_per_rank=2, prefix_caching=True) as t:
        long = t.submit(RequestSpec(1, PROMPT, 1, 3, WORLD))
        assert t.tick().empty
        assert t.check().requests[0].status == "LOADING_KV"
        for _ in range(4):
            assert t.tick().empty
        assert t.check().requests[0].status == "RUNNING"
        short = t.submit(RequestSpec(2, (1,), 1, 1))
        plan = t.tick()
        (query,) = plan.rank_plans[1].queries
        assert query.key.handle == short
        t.abort(long)
        t.finish(plan)


@pytest.mark.parametrize("fault", ["lru", "timeout", "short"])
def test_contiguous_prefix_recovery_after_inflight_get_miss(fault: str) -> None:
    with _trace(prefix_caching=True, write_through_l2=True) as t:
        t.submit(RequestSpec(1, PROMPT, 1, 2))
        t.finish()
        keys = committed_prefix_keys("tiny", 4, "float32", PROMPT, len(PROMPT))
        if fault != "lru":
            for pool in t.pools:
                pool.inject_fault(fault, op="get", prefix_key=keys[1])
        t.submit(RequestSpec(2, PROMPT, 5, 3, WORLD, draft_tokens=3))
        assert t.tick().empty
        loading = t.check()
        assert loading.requests[0].status == "LOADING_KV"
        rank, block = loading.pages.leases[0].pages[1]
        if fault == "lru":
            t.submit(RequestSpec(3, (42, 43, 44, 45), 1, 2))
            for pool in t.pools:
                # Touch the other entries, then let a competing PUT evict block 1.
                assert pool.lookup([keys[0], keys[2], keys[3]]) == [True] * 3
                pool.delay_ticks = 0
            competing = t.tick()
            assert competing.rank_plans[2].queries
            assert t.tick(_feedback(competing)).empty
            for pool in t.pools:
                assert pool.lookup(list(keys)) == [True, False, True, True]
        for _ in range(5):
            recovered = t.tick()
            if not recovered.empty:
                break
        (query,) = recovered.rank_plans[3].queries
        assert query.is_prefill and query.token_ids == PROMPT[4:]
        if fault == "timeout":
            assert t.check().pages.pools[rank][block][-1]
            for pool in t.pools:
                pool.quiesce()
        t.finish(recovered)


@pytest.mark.parametrize(
    "channel,fault",
    [
        (MigrationChannel.KV_POOL_RELAY, None),
        (MigrationChannel.P2P_DIRECT, None),
        (MigrationChannel.AUTO, None),
        (MigrationChannel.KV_POOL_RELAY, "short"),
        (MigrationChannel.P2P_DIRECT, "timeout"),
    ],
)
def test_promotion_fence_mixed_channels_and_rollback(
    channel: MigrationChannel, fault: str | None
) -> None:
    with _trace(
        migration_channel=channel, write_through_l2=channel == MigrationChannel.AUTO
    ) as t:
        handle = t.submit(RequestSpec(0, PROMPT + (16,), 8, 3, (3,), "home_only", 3))
        initial = _feedback(t.tick())
        streams = CpuStreamEventBackend(delay=2)
        fence = streams.record(streams.stream("compute"))
        for core in (t.py, t.cpp):
            core.record_fence(initial.completions[0].key, fence)
            core.promote(handle, WORLD)
        t.check()
        for pool in t.pools:
            pool.delay_ticks = 1
        if fault == "short":
            for pool in t.pools:
                pool.inject_fault("short", op="get")
        elif fault == "timeout":
            for peer in t.peers:
                peer.inject_fault("timeout", op="peer_copy")
        t.submit(RequestSpec(1, (9,), 2, 1))
        plan = t.tick(initial)
        assert plan.rank_plans[1].queries and not plan.rank_plans[3].queries
        assert t.check().requests[0].status == "DRAINING"
        streams.advance(2)
        for _ in range(20):
            plan = t.tick(_feedback(plan))
            txn = t.py.migrations[handle]
            native = t.cpp.migrations[handle]
            assert (native.state, native.history, native.failed) == (
                txn.state,
                txn.history,
                txn.failed,
            )
            if plan.rank_plans[3].queries:
                break
        (resumed,) = plan.rank_plans[3].queries
        assert resumed.q_len == 1 and resumed.remap_key is None
        assert resumed.placement.epoch == int(fault is None)
        assert txn.failed == (fault is not None)
        assert txn.kept == native.kept == (3,)
        if fault is None:
            assert txn.history == list(MigrationState)
            # AUTO serves the three warm full blocks from L2 and the partial tail via P2P.
            expected = {
                MigrationChannel.KV_POOL_RELAY: (4, 0),
                MigrationChannel.P2P_DIRECT: (0, 4),
                MigrationChannel.AUTO: (3, 1),
            }
            for pool, peer in zip(t.pools, t.peers, strict=True):
                assert (pool.get_blocks, peer.peer_copy_blocks) == expected[channel]
        else:
            assert MigrationState.EPOCH_COMMIT not in txn.history
            if fault == "timeout":
                assert any(b[-1] for rank in t.check().pages.pools for b in rank)
                for peer in t.peers:
                    peer.quiesce()
        t.finish(plan)


@pytest.mark.parametrize("zos", [False, True])
@pytest.mark.parametrize("channel", list(MigrationChannel))
def test_cpp_engine_mtp_cache_and_online_promotion_vs_dense(
    channel: MigrationChannel, zos: bool
) -> None:
    pool, peer = LocalShmKVPool(delay_ticks=1), InProcessPeerTransfer(delay_ticks=1)
    with closing(
        DomainEngine(
            4,
            scheduler_backend="cpp",
            zos_enabled=zos,
            kv_pool=pool,
            peer_transfer=peer,
            migration_channel=channel,
            prefix_caching=True,
            write_through_l2=True,
        )
    ) as engine:
        assert isinstance(engine.scheduler, CppSchedulerCore)
        oracle = DenseOracle()
        seed = engine.submit(RequestSpec(1, PROMPT, 1, 2))
        assert engine.run()[seed] == oracle.generate(PROMPT, 1)
        cached = engine.submit(RequestSpec(2, PROMPT, 6, 3, WORLD, "home_only", 3))
        assert engine.run()[cached] == oracle.generate(PROMPT, 6)
        assert pool.get_blocks == 3

        prompt = tuple(range(40, 57))
        handle = engine.submit(RequestSpec(3, prompt, 10, 3, (3,), "home_only", 3))
        for _ in range(50):
            if any(not q.is_prefill for q in engine.step().rank_plans[3].queries):
                break
        else:
            pytest.fail("no DP verification")
        engine.promote(handle, WORLD)
        assert engine.run()[handle] == oracle.generate(prompt, 10)
        assert engine.scheduler.migrations[handle].history == list(MigrationState)
        assert engine.prev_step_state is None
        assert not engine.scheduler.snapshot().pages.leases
