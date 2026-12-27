"""Regressions for the overlap between device feedback and host retirement."""

from dataclasses import replace

import pytest
import torch
from torch import Tensor

from nano_dycp.backends.cpu.attention import CpuMlaAttentionBackend, LengthMode
from nano_dycp.backends.cpu.peer_transfer import InProcessPeerTransfer
from nano_dycp.backends.cpu.stream_event import CpuStreamEventBackend
from nano_dycp.core.types import (
    DeviceFeedback,
    LogicalQueryPlan,
    ModelSpec,
    Placement,
    RankPlan,
    RequestHandle,
    RequestKey,
)
from nano_dycp.engine.engine import DomainEngine
from nano_dycp.model.dense_oracle import DenseOracle, _rms, _rotate
from nano_dycp.scheduler.interface import EventBatch, RequestSpec

MODES: tuple[LengthMode, ...] = ("HOST_EXACT", "HOST_UPPER_BOUND_WITH_DEVICE_MASK")


def _decode(engine: DomainEngine, rank: int, epoch: int = 0) -> LogicalQueryPlan:
    """Skip prefill chunks, transfer-only ticks and epoch barriers."""
    for _ in range(20):
        plan = engine.step()
        for query in plan.rank_plans[rank].queries:
            if not query.is_prefill and query.placement.epoch >= epoch:
                return query
    pytest.fail("decode stalled")


@pytest.mark.parametrize("k", range(4))
def test_mixed_buddy_teams_and_every_rejection(k: int) -> None:
    # Under this checkpoint, the first decode accepts 0, 1, 2 and 3 drafts.
    specs = (
        RequestSpec(0, (1, 2, 0), 8, 2, (2,), "replicated", k),
        RequestSpec(1, (1, 2, 1), 8, 3, (2, 3), "home_only", k),
        RequestSpec(2, (1, 5, 97), 8, 0, (0, 1), "replicated", k),
        RequestSpec(3, (1, 2, 92), 8, 3, (0, 1, 2, 3), "home_only", k),
        RequestSpec(4, (4, 3, 2), 6, 2, (2, 3), "replicated", 3 - k),
    )
    oracle = DenseOracle(seed=3)
    expected = [oracle.generate(r.prompt_token_ids, r.max_new_tokens) for r in specs]
    for zos, mode in ((False, MODES[0]), (True, MODES[0]), (True, MODES[1])):
        engine = DomainEngine(4, seed=3, zos_enabled=zos, length_mode=mode)
        handles = [engine.submit(spec) for spec in specs]
        first: dict[RequestHandle, int] = {}
        overlapping = set()
        while engine.scheduler.has_pending:
            plan = engine.step()
            events = {c.key: c for c in engine.last_events.completions}
            for local in plan.rank_plans:
                for q in local.queries:
                    if not q.is_prefill:
                        first.setdefault(q.key.handle, events[q.key].accepted_count)
                    if q.remap_key is not None:
                        overlapping.add(q.placement.target_team)
        assert [first[h] for h in handles[:4]] == [min(i, k) for i in range(4)]
        assert [engine.scheduler.outputs[h] for h in handles] == expected
        if zos:
            assert overlapping == {s.target_team for s in specs}
        assert engine.prev_step_state is None
        assert all(p.recyclable for pool in engine.scheduler.pages.pools for p in pool.blocks)


def _window_kv(engine: DomainEngine) -> dict[tuple[int, str], Tensor]:
    """Read the four just-written rows in logical order through both rank tables."""
    values = {}
    for key in engine.workers[0].regions:
        rows = []
        for worker in engine.workers:
            prepared = worker.last_prepared
            assert prepared is not None
            slots = prepared.write_slots
            rows.append(worker.regions[key].flatten(0, 1)[slots[slots >= 0]])
        values[key] = torch.cat(rows)
    return values


def test_rejection_moves_next_write_back_across_block_boundary() -> None:
    # Prompt ends at F=2. An optimistic K=3 advance would start at position
    # 6 (rank 1). Rejection at proposal 0 moves it back to 3 (rank 0).
    spec = RequestSpec(9, (1, 2), 10, 1, (0, 1), "home_only", 3)
    oracle = DenseOracle(seed=3)
    expected = oracle.generate(spec.prompt_token_ids, spec.max_new_tokens)
    reference = {}
    for zos, mode in ((False, MODES[0]), (True, MODES[0]), (True, MODES[1])):
        engine = DomainEngine(2, seed=3, zos_enabled=zos, length_mode=mode)
        handle = engine.submit(spec)
        first = _decode(engine, 1)
        assert first.q_len == 4
        assert engine.last_events.completions[0].accepted_count == 0
        second = _decode(engine, 1)
        if zos:
            assert second.remap_key == first.key
            assert second.committed_kv_frontier == 2
            assert second.reserved_kv_frontier == 2 + 2 * (3 + 1)
        assert second.token_ids[0] == expected[1]
        a, b = (worker.last_prepared for worker in engine.workers)
        assert a is not None and b is not None
        assert a.positions.tolist() == b.positions.tolist() == [3, 4, 5, 6]
        assert a.local_kv_lens.tolist() == [4, 4, 4, 4]
        assert b.local_kv_lens.tolist() == [0, 1, 2, 3]
        assert a.write_slots.tolist() == [int(a.block_tables[0, 0]) * 4 + 3, -1, -1, -1]
        start = int(b.block_tables[0, 0]) * 4
        assert b.write_slots.tolist() == [-1, start, start + 1, start + 2]
        if mode == "HOST_UPPER_BOUND_WITH_DEVICE_MASK":
            assert b.actual_seq_lengths_kv == [3, 4, 4, 4]
            assert b.device_mask is not None
            assert torch.equal(b.device_mask.sum(1), b.local_kv_lens)
        else:
            assert b.actual_seq_lengths_kv == [0, 1, 2, 3]
        kv = _window_kv(engine)
        if not zos:
            reference = kv
        for key, rows in kv.items():
            assert torch.equal(rows, reference[key])
        # Check byte equality independently against the FP32 dense first-layer
        # projection, before CP summation can introduce round-off differences.
        dense = DenseOracle(seed=3, dtype=torch.float32)
        inputs = dense.embed(torch.tensor(second.token_ids))
        projected = _rms(inputs) @ dense.weights.layers[0].kv
        assert torch.equal(kv[0, "k_nope"], _rms(projected[:, :32]))
        rope = _rotate(projected[:, None, 32:], torch.arange(3, 7))
        assert torch.equal(kv[0, "k_pe"], rope[:, 0])
        _, logits = oracle.forward((*spec.prompt_token_ids, expected[0], *second.token_ids))
        torch.testing.assert_close(
            engine.workers[1].logits.double(), logits[-4:], atol=1e-4, rtol=1e-4
        )
        assert engine.run()[handle] == expected


def test_device_mask_skips_poison_and_host_exact_requires_completed_d2h() -> None:
    spec = ModelSpec()
    key = RequestKey(4, 7, 1, 9)
    query = LogicalQueryPlan(
        key._replace(prev_tick=10), Placement(1, 0, (0,)), (42,), 2, 7, remap_key=key
    )
    plan = RankPlan(0, 1, (query,), ((0, 1),))
    streams = CpuStreamEventBackend(delay=3)
    counts = torch.tensor([0])
    host = torch.tensor([3])
    event = streams.copy_(host, counts, streams.stream("copy"))
    feedback = DeviceFeedback((key,), (3,), counts, event)
    exact = CpuMlaAttentionBackend(spec)
    with pytest.raises(RuntimeError, match="D2H"):
        exact.prepare(plan, feedback, 0)
    masked = CpuMlaAttentionBackend(spec, length_mode=MODES[1])
    upper = masked.prepare(plan, feedback, 0)
    assert upper.actual_seq_lengths_kv == [7]
    assert upper.positions.tolist() == [3]
    assert upper.device_mask is not None
    assert upper.device_mask.tolist() == [[True] * 4 + [False] * 3]
    streams.synchronize(event)
    step = exact.prepare(plan, replace(feedback, accepted_counts_host=tuple(host.tolist())), 0)
    assert step.actual_seq_lengths_kv == [4]
    kv = {}
    for name, width in (("k_nope", 32), ("k_pe", 4)):
        kv[0, name] = torch.ones(2, 4, width)
        kv[0, name][1].fill_(torch.nan)
    q, pe = torch.ones(1, 4, 32), torch.ones(1, 4, 4)
    a = exact.local_attention(step, kv, q, pe, 0)
    b = masked.local_attention(upper, kv, q, pe, 0)
    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize("mode", MODES)
def test_abort_reentry_and_epoch_bump_ignore_stale_feedback(mode: LengthMode) -> None:
    engine = DomainEngine(
        2, seed=3, zos_enabled=True, length_mode=mode, peer_transfer=InProcessPeerTransfer()
    )
    spec = RequestSpec(51, (1, 2, 92), 12, 1, (1,), draft_tokens=3)
    old = engine.submit(spec)
    _decode(engine, 1)
    assert engine.prev_step_state is not None
    stale = engine.last_events.completions[0]
    old_pages = engine.scheduler.pages.block_table(old, 1)
    engine.abort(old)
    new = engine.submit(spec)
    assert new.incarnation == old.incarnation + 1
    _decode(engine, 1)
    pools = engine.scheduler.pages.pools
    assert old not in {lease.handle for lease in engine.scheduler.snapshot().pages.leases}
    assert all(
        pools[1].blocks[i].recyclable or pools[1].blocks[i].generation > 1 for i in old_pages
    )
    before = engine.scheduler.snapshot()
    engine.scheduler.retire(EventBatch((stale, stale)))
    assert engine.scheduler.snapshot() == before

    # Drain this request with outstanding drafts, then replay its delayed
    # completion after the placement transaction has committed a new epoch.
    pending = engine.last_events.completions[0]
    assert pending.key.handle == new
    engine.promote(new, (0, 1))
    promoted = _decode(engine, 1, epoch=1)
    assert promoted.key.placement_epoch == pending.key.placement_epoch + 1
    assert promoted.remap_key is None and promoted.q_len == 1
    before = engine.scheduler.snapshot()
    engine.scheduler.retire(
        EventBatch((pending, replace(pending, key=promoted.key._replace(placement_epoch=0))))
    )
    assert engine.scheduler.snapshot() == before
    assert engine.run() == {new: DenseOracle(seed=3).generate(spec.prompt_token_ids, 12)}
    assert all(p.recyclable for pool in pools for p in pool.blocks)


@pytest.mark.parametrize("mode", MODES)
def test_remap_requires_matching_incarnation_epoch_role_and_tick(mode: LengthMode) -> None:
    key = RequestKey(4, 7, 1, 9)
    q = LogicalQueryPlan(
        key._replace(prev_tick=10), Placement(1, 0, (0,)), (42,), 2, 7, remap_key=key
    )
    backend = CpuMlaAttentionBackend(ModelSpec(), length_mode=mode)
    feedback = DeviceFeedback((key,), (2,), torch.tensor([2]))
    for stale in (
        key._replace(request_id=3),
        key._replace(incarnation=1),
        key._replace(placement_epoch=0),
        key._replace(prev_tick=8),
        key._replace(model_role="draft"),
    ):
        # Even if feedback exists for an old query, a forged remap cannot
        # carry that feedback across the new logical key's lifetime.
        plan = RankPlan(0, 1, (replace(q, remap_key=stale),), ((0, 1),))
        step = backend.prepare(plan, replace(feedback, keys=(stale,)), 0)
        assert step.positions.tolist() == [2]


@pytest.mark.parametrize("mode", MODES)
def test_flush_retires_mid_window_eos(mode: LengthMode) -> None:
    engine = DomainEngine(4, seed=3, zos_enabled=True, length_mode=mode)
    request = RequestSpec(7, (1, 5, 97), 10, 3, (2, 3), "home_only", 3, 95)
    handle = engine.submit(request)
    _decode(engine, 3)
    (event,) = engine.last_events.completions
    assert event.token_ids == (123, 95) and event.draft_tokens == ()
    assert engine.prev_step_state is not None and handle not in engine.scheduler.outputs
    assert engine.step().empty
    assert engine.prev_step_state is None and not engine.scheduler.has_pending
    assert engine.scheduler.outputs == {handle: (63, 123, 95)}
    assert not engine.scheduler.snapshot().pages.leases


def test_seeded_sampling_uses_remapped_logical_position() -> None:
    spec = RequestSpec(17, tuple(range(9)), 10, 1, (0, 1), "home_only", 3, rng_seed=123)
    sync = DomainEngine(1, seed=9)
    key = sync.submit(replace(spec, home_rank=0, target_team=(0,), draft_tokens=0))
    expected = sync.run()[key]
    for mode in MODES:
        zos = DomainEngine(2, seed=9, max_tokens_per_rank=4, zos_enabled=True, length_mode=mode)
        handle = zos.submit(spec)
        assert zos.run()[handle] == expected


@pytest.mark.parametrize("mode", MODES)
def test_feedback_remaps_reordered_rows_after_a_departure(mode: LengthMode) -> None:
    keys = tuple(RequestKey(i, 1, 0, 12) for i in range(3))
    # Request 1 is gone, 2 moves from last to first, and its new window
    # crosses the block boundary a second time.
    queries = tuple(
        LogicalQueryPlan(
            key._replace(prev_tick=13),
            Placement(0, 0, (0, 1)),
            (2, 3),
            3,
            9,
            remap_key=key,
        )
        for key in (keys[2], keys[0])
    )
    plan = RankPlan(0, 2, queries, ((7, 6), (2, 9)))
    feedback = DeviceFeedback(keys, (0, 1, 3), torch.tensor([0, 1, 3]))
    step = CpuMlaAttentionBackend(ModelSpec(), length_mode=mode).prepare(plan, feedback, 0)
    assert step.positions.tolist() == [7, 8, 4, 5]
    assert step.write_slots.tolist() == [-1, 24, -1, -1]
    assert step.local_kv_lens.tolist() == [4, 5, 4, 4]


@pytest.mark.parametrize("mode", MODES)
def test_full_hit_reads_last_token_without_rewriting_shared_block(mode: LengthMode) -> None:
    backend = CpuMlaAttentionBackend(ModelSpec(), length_mode=mode)
    replay = LogicalQueryPlan(
        RequestKey(1, 1, 0, 1),
        Placement(0, 0, (0,)),
        (5,),
        3,
        4,
        is_prefill=True,
        read_only_kv=True,
    )
    fresh = replace(replay, key=RequestKey(2, 1, 0, 1), read_only_kv=False)
    plan = RankPlan(0, 1, (replay, fresh), ((1,), (0,)))
    step = backend.prepare(plan, None, 0)
    assert step.write_slots.tolist() == [-1, 3]
    assert step.local_kv_lens.tolist() == [4, 4]
    regions = {(0, "k_nope"): torch.ones(2, 4, 32), (0, "k_pe"): torch.ones(2, 4, 4)}
    backend.write_kv(step, regions, torch.zeros(2, 32), torch.zeros(2, 4), 0)
    for tensor in regions.values():
        assert (tensor[0, 3] == 0).all() and (tensor[1] == 1).all()
