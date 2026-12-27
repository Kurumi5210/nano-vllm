"""Causality, recurrent drafting, authoritative sampling and page lifetimes."""

from dataclasses import replace

import pytest
import torch

from nano_dycp.core.types import RequestHandle, local_visible_kv_len
from nano_dycp.engine.engine import DomainEngine
from nano_dycp.engine.speculative import clip_verified, verify
from nano_dycp.memory.page_manager import DomainPageManager, Pin
from nano_dycp.model.dense_oracle import DenseOracle
from nano_dycp.scheduler.interface import EventBatch, RequestSpec
from test_oracle_mla import run_boundary_window


def test_future_kv_cannot_leak_across_block_boundary() -> None:
    # At p=B-1 rank 1 has no visible KV. The very next row writes its first
    # slot. Both rows are evaluated after that write in the same window.
    assert [local_visible_kv_len(m, 2, 4, 1) for m in (4, 5)] == [0, 1]
    before, after = run_boundary_window(1), run_boundary_window(2)
    assert (before[0] - after[0]).abs().max().item() == 0.0
    assert (before[1] - after[1]).abs().max().item() > 0.1


@pytest.mark.parametrize("k", range(4))
def test_every_rejection_position_and_full_acceptance(k: int) -> None:
    # These four real prompts give initial greedy agreement lengths 0,1,2,3
    # for seed 3. Truncating the proposals exercises all shorter windows.
    prompts = ((1, 2, 0), (1, 2, 1), (1, 5, 97), (1, 2, 92))
    oracle = DenseOracle(seed=3)
    engine = DomainEngine(4, seed=3)
    handles = [
        engine.submit(RequestSpec(i, prompt, 8, 3, (2, 3), "home_only", k))
        for i, prompt in enumerate(prompts)
    ]
    prefill = engine.step()
    assert [r.num_tokens for r in prefill.rank_plans] == [0, 0, 0, 12]
    for event in engine.last_events.completions:
        i = event.key.request_id
        hidden, logits = oracle.forward(prompts[i])
        first = logits[-1:].argmax(-1)
        expected = oracle.draft(hidden[-1:], first, k)
        assert event.rank == 3
        assert event.token_ids == tuple(first.tolist())
        assert event.draft_tokens == tuple(expected[0].tolist())

    plan = engine.step()
    assert [p.num_tokens for p in plan.rank_plans] == [0, 0, 4 * (k + 1), 4 * (k + 1)]
    group = engine.scheduler.registry.group_id_for_team((2, 3))
    actual = engine.workers[2].last_broadcasts[group, 1]
    assert torch.equal(actual, engine.workers[3].last_broadcasts[group, 1])
    assert actual.shape == (4, k + 1)
    events = engine.last_events.completions
    assert [c.accepted_count for c in events] == [min(a, k) for a in range(4)]
    for i, (event, query) in enumerate(zip(events, plan.rank_plans[2].queries, strict=True)):
        a = event.accepted_count
        assert query.q_len == k + 1 and query.placement.draft_team == (3,)
        assert query.committed_kv_frontier == 3
        assert query.reserved_kv_frontier == 4 + k
        assert event.rank == 3 and len(event.token_ids) == a + 1
        assert event.token_ids[:a] == query.spec_tokens[:a]
        assert actual[i].tolist() == [*event.token_ids, *([-1] * (k - a))]
        # A rejected proposal must not seed the next recurrent trajectory.
        hidden, _ = oracle.forward((*prompts[i], *query.token_ids[: a + 1]))
        drafts = oracle.draft(hidden[-1:], torch.tensor([event.token_ids[-1]]), k)
        assert event.draft_tokens == tuple(drafts[0].tolist())
    states = engine.scheduler.snapshot().requests
    for i, state in enumerate(states):
        assert state.committed_kv_frontier == state.reserved_kv_frontier == 4 + min(k, i)
    assert not engine.scheduler.pages.block_table(handles[0], 3)
    assert engine.run() == {
        handle: oracle.generate(prompt, 8) for handle, prompt in zip(handles, prompts, strict=True)
    }
    assert all(b.recyclable for pool in engine.scheduler.pages.pools for b in pool.blocks)


def test_mixed_teams_homes_and_draft_widths_share_a_tick() -> None:
    engine = DomainEngine(4, seed=3)
    oracle = DenseOracle(seed=3)
    requests = [
        RequestSpec(0, (1, 2, 0), 6, 2, (2,), draft_tokens=0),
        RequestSpec(1, (1, 2, 92), 7, 3, (2, 3), "home_only", 3),
        RequestSpec(2, (1, 2, 1), 6, 0, (0, 1), "replicated", 1),
        RequestSpec(3, (1, 5, 97), 6, 3, (0, 1, 2, 3), "home_only", 2),
        RequestSpec(4, (1, 2, 0), 5, 3, (2, 3), "replicated", 0),
        RequestSpec(5, (1, 2, 1), 6, 2, (2, 3), "home_only", 1),
    ]
    handles = [engine.submit(request) for request in requests]
    engine.step()
    first = {c.key.request_id: c for c in engine.last_events.completions}
    assert len(first) == len(requests)
    for request in requests:
        c = first[request.request_id]
        assert c.rank == request.home_rank and len(c.draft_tokens) == request.draft_tokens
    plan = engine.step()
    events = {c.key.request_id: c for c in engine.last_events.completions}
    assert len(events) == len(requests)
    for rank, worker in enumerate(engine.workers):
        local = plan.rank_plans[rank]
        expected = [r for r in requests if r.target_team and rank in r.target_team]
        assert [q.key.request_id for q in local.queries] == [r.request_id for r in expected]
        assert local.spec_tokens == tuple(
            t for r in expected for t in first[r.request_id].draft_tokens
        )
        assert local.max_draft_tokens == 3
        for (gid, src), buf in worker.last_broadcasts.items():
            team = engine.scheduler.registry.members(gid)
            members = [r for r in expected if r.target_team == team and r.home_rank == team[src]]
            assert buf.shape == (len(members), 4)
            for row, req in zip(buf.tolist(), members, strict=True):
                tokens = events[req.request_id].token_ids
                assert row == [*tokens, *([-1] * (4 - len(tokens)))]
    assert {k: tuple(v.shape) for k, v in engine.workers[3].last_broadcasts.items()} == {
        (5, 0): (1, 4),
        (5, 1): (2, 4),
        (6, 3): (1, 4),
    }
    assert engine.run() == {
        h: oracle.generate(r.prompt_token_ids, r.max_new_tokens)
        for h, r in zip(handles, requests, strict=True)
    }


@pytest.mark.parametrize("eos,limit", [(95, 10), (None, 3)])
def test_eos_mid_window_and_max_new_tokens(eos: int | None, limit: int) -> None:
    # Target emits 63 at prefill, then accepts drafts 123 and 95. EOS in
    # that prefix must suppress the correction/bonus and all future drafts.
    request = RequestSpec(7, (1, 5, 97), limit, 3, (2, 3), "home_only", 3, eos)
    engine = DomainEngine(4, seed=3)
    handle = engine.submit(request)
    engine.step()
    final = engine.step()
    assert final.rank_plans[3].queries[0].q_len == (4 if eos else 2)
    assert not engine.scheduler.has_pending
    (event,) = engine.last_events.completions
    assert event.token_ids == (123, 95) and not event.draft_tokens
    assert engine.workers[2].last_broadcasts[5, 1].tolist() == [[123, 95, -1, -1]]
    expected = DenseOracle(seed=3).generate(request.prompt_token_ids, limit, eos)
    assert engine.run()[handle] == expected == (63, 123, 95)
    assert engine.scheduler.drain().empty


def test_controlled_rejection_draws_and_clipping() -> None:
    logits = torch.zeros(1, 4, 4)
    draft = torch.tensor([[0, 1, 2]])
    sampled = verify(logits, draft, torch.tensor([[0.1, 0.3, 0.7, 0.8]]))
    assert sampled.accepted_counts.tolist() == [3]
    assert sampled.token_ids.tolist() == [[0, 1, 2, 3]]
    assert clip_verified(sampled, 4, 1) == ((0, 1), 2)
    assert clip_verified(sampled, 1, None) == ((0,), 1)
    rejected = verify(logits, draft, torch.tensor([[0.1, 0.8, 0.7, 0.8]]))
    assert rejected.accepted_counts.tolist() == [1]
    assert rejected.token_ids.tolist() == [[0, 3, -1, -1]]


def test_logical_rng_independent_of_ranks_chunking_and_speculation() -> None:
    request = RequestSpec(17, tuple(range(9)), 9, 3, (2, 3), "home_only", 3, rng_seed=123)
    reference = DomainEngine(1, seed=9)
    key = reference.submit(replace(request, home_rank=0, target_team=(0,), draft_tokens=0))
    engine = DomainEngine(4, seed=9, max_tokens_per_rank=4, pre_w_uv=False)
    engine.submit(RequestSpec(42, (11, 12), 5, 0, (0, 1), draft_tokens=2))
    other = engine.submit(request)
    assert engine.run()[other] == reference.run()[key]


def test_multi_block_reservation_and_atomic_failure() -> None:
    pages = DomainPageManager(4, blocks_per_rank=2, block_size=4)
    handle = RequestHandle(17, 1)
    team = (2, 3)
    pages.reserve_to_frontier(handle, team, 3)
    # One in-flight and one newly scheduled K=3 window require two more
    # pages on different ranks. Neither generation may change on failure.
    frontier = 3 + 2 * (3 + 1)
    blocker = pages.pools[2].allocate()
    before = pages.snapshot()
    with pytest.raises(MemoryError):
        pages.reserve_to_frontier(handle, team, frontier)
    assert pages.snapshot() == before
    pages.pools[2].release(blocker.block_id)
    pages.reserve_to_frontier(handle, team, frontier)
    assert [pages.active_owner(handle, i) for i in range(3)] == [2, 3, 2]
    assert pages.block_table(handle, 2) == (0, 1)
    assert pages.block_table(handle, 3) == (0,)
    pages.rollback(handle, 4)
    assert pages.block_table(handle, 2) == (0,)
    assert pages.block_table(handle, 3) == ()
    pages.release(handle)
    assert all(pool.free_count == 2 for pool in pages.pools)


@pytest.mark.parametrize("last", ["logical", "io", "migration", "compute"])
def test_four_independent_pins_quarantine_and_generation(last: Pin) -> None:
    pages = DomainPageManager(1, 1, 4)
    pool = pages.pools[0]
    block = pool.allocate()
    block.pin("io")
    block.pin("migration")
    block.pin("compute")
    pins: tuple[Pin, ...] = ("logical", "io", "migration", "compute")
    for kind in pins:
        if kind != last:
            block.unpin(kind)
    assert not block.recyclable and pool.free_count == 0
    with pytest.raises(MemoryError):
        pool.allocate()
    block.quarantined = True
    block.unpin(last)
    with pytest.raises(MemoryError):
        pool.allocate()
    assert block.generation == 1
    block.quarantined = False
    assert block.recyclable
    assert pool.allocate() is block and block.generation == 2


def test_no_spare_page_during_dp_to_cp_handoff() -> None:
    engine = DomainEngine(2, blocks_per_rank=1)
    handle = engine.submit(RequestSpec(0, (1, 2, 3, 4), 2, 1, (0, 1)))
    engine.step()
    plan = engine.scheduler.advance()
    assert not plan.schedule.ops and not plan.empty
    assert engine.scheduler.pages.resident_mask(handle, 0) == 0b11
    receipts = engine.run_tick(plan)
    (receipt,) = receipts.receipts
    assert receipt.actual_bytes == receipt.expected_bytes == 3 * 4 * (32 + 4) * 4
    stale = replace(receipt, dst_generation=receipt.dst_generation + 1)
    engine.scheduler.retire(EventBatch(receipts=(stale,)))
    assert engine.scheduler.pages.resident_mask(handle, 0) == 0b11
    engine.scheduler.retire(receipts)
    assert engine.scheduler.pages.resident_mask(handle, 0) == 0b01
    assert engine.run()[handle] == DenseOracle().generate((1, 2, 3, 4), 2)


def test_admission_leaves_room_to_finish_and_skips_oversized_prompt() -> None:
    engine = DomainEngine(1, blocks_per_rank=2, max_tokens_per_rank=8)
    oversized = engine.submit(RequestSpec(7, (1,) * 9, 1))
    keys = [engine.submit(RequestSpec(i, (1, 2, 3, 4), 2)) for i in range(2)]
    first = engine.step()
    assert [q.key.handle for q in first.rank_plans[0].queries] == [keys[0]]
    engine.abort(oversized)
    expected = DenseOracle().generate((1, 2, 3, 4), 2)
    assert engine.run() == dict.fromkeys(keys, expected)
