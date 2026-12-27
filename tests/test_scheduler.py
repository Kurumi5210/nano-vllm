"""Control-plane invariants independent of the numerical worker."""

from dataclasses import replace

import pytest

from nano_dycp.core.abi import pack_step_plan, serialize_snapshot, unpack_step_plan
from nano_dycp.core.types import Completion, Placement, StepPlan
from nano_dycp.scheduler.interface import EventBatch, RequestSpec
from nano_dycp.scheduler.py_scheduler import PythonSchedulerCore


def _feedback(plan: StepPlan) -> EventBatch:
    """Emit one token from each home and distinct drafts for each request."""
    return EventBatch(
        tuple(
            Completion(
                q.key,
                rank.rank,
                0,
                (50 + q.key.request_id,) if q.sample else (),
                tuple(q.key.request_id * 10 + i for i in range(q.draft_width)) if q.sample else (),
            )
            for rank in plan.rank_plans
            for q in rank.queries
            if rank.rank == q.placement.home_rank
        )
    )


def test_invalid_placement_does_not_mutate_the_scheduler() -> None:
    core = PythonSchedulerCore(4)
    before = core.snapshot()
    assert Placement(1, 3, (3, 2)) == Placement(1, 3, (2, 3), (3,))
    for team in ((1, 2), (0, 1), (3, 3), (2, 3, 4, 5)):
        with pytest.raises(ValueError):
            core.submit(RequestSpec(1, (1,), 3, home_rank=3, target_team=team))
    assert core.snapshot() == before


@pytest.mark.parametrize("budget,blocks", [(5, 8), (16, 2)])
def test_short_request_bypasses_long_waiter(budget: int, blocks: int) -> None:
    core = PythonSchedulerCore(max_tokens_per_rank=budget, blocks_per_rank=blocks)
    for request_id, length in ((1, 4), (2, 5), (3, 1)):
        core.submit(RequestSpec(request_id, (1,) * length, 1))
    first = core.advance()
    assert [q.key.request_id for q in first.rank_plans[0].queries] == [1, 3]
    assert {s.handle.request_id for s in core.snapshot().pages.leases} == {1, 3}
    second = core.advance(_feedback(first))
    assert [q.key.request_id for q in second.rank_plans[0].queries] == [2]
    assert core.advance(_feedback(second)).empty
    assert not core.snapshot().pages.leases
    assert core.drain().empty


def test_full_decode_budget_on_each_member_and_local_spec_tokens() -> None:
    core = PythonSchedulerCore(4, max_tokens_per_rank=4)
    core.submit(RequestSpec(1, (1, 2, 3), 9, 3, (2, 3), "home_only", 3))
    core.submit(RequestSpec(2, (4,), 9, 2))
    core.submit(RequestSpec(3, (5,), 9, 3))
    core.submit(RequestSpec(4, (6,), 9, 0, draft_tokens=1))
    prefill = core.advance()
    for rank in prefill.rank_plans:
        assert all(q.is_prefill and q.placement.target_team == (rank.rank,) for q in rank.queries)
        assert not rank.spec_tokens
    decode = core.advance(_feedback(prefill))
    # Four verification rows consume the entire budget on both ranks 2 and 3.
    assert [r.num_tokens for r in decode.rank_plans] == [2, 0, 4, 4]
    assert [r.spec_tokens for r in decode.rank_plans] == [
        (40,),
        (),
        (10, 11, 12),
        (10, 11, 12),
    ]
    (q,) = decode.rank_plans[2].queries
    assert decode.rank_plans[3].queries == (q,)
    assert q.placement == Placement(1, 3, (2, 3), moe_mode="home_only")
    assert q.token_ids == (51, 10, 11, 12)
    assert (q.committed_kv_frontier, q.reserved_kv_frontier) == (3, 7)
    assert all(r.max_draft_tokens == 3 for r in decode.rank_plans)
    assert len(decode.rank_plans[2].transfer_cmds) == 1
    assert core.pages.active_owner(q.key.handle, 0) == 2
    assert core.pages.resident_mask(q.key.handle, 0) == 0b1100
    broadcasts = [op for op in decode.schedule.ops if op.op_kind == "broadcast_"]
    assert [(op.group_src, op.shape) for op in broadcasts] == [
        (1, (4, 64)),
        (1, (4, 64)),
        (1, (1, 4)),
    ]
    core.retire(_feedback(decode))
    assert core.pages.resident_mask(q.key.handle, 0) == 0b0100
    assert not core.pages.block_table(q.key.handle, 3)


def test_chunked_prefill_and_partial_acceptance() -> None:
    core = PythonSchedulerCore(2, max_tokens_per_rank=4)
    prompt = tuple(range(10))
    core.submit(RequestSpec(1, prompt, 8, home_rank=1, target_team=(0, 1), draft_tokens=3))
    plan = core.advance()
    for start in (0, 4, 8):
        assert not plan.rank_plans[0].queries
        (q,) = plan.rank_plans[1].queries
        assert q.token_ids == prompt[start : start + 4]
        assert q.is_prefill and q.sample == (start == 8)
        assert q.committed_kv_frontier == start
        plan = core.advance(_feedback(plan))

    (q,) = plan.rank_plans[1].queries
    assert (q.committed_kv_frontier, q.reserved_kv_frontier) == (10, 14)
    one_accepted = Completion(q.key, 1, 1, (10, 70), (71, 72, 73))
    # Duplicate delivery cannot advance F twice.
    next_plan = core.advance(EventBatch((one_accepted, one_accepted)))
    (next_q,) = next_plan.rank_plans[0].queries
    assert next_q.token_ids == (70, 71, 72, 73)
    assert (next_q.committed_kv_frontier, next_q.reserved_kv_frontier) == (12, 16)


def test_team_with_multiple_sampling_and_moe_sources() -> None:
    core = PythonSchedulerCore(4)
    core.submit(RequestSpec(1, (5,), 8, 3, (2, 3), "home_only", 3))
    core.submit(RequestSpec(2, (7,), 8, 2, (2, 3), "home_only", 1))
    core.submit(RequestSpec(3, (9,), 8, 2, (2, 3), "replicated", 0))
    plan = core.advance(_feedback(core.advance()))
    merges = [op.shape for op in plan.schedule.ops if op.op_kind == "all_gather_into"]
    assert merges == [(7, 4, 9)] * 3
    broadcasts = [op for op in plan.schedule.ops if op.op_kind == "broadcast_"]
    # Only home_only rows need layer broadcasts. Sampling covers all three
    # requests, grouped by local source regardless of submission order.
    assert [(op.group_src, op.shape) for op in broadcasts] == [
        (0, (2, 64)),
        (1, (4, 64)),
        (0, (2, 64)),
        (1, (4, 64)),
        (0, (2, 4)),
        (1, (1, 4)),
    ]


def test_abort_reentry_and_all_stale_key_fields() -> None:
    core = PythonSchedulerCore(2, blocks_per_rank=1)
    request = RequestSpec(1, (1,), 1, home_rank=1)
    old = core.submit(request)
    issued = core.advance()
    core.abort(old)
    new = core.submit(request)
    assert new.incarnation == old.incarnation + 1
    assert core.advance().empty  # The canceled worker still owns the only page.
    assert core.snapshot().pages.leases[0].handle == old
    reissued = core.advance(_feedback(issued))
    assert core.snapshot().pages.leases[0].handle == new
    (q,) = reissued.rank_plans[1].queries
    key = q.key
    stale = tuple(
        Completion(k, 1, 0, (99,))
        for k in (
            key._replace(request_id=2),
            key._replace(incarnation=old.incarnation),
            key._replace(placement_epoch=key.placement_epoch + 1),
            key._replace(prev_tick=key.prev_tick - 1),
            key._replace(model_role="draft"),
        )
    )
    before = core.snapshot()
    core.retire(EventBatch((*stale, Completion(key, 0, 0, (99,)))))
    assert core.snapshot() == before
    core.retire(_feedback(reissued))
    assert core.snapshot().outputs == ((new, (51,)),)
    assert not core.has_pending


def test_auto_placement_and_deterministic_wire_replay() -> None:
    def replay(seed: int) -> list[tuple[bytes, bytes]]:
        core = PythonSchedulerCore(4, long_threshold=5, long_width=2, blocks_per_rank=8)
        request = RequestSpec(1, (1,) * 5, 3, home_rank=3, draft_tokens=2)
        core.submit(replace(request, rng_seed=seed))
        core.submit(RequestSpec(2, (2,), 3, home_rank=2))
        plans = []
        events = EventBatch()
        for _ in range(4):
            plan = core.advance(events)
            frame = pack_step_plan(plan)
            assert unpack_step_plan(frame) == plan
            plans.append((frame, serialize_snapshot(core.snapshot())))
            if plan.empty:
                break
            if not plan.rank_plans[2].queries[0].is_prefill:
                assert [q.placement.target_team for q in plan.rank_plans[2].queries] == [
                    (2, 3),
                    (2,),
                ]
            events = _feedback(plan)
        assert not core.has_pending
        return plans

    trace = replay(37)
    assert trace == replay(37)
    other = replay(38)
    assert trace[0][0] != other[0][0]
    assert trace[0][1] != other[0][1]
