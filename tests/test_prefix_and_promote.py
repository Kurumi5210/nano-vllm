"""Directory, asynchronous admission and transaction lifetime regressions."""

from dataclasses import replace

import pytest
import torch

from nano_dycp import DomainEngine, RequestHandle, RequestSpec
from nano_dycp.backends.cpu.kv_pool_shm import LocalShmKVPool
from nano_dycp.backends.cpu.peer_transfer import InProcessPeerTransfer
from nano_dycp.core.abi import committed_prefix_keys, pack_step_plan, unpack_step_plan
from nano_dycp.core.types import MigrationChannel, StepPlan, TransferGetCmd
from nano_dycp.memory.migration import MigrationState
from nano_dycp.model.dense_oracle import DenseOracle

PROMPT = tuple(range(16))
WORLD = (0, 1, 2, 3)


class RecordingPool(LocalShmKVPool):
    def __init__(self, capacity_blocks: int = 32, delay_ticks: int = 2):
        super().__init__(capacity_blocks, delay_ticks=delay_ticks)
        self.gets: list[TransferGetCmd] = []

    def submit_get(self, cmd: TransferGetCmd) -> int:
        self.gets.append(cmd)
        return super().submit_get(cmd)


def next_forward(engine: DomainEngine, handle: RequestHandle) -> StepPlan:
    for _ in range(100):
        plan = engine.step()
        if any(q.key.handle == handle for rank in plan.rank_plans for q in rank.queries):
            return plan
    pytest.fail("waiting request never acquired a runnable lease")


def loading(engine: DomainEngine, handle: RequestHandle) -> None:
    for _ in range(100):
        if any(
            s.handle == handle and s.status == "LOADING_KV"
            for s in engine.scheduler.snapshot().requests
        ):
            return
        engine.step()
    pytest.fail("expected a live asynchronous prefix transfer")


@pytest.mark.parametrize("zos", [False, True])
@pytest.mark.parametrize("tail", [(), (21,)])
def test_dp_to_cp_preserves_physical_page_and_replays_last_token(
    zos: bool, tail: tuple[int, ...]
) -> None:
    pool = RecordingPool()
    engine = DomainEngine(
        4,
        kv_pool=pool,
        prefix_caching=True,
        write_through_l2=True,
        zos_enabled=zos,
        model_ver="test",
    )
    engine.submit(RequestSpec(1, PROMPT, 1, 2, (2,)))
    engine.run()
    keys = committed_prefix_keys("test", 4, "float32", PROMPT, 16)
    directory = engine.scheduler.prefix_dir
    assert pool.put_blocks == 4
    assert all(directory.entries[k].l1_rank_mask == 4 and directory.available(k) for k in keys)
    hit = directory.local(keys[2], 2)
    assert hit is not None and hit.recyclable
    generation = hit.generation
    original = {k: t[hit.block_id].clone() for k, t in engine.workers[2].regions.items()}
    prompt = PROMPT + tail
    handle = engine.submit(RequestSpec(2, prompt, 5, 3, WORLD, "home_only", 3))
    loading(engine, handle)
    assert [(g.prefix_key, g.dst_rank) for g in pool.gets] == [(keys[i], i) for i in (0, 1, 3)]
    blocks = engine.scheduler.pages.blocks(handle)
    assert blocks[2] is hit and hit.logical_ref_count == 1 and hit.io_pin_count == 0
    assert all(blocks[i].io_pin_count == 1 for i in (0, 1, 3))
    plan = next_forward(engine, handle)
    assert unpack_step_plan(pack_step_plan(plan)) == plan
    for i, rank in enumerate(plan.rank_plans):
        (query,) = rank.queries
        assert not query.is_prefill and query.token_ids == prompt[-1:]
        assert query.committed_kv_frontier == len(prompt) - 1
        assert query.read_only_kv == (not tail)
        assert not rank.transfer_cmds and rank.block_tables[0][0] == blocks[i].block_id
        prepared = engine.workers[i].last_prepared
        assert prepared is not None and prepared.positions.tolist() == [len(prompt) - 1]
        assert (prepared.write_slots.item() >= 0) == (bool(tail) and i == 0)
    assert pool.get_blocks == 3 and pool.bytes_get == 3 * engine.scheduler.io.block_bytes
    assert engine.run()[handle] == DenseOracle().generate(prompt, 5)
    assert hit.generation == generation and hit.recyclable
    for key, region in engine.workers[2].regions.items():
        assert torch.equal(region[hit.block_id], original[key])


def test_buddy_placement_favors_local_hits_and_reverse_cp_to_dp() -> None:
    pool = RecordingPool()
    engine = DomainEngine(
        4, kv_pool=pool, prefix_caching=True, write_through_l2=True, long_width=2, long_threshold=8
    )
    engine.submit(RequestSpec(1, PROMPT, 1, 2, (2,)))
    engine.run()
    directory = engine.scheduler.prefix_dir
    keys = directory.keys(PROMPT, 16)
    assert directory.score(keys, (2, 3)) == 2 and directory.score(keys, (0, 1)) == 0
    second = engine.submit(RequestSpec(2, PROMPT, 3))
    assert engine.scheduler.snapshot().requests[0].decode_team == (2, 3)
    oracle = DenseOracle()
    assert engine.run()[second] == oracle.generate(PROMPT, 3)
    assert [cmd.dst_rank for cmd in pool.gets] == [3, 3]
    pool.gets.clear()
    third = engine.submit(RequestSpec(3, PROMPT, 3, 3, (3,)))
    assert engine.run()[third] == engine.scheduler.outputs[second]
    assert [cmd.prefix_key for cmd in pool.gets] == [keys[0], keys[2]]


@pytest.mark.parametrize("fault", ["lru", "short", "generation", "timeout", "unquiesced", "error"])
def test_only_verified_contiguous_blocks_survive(fault: str) -> None:
    pool = RecordingPool(capacity_blocks=4, delay_ticks=10)
    engine = DomainEngine(
        4,
        kv_pool=pool,
        prefix_caching=True,
        write_through_l2=True,
        max_tokens_per_rank=6,
        zos_enabled=True,
    )
    engine.submit(RequestSpec(1, PROMPT, 1, 2, (2,)))
    engine.run()
    keys = engine.scheduler.prefix_dir.keys(PROMPT, 16)
    if fault != "lru":
        pool.inject_fault(fault, op="get", prefix_key=keys[1])
    handle = engine.submit(RequestSpec(2, PROMPT, 5, 3, WORLD, draft_tokens=3))
    loading(engine, handle)
    first, failed, _, later = engine.scheduler.pages.blocks(handle)
    old_generation = later.generation
    if fault == "lru":
        # Evict b=1 after lookup, while both earlier and later GETs still succeed.
        assert pool.lookup([keys[0], keys[2], keys[3]]) == [True] * 3
        other = engine.submit(RequestSpec(3, (42, 43, 44, 45), 1, 2, (2,)))
        # Give the competing committed PUT priority over the queued GETs.
        pool.delay_ticks = 0
        next_forward(engine, other)
        engine.step()
        assert other in engine.scheduler.outputs
        engine.step()
        assert pool.lookup(list(keys)) == [True, False, True, True]
    plan = next_forward(engine, handle)
    query = plan.rank_plans[3].queries[0]
    assert query.is_prefill and query.placement.target_team == (3,)
    assert query.committed_kv_frontier == 4 and query.token_ids == PROMPT[4:10]
    assert engine.scheduler.prefix_dir.local(keys[0], 0) is first
    assert engine.scheduler.prefix_dir.local(keys[3], 3) is None
    assert later.recyclable or later.generation > old_generation
    if fault in ("timeout", "unquiesced"):
        assert failed.quarantined and not failed.recyclable
        pool.quiesce()
    assert engine.run()[handle] == DenseOracle().generate(PROMPT, 5)
    assert all(b.recyclable for p in engine.scheduler.pages.pools for b in p.blocks)


@pytest.mark.parametrize("capacity", [1, 2])
def test_loading_keeps_admission_lease_while_short_work_bypasses(capacity: int) -> None:
    pool = RecordingPool(delay_ticks=5)
    engine = DomainEngine(
        2,
        kv_pool=pool,
        prefix_caching=True,
        write_through_l2=True,
        max_num_seqs=capacity,
        blocks_per_rank=5,
    )
    seed = RequestSpec(1, PROMPT, 1, 0)
    engine.submit(seed)
    engine.run()
    long = engine.submit(replace(seed, request_id=2, home_rank=1, max_new_tokens=4))
    loading(engine, long)
    lease = engine.scheduler.pages.blocks(long)
    generations = [b.generation for b in lease]
    short = engine.submit(RequestSpec(3, (99,), 1, 0))
    plan = engine.step()
    if capacity == 2:
        assert plan.rank_plans[0].queries[0].key.handle == short
        assert short in engine.scheduler.outputs and long not in engine.scheduler.outputs
    else:
        assert plan.empty and short not in engine.scheduler.outputs
    next_forward(engine, long)
    assert engine.scheduler.pages.blocks(long) == lease
    assert [b.generation for b in lease] == generations
    assert len(pool.gets) == 4
    assert engine.run()[long] == DenseOracle().generate(PROMPT, 4)


def test_zos_never_publishes_reservations_or_rejected_drafts() -> None:
    pool = RecordingPool(delay_ticks=8)
    engine = DomainEngine(
        seed=3, kv_pool=pool, prefix_caching=True, write_through_l2=True, zos_enabled=True
    )
    prompt = (1, 2)
    handle = engine.submit(RequestSpec(1, prompt, 8, draft_tokens=3))
    directory = engine.scheduler.prefix_dir
    engine.step()
    engine.step()
    engine.step()
    (state,) = engine.scheduler.snapshot().requests
    assert state.committed_kv_frontier == 3 < state.reserved_kv_frontier
    assert not directory.entries and not pool.pending_count
    engine.step()
    state = engine.scheduler.snapshot().requests[0]
    expected = directory.keys(prompt + state.generated, state.committed_kv_frontier)
    assert tuple(directory.entries) == expected and len(expected) == 1
    src = directory.local(expected[0], 0)
    assert src is not None and src.io_pin_count == 1
    engine.abort(handle)
    assert engine.step().empty
    assert not src.logical_ref_count and not src.recyclable
    engine.run()
    assert src.recyclable and pool.put_blocks == 1 and directory.available(expected[0])


def test_race5_concurrent_put_get_and_promotion_after_retirement() -> None:
    pool, peer = RecordingPool(delay_ticks=12), InProcessPeerTransfer(delay_ticks=8)
    engine = DomainEngine(
        4,
        kv_pool=pool,
        peer_transfer=peer,
        prefix_caching=True,
        write_through_l2=True,
        blocks_per_rank=6,
    )
    engine.submit(RequestSpec(1, PROMPT, 1, 2))
    engine.run()
    waiting = engine.submit(RequestSpec(2, PROMPT, 2, 3))
    loading(engine, waiting)
    gets = engine.scheduler.pages.blocks(waiting)
    moving = engine.submit(RequestSpec(3, tuple(range(30, 42)), 6, 0, (0,)))
    next_forward(engine, moving)
    txn = engine.promote(moving, WORLD, channel=MigrationChannel.P2P_DIRECT)
    engine.step()
    short = engine.submit(RequestSpec(4, (10, 11, 12, 13), 1, 1))
    next_forward(engine, short)
    assert txn.state == MigrationState.TRANSFERRING and short in engine.scheduler.outputs
    assert peer.pending_count == 2 and pool.pending_count == 8
    block = engine.scheduler.prefix_dir.local(
        engine.scheduler.prefix_dir.keys((10, 11, 12, 13), 4)[0], 1
    )
    assert block is not None and not block.logical_ref_count and block.io_pin_count == 1
    assert all(page.io_pin_count == 2 for page in txn.sources[1:])
    assert all(p.io_pin_count == 1 for p in gets)
    engine.abort(moving)
    engine.abort(waiting)
    pinned = (*gets, *txn.sources, *txn.destinations.values(), block)
    assert all(not p.logical_ref_count and not p.recyclable for p in pinned)
    generations = [p.generation for p in pinned]
    engine.submit(RequestSpec(5, (90, 91), 1, 0))
    engine.step()
    assert [p.generation for p in pinned] == generations
    engine.run()
    assert all(p.recyclable for rank in engine.scheduler.pages.pools for p in rank.blocks)
    assert (pool.pending_count, peer.pending_count) == (0, 0)


def test_l1_reclaim_invalidates_old_hash_before_reusing_physical_id() -> None:
    engine = DomainEngine(prefix_caching=True, blocks_per_rank=1)
    engine.submit(RequestSpec(1, (1, 2, 3, 4), 1))
    engine.run()
    directory = engine.scheduler.prefix_dir
    (old,) = directory.entries
    page = directory.local(old, 0)
    assert page is not None and page.recyclable
    engine.submit(RequestSpec(2, (2, 3, 4, 5), 1))
    engine.run()
    assert directory.local(old, 0) is None and page.generation == 2


def test_concurrent_promotions_cannot_strand_a_peer_at_a_block_boundary() -> None:
    # The first promotion can stage one block on rank 1. The second
    # needs two pages on rank 0, which has only one spare. Committing
    # the first would then strand BOTH requests on rank 1 at F=12.
    engine = DomainEngine(2, blocks_per_rank=4, peer_transfer=InProcessPeerTransfer())
    prompt = tuple(range(9))
    handles = [engine.submit(RequestSpec(i, prompt, 8, i, (i,), draft_tokens=3)) for i in range(2)]
    engine.step()
    txns = [engine.promote(handle, (0, 1)) for handle in handles]
    assert engine.run() == dict.fromkeys(handles, DenseOracle().generate(prompt, 8))
    assert all(txn.failed for txn in txns)
    assert all(b.recyclable for p in engine.scheduler.pages.pools for b in p.blocks)


def test_dp_suffix_returns_to_the_original_striped_cache_pages() -> None:
    pool = RecordingPool()
    engine = DomainEngine(4, kv_pool=pool, prefix_caching=True, write_through_l2=True)
    engine.submit(RequestSpec(1, PROMPT, 1, 2))
    engine.run()
    prompt = PROMPT + (42, 43)
    handle = engine.submit(RequestSpec(2, prompt, 4, 3, WORLD))
    loading(engine, handle)
    saved = engine.scheduler.pages.blocks(handle)
    generations = [b.generation for b in saved]
    dp = next_forward(engine, handle)
    assert dp.rank_plans[3].queries[0].token_ids == (42, 43)
    cp = engine.step()
    assert [len(r.transfer_cmds) for r in cp.rank_plans] == [1, 0, 0, 0]
    assert all(engine.scheduler.pages.blocks(handle)[i] is b for i, b in enumerate(saved))
    assert [b.generation for b in saved] == generations
    assert engine.run()[handle] == DenseOracle().generate(prompt, 4)
    assert pool.get_blocks == 3


def test_sharded_l2_hit_does_not_require_full_dp_capacity() -> None:
    pool = RecordingPool()
    producer = DomainEngine(kv_pool=pool, write_through_l2=True)
    producer.submit(RequestSpec(0, PROMPT, 1))
    producer.run()
    producer.close()
    # Eight slots per rank cannot fit a 16-token DP prompt. The consumer
    # can serve this request directly from the verified striped pages.
    consumer = DomainEngine(
        4, kv_pool=pool, blocks_per_rank=2, prefix_caching=True, max_num_seqs=1, zos_enabled=True
    )
    handle = consumer.submit(RequestSpec(1, PROMPT, 5, 3, WORLD, draft_tokens=3))
    assert consumer.run()[handle] == DenseOracle().generate(PROMPT, 5)
    assert pool.get_blocks == 4
    consumer.close()
