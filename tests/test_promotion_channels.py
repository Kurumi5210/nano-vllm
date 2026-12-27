"""Online DP to CP transaction checks at the individual receipt boundaries."""

from collections.abc import Callable

import pytest
import torch

from nano_dycp.backends.cpu.kv_pool_shm import LocalShmKVPool
from nano_dycp.backends.cpu.peer_transfer import InProcessPeerTransfer
from nano_dycp.backends.cpu.stream_event import CpuStreamEventBackend
from nano_dycp.core.types import MigrationChannel, Team
from nano_dycp.engine.engine import DomainEngine
from nano_dycp.memory.migration import MigrationState, MigrationTransaction, PromotionCostModel
from nano_dycp.model.dense_oracle import DenseOracle
from nano_dycp.scheduler.interface import RequestSpec
from nano_dycp.scheduler.py_scheduler import PythonSchedulerCore


def _until(engine: DomainEngine, ready: Callable[[], bool]) -> None:
    for _ in range(50):
        if ready():
            return
        engine.step()
    pytest.fail("transaction made no progress")


@pytest.mark.parametrize("channel", list(MigrationChannel))
@pytest.mark.parametrize("zos", [False, True])
@pytest.mark.parametrize("length,home,kept", [(19, 0, (0, 4)), (17, 1, (1,))])
def test_online_mtp_promotion(
    channel: MigrationChannel,
    zos: bool,
    length: int,
    home: int,
    kept: tuple[int, ...],
) -> None:
    # Both prompts reject the first draft. Draining the pending verify
    # therefore freezes exactly 20 or 18 tokens (five physical pages).
    pool = LocalShmKVPool(delay_ticks=1)
    peer = InProcessPeerTransfer(delay_ticks=1)
    engine = DomainEngine(
        4, zos_enabled=zos, kv_pool=pool, peer_transfer=peer, migration_channel=channel
    )
    prompt = tuple(range(length))
    handle = engine.submit(RequestSpec(1, prompt, 7, home, (home,), "home_only", 3))
    pages = engine.scheduler.pages
    for _ in range(5):
        plan = engine.step()
        if any(not q.is_prefill for q in plan.rank_plans[home].queries):
            break
    else:
        pytest.fail("missing DP verify")
    before = engine.scheduler.snapshot().requests[0]
    if zos:
        assert before.committed_kv_frontier == length and before.pending is not None
        assert before.pending.q_len == 4
    txn = engine.promote(handle, (0, 1, 2, 3))
    assert txn.state == MigrationState.DRAINING
    _until(engine, lambda: txn.state == MigrationState.SNAPSHOT)
    assert txn.compute_fence is not None and txn.compute_fence.query()
    assert (txn.frontier, txn.kept) == (length + 1, kept)
    assert not engine.scheduler.snapshot().requests[0].draft_tokens
    assert len(txn.sources) == 5
    assert all(b.migration_pin_count == 1 for b in txn.sources)
    original = [
        {
            k: t[src.block_id].view(torch.uint8).clone()
            for k, t in engine.workers[home].regions.items()
        }
        for src in txn.sources
    ]
    engine.step()
    assert txn.state == MigrationState.TRANSFERRING
    moved = 5 - len(kept)
    assert len(txn.destinations) == moved
    for i, dst in txn.destinations.items():
        assert pages.active_owner(handle, i) == home
        assert dst.rank == i % 4
        assert dst.io_pin_count == dst.migration_pin_count == txn.sources[i].io_pin_count == 1
    _until(engine, lambda: txn.state == MigrationState.EPOCH_COMMIT)
    assert engine.scheduler.snapshot().requests[0].placement.epoch == 0
    # Include the unused bytes in the exclusive tail and check every layer.
    for i, dst in txn.destinations.items():
        assert pages.active_owner(handle, i) == home
        assert pages.resident_mask(handle, i) == (1 << home) | (1 << dst.rank)
        for key, data in engine.workers[dst.rank].regions.items():
            assert torch.equal(data[dst.block_id].view(torch.uint8), original[i][key])
    nbytes = sum(t.numel() for t in original[0].values()) * moved
    if channel == MigrationChannel.KV_POOL_RELAY:
        assert pool.get_blocks == pool.put_blocks == moved
        assert pool.bytes_put == pool.bytes_get == nbytes
        assert peer.peer_copy_blocks == 0
    else:
        assert (peer.peer_copy_blocks, peer.peer_copy_bytes) == (moved, nbytes)
        assert pool.get_blocks == pool.put_blocks == 0

    first = engine.step()
    assert txn.history == list(MigrationState) and not txn.failed
    (resumed,) = first.rank_plans[home].queries
    assert resumed.placement.epoch == 1 and resumed.placement.draft_team == (home,)
    assert resumed.q_len == 1 and resumed.remap_key is None
    blocks = pages.blocks(handle)
    for i, src in enumerate(txn.sources):
        assert pages.active_owner(handle, i) == i % 4
        assert pages.resident_mask(handle, i) == 1 << (i % 4)
        assert (blocks[i] is src) == (i in kept)
        assert src.migration_pin_count == src.io_pin_count == 0
    assert any(q.q_len > 1 for q in engine.step().rank_plans[home].queries)
    assert engine.run()[handle] == DenseOracle().generate(prompt, 7)
    assert all(b.recyclable for p in pages.pools for b in p.blocks)


@pytest.mark.parametrize(
    "channel,team,length,direct",
    [
        (MigrationChannel.KV_POOL_RELAY, (2, 3), 12, 0),
        (MigrationChannel.AUTO, (0, 1, 2, 3), 13, 1),
    ],
)
def test_warm_relay_and_mixed_auto(
    channel: MigrationChannel, team: Team, length: int, direct: int
) -> None:
    pool = LocalShmKVPool()
    peer = InProcessPeerTransfer()
    engine = DomainEngine(
        4, kv_pool=pool, peer_transfer=peer, prefix_caching=True, write_through_l2=True
    )
    prompt = tuple(range(length))
    handle = engine.submit(RequestSpec(1, prompt, 5, team[1]))
    _until(engine, lambda: bool(engine.last_events.completions))
    txn = engine.promote(handle, team, channel=channel)
    _until(engine, lambda: pool.put_blocks == 3)
    pool.reset_counters()
    _until(engine, lambda: txn.state == MigrationState.RUNNING)
    assert not txn.failed and txn.kept == (1,)
    # Only blocks 0 and 2 need L2. The optional partial tail goes direct.
    assert (pool.put_blocks, pool.get_blocks, peer.peer_copy_blocks) == (0, 2, direct)
    assert engine.run()[handle] == DenseOracle().generate(prompt, 5)


@pytest.mark.parametrize("channel", list(MigrationChannel))
def test_destination_l1_precedes_channel_selection(channel: MigrationChannel) -> None:
    pool = LocalShmKVPool()
    peer = InProcessPeerTransfer(enabled=channel != MigrationChannel.AUTO)
    engine = DomainEngine(4, kv_pool=pool, peer_transfer=peer, prefix_caching=True)
    prompt = tuple(range(12))
    engine.submit(RequestSpec(1, prompt, 1, 1))
    engine.run()
    directory = engine.scheduler.prefix_dir
    name = directory.keys(prompt, len(prompt))[1]
    cached = directory.local(name, 1)
    assert cached is not None
    generation = cached.generation
    handle = engine.submit(RequestSpec(2, prompt, 4, 0))
    _until(engine, lambda: bool(engine.scheduler.snapshot().requests[0].generated))
    txn = engine.promote(handle, (0, 1, 2, 3), channel=channel)
    _until(engine, lambda: txn.state == MigrationState.RUNNING)
    assert not txn.failed and txn.destinations[1] is cached
    assert cached.generation == generation and cached.logical_ref_count == 1
    # Only block 2 needs to move. AUTO falls back to the pool when unreachable.
    if channel == MigrationChannel.P2P_DIRECT:
        assert (pool.put_blocks, pool.get_blocks, peer.peer_copy_blocks) == (0, 0, 1)
    else:
        assert (pool.put_blocks, pool.get_blocks, peer.peer_copy_blocks) == (1, 1, 0)
    assert engine.run()[handle] == DenseOracle().generate(prompt, 4)


def test_persist_after_p2p_does_not_delay_epoch_commit() -> None:
    pool = LocalShmKVPool(delay_ticks=20)
    peer = InProcessPeerTransfer()
    engine = DomainEngine(4, kv_pool=pool, peer_transfer=peer, also_persist_l2=True)
    prompt = tuple(range(13))
    handle = engine.submit(RequestSpec(7, prompt, 5, 0))
    engine.step()
    txn = engine.promote(handle, (0, 1, 2, 3), channel=MigrationChannel.P2P_DIRECT)
    _until(engine, lambda: txn.state == MigrationState.RUNNING)
    assert (peer.peer_copy_blocks, pool.put_blocks, pool.pending_count) == (3, 0, 2)
    assert [b.io_pin_count for b in txn.sources] == [0, 1, 1, 0]
    assert engine.run()[handle] == DenseOracle().generate(prompt, 5)
    assert pool.put_blocks == 2 and pool.get_blocks == 0
    assert all(b.io_pin_count == 0 for b in txn.sources)


def test_drain_delayed_compute_and_rollback_without_capacity() -> None:
    peer = InProcessPeerTransfer()
    engine = DomainEngine(4, blocks_per_rank=4, peer_transfer=peer)
    handle = engine.submit(RequestSpec(1, tuple(range(12)), 4, 0))
    engine.step()
    scheduler = engine.scheduler
    # This test drives the reference transaction and allocates blockers directly.
    assert isinstance(scheduler, PythonSchedulerCore)
    directory, pages, io = scheduler.prefix_dir, scheduler.pages, scheduler.io
    txn = MigrationTransaction(handle, (0, 1, 2, 3))
    streams = CpuStreamEventBackend(delay=3)
    event = streams.record(streams.stream("compute"))
    # Rank 1 could take its page, but rank 2 cannot. The whole reservation
    # must roll back without even advancing a generation on rank 1.
    blockers = [pages.pools[2].allocate() for _ in range(4)]
    old = pages.snapshot()
    state = scheduler.snapshot().requests[0]
    state = txn.advance(state, pages, directory, io, 2, event)
    assert txn.state == MigrationState.DRAINING and pages.snapshot() == old
    streams.advance(2)
    state = txn.advance(state, pages, directory, io, 3, None)
    assert txn.state == MigrationState.DRAINING and not io.pending
    streams.advance()
    state = txn.advance(state, pages, directory, io, 4, None)
    assert txn.state == MigrationState.SNAPSHOT
    state = txn.advance(state, pages, directory, io, 5, None)
    assert txn.failed and state.placement.epoch == 0
    assert pages.snapshot() == old and not io.pending
    for page in blockers:
        page.unpin("logical")
    engine.abort(handle)


@pytest.mark.parametrize(
    "op,fault",
    [
        ("put", "error"),
        ("get", "short"),
        ("peer_copy", "generation"),
        ("get", "timeout"),
        ("peer_copy", "timeout"),
    ],
)
def test_transfer_failure_keeps_the_dp_lease(op: str, fault: str) -> None:
    pool = LocalShmKVPool()
    peer = InProcessPeerTransfer()
    engine = DomainEngine(4, kv_pool=pool, peer_transfer=peer)
    prompt = tuple(range(12))
    handle = engine.submit(RequestSpec(9, prompt, 5, 0))
    engine.step()
    direct = op == "peer_copy"
    channel = MigrationChannel.P2P_DIRECT if direct else MigrationChannel.KV_POOL_RELAY
    backend = peer if direct else pool
    backend.inject_fault(fault, op=op)
    txn = engine.promote(handle, (0, 1, 2, 3), channel=channel)
    _until(engine, lambda: txn.state == MigrationState.RUNNING)
    assert txn.failed and MigrationState.EPOCH_COMMIT not in txn.history
    state = engine.scheduler.snapshot().requests[0]
    assert state.placement.epoch == 0 and state.placement.target_team == (0,)
    assert all(engine.scheduler.pages.blocks(handle)[i] is src for i, src in enumerate(txn.sources))
    assert all(
        not b.logical_ref_count and not b.migration_pin_count for b in txn.destinations.values()
    )
    if fault == "timeout":
        (quarantined,) = [b for b in txn.destinations.values() if b.quarantined]
        assert not quarantined.recyclable
        backend.quiesce()
        engine.step()
    assert all(b.recyclable for b in txn.destinations.values())
    assert engine.run()[handle] == DenseOracle().generate(prompt, 5)


@pytest.mark.parametrize("direct", [False, True])
def test_timed_out_source_read_blocks_partial_tail_writes(direct: bool) -> None:
    pool = LocalShmKVPool()
    peer = InProcessPeerTransfer()
    engine = DomainEngine(2, kv_pool=pool, peer_transfer=peer)
    prompt = tuple(range(6))
    handle = engine.submit(RequestSpec(7, prompt, 5, 0))
    engine.step()
    backend = peer if direct else pool
    backend.inject_fault("timeout", op="peer_copy" if direct else "put")
    channel = MigrationChannel.P2P_DIRECT if direct else MigrationChannel.KV_POOL_RELAY
    txn = engine.promote(handle, (0, 1), channel=channel)
    _until(engine, lambda: txn.state == MigrationState.RUNNING)
    assert txn.failed and txn.sources[1].io_pin_count == 1
    assert engine.step().empty
    assert engine.scheduler.snapshot().requests[0].committed_kv_frontier == 6
    backend.quiesce()
    assert not engine.step().empty
    assert txn.sources[1].io_pin_count == 0
    assert engine.run()[handle] == DenseOracle().generate(prompt, 5)


def test_abort_before_commit_never_activates_a_staged_replica() -> None:
    peer = InProcessPeerTransfer()
    engine = DomainEngine(2, peer_transfer=peer)
    request = RequestSpec(9, tuple(range(8)), 4, 0)
    old = engine.submit(request)
    engine.step()
    txn = engine.promote(old, (0, 1))
    _until(engine, lambda: txn.state == MigrationState.EPOCH_COMMIT)
    pages = engine.scheduler.pages
    assert pages.resident_mask(old, 1) == 3 and pages.active_owner(old, 1) == 0
    engine.abort(old)
    new = engine.submit(request)
    assert new.incarnation == old.incarnation + 1
    assert engine.run() == {new: DenseOracle().generate(request.prompt_token_ids, 4)}
    assert txn.failed and all(b.recyclable for p in pages.pools for b in p.blocks)


@pytest.mark.parametrize("during_get", [False, True])
def test_abort_cancels_the_private_tail_relay(during_get: bool) -> None:
    pool = LocalShmKVPool(delay_ticks=3)
    engine = DomainEngine(2, kv_pool=pool)
    handle = engine.submit(RequestSpec(7, tuple(range(6)), 5, 0))
    engine.step()
    txn = engine.promote(handle, (0, 1), channel=MigrationChannel.KV_POOL_RELAY)
    _until(engine, lambda: txn.state == MigrationState.TRANSFERRING)
    if during_get:
        _until(engine, lambda: pool.put_blocks == 1)
    engine.abort(handle)
    assert txn.destinations[1].io_pin_count == 1
    assert engine.run() == {}
    assert pool.put_blocks == int(during_get) and pool.get_blocks == 0
    assert txn.failed and all(b.recyclable for p in engine.scheduler.pages.pools for b in p.blocks)


@pytest.mark.parametrize("profitable", [False, True])
def test_threshold_and_strict_break_even(profitable: bool) -> None:
    peer = InProcessPeerTransfer()
    channel = MigrationChannel.P2P_DIRECT
    cost = PromotionCostModel(2.0, 1.0, {channel: 1.0 if profitable else 8.0})
    assert not cost.profitable(int(cost.migration[channel]), channel)
    engine = DomainEngine(
        4,
        long_threshold=999,
        peer_transfer=peer,
        migration_channel=channel,
        promote_threshold=10,
        promotion_cost=cost,
    )
    prompt = tuple(range(8))
    handle = engine.submit(RequestSpec(8, prompt, 8, 1))
    assert engine.run()[handle] == DenseOracle().generate(prompt, 8)
    assert (handle in engine.scheduler.migrations) == profitable
    if profitable:
        txn = engine.scheduler.migrations[handle]
        assert not txn.failed and txn.frontier == 10
