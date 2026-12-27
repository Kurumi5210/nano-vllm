"""Run the unmodified domain driver against a deliberately restrictive plugin."""

from dataclasses import replace

import pytest
import torch

from nano_dycp.backends.cpu.sim_ascend import (
    SimAscendAttentionBackend,
    SimAscendRestrictiveBackend,
)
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
    DeviceFeedback,
    LogicalQueryPlan,
    MigrationChannel,
    ModelSpec,
    PeerCopyCmd,
    Placement,
    RankPlan,
    RequestKey,
    TransferPutCmd,
)
from nano_dycp.engine.engine import DomainEngine
from nano_dycp.model.dense_oracle import DenseOracle
from nano_dycp.scheduler.interface import RequestSpec


@pytest.mark.parametrize("zos", [False, True])
@pytest.mark.parametrize("channel", [MigrationChannel.KV_POOL_RELAY, MigrationChannel.P2P_DIRECT])
def test_plugin_domain_promotion_and_reuse(zos: bool, channel: MigrationChannel) -> None:
    backend = SimAscendRestrictiveBackend(delay=3)
    engine = DomainEngine(
        4,
        seed=3,
        backend=backend,
        migration_channel=channel,
        zos_enabled=zos,
        prefix_caching=True,
        write_through_l2=True,
    )
    worker = engine.workers[0]
    assert isinstance(worker.attention, AttentionBackend)
    assert isinstance(worker.streams, StreamEventBackend)
    assert isinstance(worker.model, ModelAdapter)
    assert isinstance(engine.comm, CommBackend)
    assert isinstance(backend.kv_pool, KVPoolBackend)
    assert isinstance(backend.peer_transfer, PeerTransferBackend)
    prompt = tuple(range(17))
    oracle = DenseOracle(seed=3)
    request = RequestSpec(1, prompt, 11, 3, (3,), "home_only", 3)
    first = engine.submit(request)
    for _ in range(20):
        if any(not q.is_prefill for q in engine.step().rank_plans[3].queries):
            break
    else:
        pytest.fail("no DP decode")
    txn = engine.promote(first, (0, 1, 2, 3))
    assert engine.run()[first] == oracle.generate(prompt, 11)
    assert not txn.failed
    assert txn.compute_fence is not None and txn.compute_fence.query()
    assert backend.kv_pool.put_blocks > 0
    if channel == MigrationChannel.P2P_DIRECT:
        assert backend.peer_transfer.peer_copy_blocks > 0
    else:
        assert backend.kv_pool.get_blocks > 0
        assert backend.peer_transfer.peer_copy_blocks == 0
    # A new DP home must retrieve part of the prompt from the global pool.
    gets = backend.kv_pool.get_blocks
    second = engine.submit(replace(request, request_id=2, home_rank=1, target_team=(1,)))
    assert engine.run()[second] == engine.scheduler.outputs[first]
    assert backend.kv_pool.get_blocks > gets
    engine.close()
    assert not backend.kv_pool.regions and not backend.peer_transfer.regions


def test_strict_block_size_alignment_and_distinct_regions() -> None:
    alignment = 2 << 20
    backend = SimAscendRestrictiveBackend(supported_block_sizes=(128,), alignment=alignment)
    with pytest.raises(ValueError, match="block size"):
        backend.attention(0, ModelSpec())
    spec = ModelSpec(block_size=128)
    engine = DomainEngine(2, spec, backend=backend, blocks_per_rank=4, zos_enabled=True)
    regions = [r for w in engine.workers for r in w.kv_regions]
    assert len(regions) == len(backend.kv_pool.regions) == len(backend.peer_transfer.regions)
    assert len({r.storage.data_ptr() for r in regions}) == len(regions)
    for region in regions:
        assert region.storage.data_ptr() % alignment == 0
        assert region.storage.shape[:2] == (4, 128)
    for transport in (backend.kv_pool, backend.peer_transfer):
        with pytest.raises(ValueError, match="alignment"):
            transport.register([replace(regions[0], alignment=64)])
        with pytest.raises(ValueError, match="overlap"):
            transport.register([replace(regions[1], storage=regions[0].storage)])
    prompt = tuple(i % 127 for i in range(129))
    handle = engine.submit(RequestSpec(1, prompt, 4, 1, (0, 1), draft_tokens=2))
    assert engine.run()[handle] == DenseOracle(spec).generate(prompt, 4)


def test_graph_keys_include_collective_program_and_replay_static_buffers() -> None:
    backend = SimAscendRestrictiveBackend()
    engine = DomainEngine(4, backend=backend)
    attention = engine.workers[0].attention
    assert isinstance(attention, SimAscendAttentionBackend)
    for i, team in enumerate(((0, 1), (0, 1, 2, 3), (0, 1))):
        engine.submit(RequestSpec(i, (1, 2, 3), 2, 0, team))
        engine.step()
        plan = engine.step()
        # All three graphs have T=C=1 on rank zero and an identical table shape.
        signature = plan.schedule.signature()
        key = next(k for k in attention.graphs if k.collective_schedule_sig == signature)
        graph = attention.graphs[key]
        address = (
            graph.metadata["positions"].data_ptr(),
            next(iter(graph.scratch.values())).data_ptr(),
        )
        if i == 0:
            old_key, first_address = key, address
        elif i == 1:
            assert replace(old_key, collective_schedule_sig=signature) == key != old_key
            with pytest.raises(ValueError, match="signature"):
                backend.streams(0).replay(attention.graphs[old_key].handle)
        else:
            assert old_key == key and first_address == address


def test_host_exact_demands_explicit_accepted_counts_synchronization() -> None:
    backend = SimAscendRestrictiveBackend()
    attention = backend.attention(0, ModelSpec())
    assert attention.capabilities().length_mode == "HOST_EXACT"
    old = RequestKey(7, 1, 0, 1)
    query = LogicalQueryPlan(
        old._replace(prev_tick=2), Placement(0, 0, (0,)), (1,), 1, 4, remap_key=old
    )
    plan = RankPlan(0, 1, (query,), ((0,),))
    with pytest.raises(RuntimeError, match="D2H"):
        attention.prepare(plan, None, 0)
    feedback = DeviceFeedback((old,), (1,))
    with pytest.raises(RuntimeError, match="D2H"):
        attention.prepare(plan, feedback, 0)
    streams = backend.streams(0)
    unrelated = streams.record(streams.stream("compute"))
    streams.synchronize(unrelated)
    with pytest.raises(RuntimeError, match="D2H"):
        attention.prepare(plan, replace(feedback, d2h_event=unrelated), 0)
    host = torch.zeros(1, dtype=torch.long)
    event = streams.copy_(host, torch.ones_like(host), streams.stream("copy"))
    feedback = replace(feedback, d2h_event=event)
    assert not event.query() and host.item() == 0
    with pytest.raises(RuntimeError, match="D2H"):
        attention.prepare(plan, feedback, 0)
    streams.advance(streams.delay)
    assert event.query() and host.item() == 1
    with pytest.raises(RuntimeError, match="D2H"):
        attention.prepare(plan, feedback, 0)
    streams.synchronize(event)
    assert attention.prepare(plan, feedback, 0).actual_seq_lengths_kv == [4]
    with pytest.raises(RuntimeError, match="do not match"):
        attention.prepare(plan, replace(feedback, accepted_counts_device=torch.tensor([0])), 0)


def test_delayed_compute_fence_blocks_both_transfer_channels() -> None:
    backend = SimAscendRestrictiveBackend()
    engine = DomainEngine(2, backend=backend)
    worker = engine.workers[0]
    engine.submit(RequestSpec(0, (1, 2, 3, 4), 1))
    plan = engine.scheduler.advance()
    rank = plan.rank_plans[0]
    step = worker.attention.prepare(rank, None, 0)
    worker.attention.write_kv(step, worker.regions, torch.zeros(4, 32), torch.zeros(4, 4), 0)
    with pytest.raises(RuntimeError, match="metadata still in use"):
        worker.attention.prepare(rank, None, 0)
    key = rank.queries[0].key
    size = sum(r.block_stride_bytes for r in worker.kv_regions)
    put = TransferPutCmd(key, "test", 0, 0, 1, size)
    copy = PeerCopyCmd(key, 0, 0, 1, 1, 0, 1, size)
    with pytest.raises(RuntimeError, match="compute fence"):
        backend.peer_transfer.submit_peer_copy(copy)
    with pytest.raises(RuntimeError, match="compute fence"):
        backend.kv_pool.submit_put(put)
    streams = backend.streams(0)
    streams.synchronize(streams.writes[0])
    backend.peer_transfer.submit_peer_copy(copy)
    backend.kv_pool.submit_put(put)
    with pytest.raises(RuntimeError, match="cannot overwrite"):
        worker.attention.prepare(rank, None, 0)
    destination_query = replace(rank.queries[0], placement=Placement(0, 1, (1,)))
    destination = RankPlan(1, 2, (destination_query,), ((0,),))
    with pytest.raises(RuntimeError, match="cannot consume"):
        engine.workers[1].attention.prepare(destination, None, 0)
    for transfer in (backend.peer_transfer, backend.kv_pool):
        assert not transfer.poll()
        transfer.drain()
        assert transfer.poll()[0].actual_bytes == size
    assert engine.workers[1].attention.prepare(destination, None, 0).write_slots.tolist() == list(
        range(4)
    )


def test_scratch_reuse_waits_for_last_consumer() -> None:
    backend = SimAscendRestrictiveBackend()
    comm = backend.comm(BuddyGroupRegistry(1))
    streams = backend.streams(0)
    empty = CollectiveSchedule()

    def consume(rank: int, endpoint: CommBackend) -> None:
        with endpoint.session(0, 0) as session:
            # A later external consumer can outlive the built-in merge.
            for _ in range(4):
                last = streams.record(streams.stream("io"))
            session.retain_until(last)

    comm.run(empty, consume)
    with pytest.raises(AssertionError, match="scratch still in use"):
        comm.run(empty, consume)
    streams.advance(4 * streams.delay)
    comm.run(empty, consume)
    streams.advance(4 * streams.delay)
    comm.close()


def test_split_forward_defers_sample_and_host_counts_until_next_tick() -> None:
    backend = SimAscendRestrictiveBackend(delay=4)
    engine = DomainEngine(2, backend=backend, zos_enabled=True)
    engine.submit(RequestSpec(1, (1, 2, 92), 8, 1, (1,), draft_tokens=3))
    engine.step()
    home = engine.workers[1]
    old = home.feedback
    assert old is not None and old.d2h_event is not None
    assert not home.sample_end_evt.query() and not old.d2h_event.query()
    assert old.accepted_counts_host == () and old.accepted_counts_device is not None
    assert engine.prev_step_state is not None
    assert engine.scheduler.snapshot().requests[0].committed_kv_frontier == 0
    engine.step()
    assert backend.streams(1).synchronized(old.d2h_event)
    assert engine.scheduler.snapshot().requests[0].committed_kv_frontier == 3
    engine.close()
    assert engine.prev_step_state is None and home.feedback is None
    assert all(b.recyclable for pool in engine.scheduler.pages.pools for b in pool.blocks)
    assert not backend.kv_pool.regions and not backend.peer_transfer.regions
