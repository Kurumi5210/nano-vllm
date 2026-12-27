"""Real Buddy ranks, shared KV, execution acknowledgements and cohort teardown."""

import os
import pickle
import signal
import time
from collections.abc import Iterator
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from threading import Timer
from typing import Literal

import pytest
import torch

from nano_dycp import MigrationChannel, RequestHandle, RequestSpec
from nano_dycp.backends.cpu import comm_gloo
from nano_dycp.backends.cpu.comm_gloo import MultiProcessDomainEngine
from nano_dycp.backends.cpu.kv_pool_shm import LocalShmKVPool
from nano_dycp.backends.cpu.peer_transfer import ShmPeerTransfer
from nano_dycp.memory.migration import MigrationState
from nano_dycp.model.dense_oracle import DenseOracle

WORLD = (0, 1, 2, 3)
SHM = Path("/dev/shm")


@pytest.mark.parametrize(
    "world_size,backend,zos",
    [
        (4, "python", False),
        (4, "python", True),
        (4, "cpp", False),
        (4, "cpp", True),
        pytest.param(8, "cpp", True, id="w8-smoke"),
    ],
)
def test_mixed_buddy_teams(
    world_size: int, backend: Literal["python", "cpp"], zos: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # At W=4 the first verify accepts 0, 1, 2 and 2 drafts, respectively.
    # W=8 fills every shard of each team before the first decode.
    if world_size == 4:
        specs = (
            RequestSpec(0, (1, 2, 0), 8, 2, (2,), "replicated", 2),
            RequestSpec(1, (1, 2, 1), 8, 3, (2, 3), "home_only", 2),
            RequestSpec(2, (1, 5, 97), 8, 0, (0, 1), "replicated", 2),
            RequestSpec(3, (1, 2, 92), 8, 3, WORLD, "home_only", 2),
        )
    else:
        specs = (
            RequestSpec(0, (1, 2, 0), 5, 2, (2,), "replicated", 2),
            RequestSpec(1, tuple(range(9)), 5, 1, (0, 1), "home_only", 2),
            RequestSpec(2, tuple(range(11, 28)), 5, 7, (4, 5, 6, 7), "home_only", 2),
            RequestSpec(3, tuple(range(33)), 5, 6, tuple(range(8)), "replicated", 2),
        )
    oracle = DenseOracle(seed=3)
    with MultiProcessDomainEngine(
        world_size, seed=3, scheduler_backend=backend, zos_enabled=zos, pre_w_uv=True
    ) as engine:
        workers = tuple(engine.processes)
        assert len({w.pid for w in workers if w.is_alive()}) == world_size
        assert not (SHM / engine.ring.name.lstrip("/")).exists()
        expected = {
            engine.submit(s): oracle.generate(s.prompt_token_ids, s.max_new_tokens) for s in specs
        }

        def forbidden(*args: object, **kwargs: object) -> None:
            pytest.fail("dispatch serialized the plan again")

        # Bootstrap can transfer descriptors using spawn. From here on the
        # pipes and ring must only carry owned, binary frames.
        monkeypatch.setattr(pickle, "dumps", forbidden)
        monkeypatch.setattr(ForkingPickler, "dumps", forbidden)
        if backend == "cpp":
            monkeypatch.setattr(comm_gloo, "pack_step_plan", forbidden)
        mixed = False
        first: dict[int, int] = {}
        remapped = set()
        for _ in range(20):
            if not engine.scheduler.has_pending and engine.prev_step_state is None:
                break
            plan = engine.step()
            assert all(engine.ring.completion(r) == plan.tick for r in range(world_size))
            assert all(r.pre_w_uv for r in plan.rank_plans)
            queries = {q.key: q for rank in plan.rank_plans for q in rank.queries}
            completions = engine.last_events.completions
            assert len(completions) == len(queries)
            assert {c.key for c in completions} == queries.keys()
            for c in completions:
                q = queries[c.key]
                assert c.rank == q.placement.home_rank
                if not q.is_prefill:
                    first.setdefault(q.key.request_id, c.accepted_count)
                if q.remap_key is not None:
                    remapped.add(q.key.handle)
            if {q.placement.target_team for q in queries.values()} == {
                s.target_team for s in specs
            }:
                mixed = True
                if world_size == 4:
                    gid = engine.scheduler.registry.group_id_for_team((2, 3))
                    assert any(
                        op.op_kind == "broadcast_" and op.group_id == gid and op.group_src == 1
                        for op in plan.schedule.ops
                    )
        else:
            pytest.fail("decode or ZOS flush stalled")
        assert mixed
        assert remapped == (expected.keys() if zos else set())
        if world_size == 4:
            assert first == {0: 0, 1: 1, 2: 2, 3: 2}
        assert engine.scheduler.outputs == expected
        assert not engine.scheduler.snapshot().pages.leases
    assert all(w.exitcode == 0 for w in workers)
    assert not list(SHM.glob("nano_dycp*"))


def test_sigkill_during_decode_aborts_and_reaps_cohort() -> None:
    with MultiProcessDomainEngine(4) as engine:
        workers = tuple(engine.processes)
        engine.submit(RequestSpec(0, tuple(range(17)), 8, 3, WORLD, "home_only", 2))
        engine.step()
        victim = workers[2]
        assert victim.pid is not None
        # Hold one rank so the other ranks cannot finish their CP gather.
        os.kill(victim.pid, signal.SIGSTOP)
        killer = Timer(0.1, os.kill, args=(victim.pid, signal.SIGKILL))
        start = time.monotonic()
        killer.start()
        try:
            with pytest.raises(RuntimeError):
                engine.step()
        finally:
            killer.join()
        assert engine.aborted
        assert victim.exitcode == -signal.SIGKILL
        assert all(w.exitcode is not None for w in workers)
        assert not engine.scheduler.snapshot().pages.leases
        assert not engine.scheduler.outputs
    assert time.monotonic() - start < 5
    assert not list(SHM.glob("nano_dycp*"))


def test_supervisor_aborts_between_ticks_without_driver_polling() -> None:
    with MultiProcessDomainEngine(2, scheduler_backend="cpp", zos_enabled=True) as engine:
        engine.submit(RequestSpec(9, (1, 2, 3), 4))
        engine.step()
        assert engine.prev_step_state is not None
        engine.processes[0].kill()
        deadline = time.monotonic() + 3
        while not engine.aborted and time.monotonic() < deadline:
            time.sleep(0.01)
        assert engine.ring.aborted
        with pytest.raises(RuntimeError, match="aborted"):
            engine.step()
        assert all(p.exitcode is not None for p in engine.processes)
        assert not engine.scheduler.snapshot().pages.leases
    assert not list(SHM.glob("nano_dycp*"))


PromotionDomain = tuple[MultiProcessDomainEngine, LocalShmKVPool, ShmPeerTransfer]


@pytest.fixture(scope="module", params=["python", "cpp"])
def promotion_domain(request: pytest.FixtureRequest) -> Iterator[PromotionDomain]:
    # Reuse the Gloo world across disjoint prompts, draining each transaction.
    pool, peer = LocalShmKVPool(), ShmPeerTransfer()
    with MultiProcessDomainEngine(
        4,
        scheduler_backend=request.param,
        zos_enabled=request.param == "cpp",
        prefix_caching=True,
        write_through_l2=True,
        kv_pool=pool,
        peer_transfer=peer,
    ) as engine:
        workers = tuple(engine.processes)
        yield engine, pool, peer
    assert not pool.regions and not peer.regions
    assert all(w.exitcode == 0 for w in workers)
    assert not list(SHM.glob("nano_dycp*"))


def _prefill(engine: MultiProcessDomainEngine, prompt: tuple[int, ...]) -> RequestHandle:
    handle = engine.submit(RequestSpec(prompt[0], prompt, 6, 1, (1,), "home_only", 2))
    for _ in range(20):
        if engine.step().rank_plans[1].queries:
            return handle
    pytest.fail("prefill stalled")


@pytest.mark.parametrize(
    "start,channel,puts,gets,direct",
    [
        (0, MigrationChannel.KV_POOL_RELAY, 4, 3, 0),
        (20, MigrationChannel.P2P_DIRECT, 3, 0, 3),
        (40, MigrationChannel.AUTO, 3, 2, 1),
    ],
)
def test_online_promotion(
    promotion_domain: PromotionDomain,
    start: int,
    channel: MigrationChannel,
    puts: int,
    gets: int,
    direct: int,
) -> None:
    engine, pool, peer = promotion_domain
    pool.reset_counters()
    peer.reset_counters()
    prompt = tuple(range(start, start + 13))
    handle = _prefill(engine, prompt)
    txn = engine.promote(handle, WORLD, channel=channel)
    for _ in range(20):
        engine.step()
        if txn.state == MigrationState.EPOCH_COMMIT:
            break
    else:
        pytest.fail("promotion never reached epoch commit")

    # Three immutable pages are already in L2. AUTO pulls two, keeps one
    # at home, and moves the private tail directly. Check unused bytes too.
    assert txn.frontier == 13 and txn.kept == (1,)
    assert set(txn.destinations) == {0, 2, 3}
    regions = {
        (r.rank, r.layer, r.component): r.storage
        for r in peer.regions.values()
        if r.model_role == "target"
    }
    for index, dst in txn.destinations.items():
        assert dst.rank == index
        src = txn.sources[index]
        for layer in range(engine.scheduler.spec.num_layers):
            for key in ("k_nope", "k_pe"):
                a = regions[src.rank, layer, key][src.block_id]
                b = regions[dst.rank, layer, key][dst.block_id]
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    size = engine.scheduler.io.block_bytes
    assert (pool.bytes_put, pool.bytes_get) == (puts * size, gets * size)
    assert peer.peer_copy_bytes == direct * size
    (resumed,) = engine.step().rank_plans[1].queries
    assert txn.history == list(MigrationState) and not txn.failed
    assert resumed.placement.target_team == WORLD and resumed.placement.epoch == 1
    assert resumed.q_len == 1 and resumed.remap_key is None
    assert engine.run()[handle] == DenseOracle().generate(prompt, 6)
    assert all(b.recyclable for p in engine.scheduler.pages.pools for b in p.blocks)


@pytest.mark.parametrize("fault", ["generation", "short"])
def test_bad_peer_receipt_rolls_back(promotion_domain: PromotionDomain, fault: str) -> None:
    engine, _, peer = promotion_domain
    prompt = tuple(range(60, 73) if fault == "generation" else range(80, 93))
    handle = _prefill(engine, prompt)
    peer.inject_fault(fault)
    txn = engine.promote(handle, WORLD, channel=MigrationChannel.P2P_DIRECT)
    assert engine.run()[handle] == DenseOracle().generate(prompt, 6)
    assert txn.failed and MigrationState.EPOCH_COMMIT not in txn.history
    assert all(b.recyclable for p in engine.scheduler.pages.pools for b in p.blocks)


def test_dp_prefix_is_reused_by_a_cp_team(promotion_domain: PromotionDomain) -> None:
    engine, pool, peer = promotion_domain
    prompt = tuple(range(97, 113))
    engine.submit(RequestSpec(110, prompt, 1, 2, (2,)))
    engine.run()
    pool.reset_counters()
    peer.reset_counters()
    handle = engine.submit(RequestSpec(111, prompt, 5, 3, WORLD, "home_only", 2))
    for _ in range(20):
        plan = engine.step()
        if not plan.empty:
            break
    else:
        pytest.fail("full prefix hit never became runnable")
    for local in plan.rank_plans:
        (query,) = local.queries
        assert query.read_only_kv and not query.is_prefill
        assert query.placement.target_team == WORLD and query.token_ids == prompt[-1:]
    # Rank 2 keeps its immutable local page and the other ranks fetch theirs.
    assert pool.bytes_get == 3 * engine.scheduler.io.block_bytes
    assert peer.peer_copy_blocks == 0
    assert engine.run()[handle] == DenseOracle().generate(prompt, 5)
