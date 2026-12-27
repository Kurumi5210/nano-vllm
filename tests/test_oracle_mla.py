"""Layer-level numerical, indexing and communication checks against dense MLA."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from math import ceil, sqrt
from random import Random

import pytest
import torch
from torch import Tensor

from nano_dycp.backends.cpu.attention import CpuMlaAttentionBackend
from nano_dycp.backends.cpu.comm_inproc import InProcessComm
from nano_dycp.backends.protocols import CommBackend
from nano_dycp.core.collective import BuddyGroupRegistry, CollectiveOp, CollectiveSchedule
from nano_dycp.core.types import (
    DeviceFeedback,
    LogicalQueryPlan,
    ModelSpec,
    MoeMode,
    Placement,
    QKVProjection,
    RankPlan,
    RequestKey,
    Team,
    block_owner_and_col,
    local_visible_kv_len,
)
from nano_dycp.model.deepseek_mla import TinyDeepSeekAdapter, project_value
from nano_dycp.model.dense_oracle import DenseOracle


@pytest.mark.parametrize("size", [4, 128])
@pytest.mark.parametrize("team", [(3,), (2, 3), (0, 1, 2, 3)])
def test_local_visibility_and_physical_mapping(size: int, team: Team) -> None:
    width = len(team)
    period = width * size
    rng = Random(42)
    tables = [rng.sample(range(100), 5) for _ in team]
    for m in (0, 1, size - 1, size, size + 1, period - 1, period, period + 1, 4 * period + 2):
        counts = [0] * width
        physical = set()
        for p in range(m):
            owner, col = block_owner_and_col(p // size, team, size)
            r = team.index(owner)
            assert r == (p // size) % width
            assert col * size + p % size == counts[r]
            physical.add((owner, tables[r][col], p % size))
            counts[r] += 1
        assert [local_visible_kv_len(m, width, size, r) for r in range(width)] == counts
        assert len(physical) == sum(counts) == m


@dataclass(frozen=True)
class _Window:
    query: LogicalQueryPlan
    qkv: QKVProjection  # Dense prefix followed by the verification window.


def _window(
    model: TinyDeepSeekAdapter, index: int, team: Team, length: int, queries: int
) -> _Window:
    ids = (torch.arange(length) * 13 + index) % model.spec().vocab_size
    query = LogicalQueryPlan(
        RequestKey(index, 1, 0, 7),
        Placement(0, team[-1], team),
        tuple(ids[-queries:].tolist()),
        length - queries,
        length,
    )
    return _Window(query, model.project_qkv(0, model.embed(ids), torch.arange(length)))


def _execute(
    windows: list[_Window],
    world_size: int,
    spec: ModelSpec,
    project: Callable[[Tensor], Tensor],
    pre_w_uv: bool,
    poison: float = torch.nan,
) -> tuple[list[Tensor], int]:
    """Seed a shuffled per-rank block table directly from the dense prefix."""
    registry = BuddyGroupRegistry(world_size)
    controller = InProcessComm(registry)
    attention = CpuMlaAttentionBackend(spec, pre_w_uv)
    dim = spec.v_head_dim if pre_w_uv else spec.kv_lora_rank
    ops = []
    for gid, group in enumerate(registry.groups):
        n = sum(w.query.q_len for w in windows if w.query.placement.target_team == group)
        if len(group) > 1 and n:
            shape = (n, spec.num_heads, dim + 1)
            ops.append(CollectiveOp(7, 0, 0, gid, 0, "all_gather_into", None, shape, "float32"))

    def rank_program(rank: int, comm: CommBackend) -> Tensor:
        local = [w for w in windows if rank in w.query.placement.target_team]
        size = spec.block_size
        capacity = sum(ceil(w.query.reserved_kv_frontier / size) for w in local) + 3
        pages = Random(rank + 3).sample(range(capacity), capacity)
        regions = {
            (0, region.component): torch.full((capacity, *region.block_shape), poison)
            for region in attention.kv_layout(spec)
            if region.layer == 0
        }
        tables = []
        for w in local:
            team = w.query.placement.target_team
            table = []
            for block in range(ceil(w.query.reserved_kv_frontier / size)):
                if team[block % len(team)] != rank:
                    continue
                page = pages.pop()
                table.append(page)
                start = block * size
                length = min(size, w.query.committed_kv_frontier - start)
                if length > 0:
                    for name, kv in (("k_nope", w.qkv.k_nope), ("k_pe", w.qkv.k_pe)):
                        regions[0, name][page, :length] = kv[start : start + length]
            tables.append(tuple(table))
        plan = RankPlan(
            rank, world_size, tuple(w.query for w in local), tuple(tables), pre_w_uv=pre_w_uv
        )
        prepared = attention.prepare(plan, None, 0)

        def tail(component: str) -> Tensor:
            return torch.cat([getattr(w.qkv, component)[-w.query.q_len :] for w in local])

        attention.write_kv(prepared, regions, tail("k_nope"), tail("k_pe"), 0)
        z, lse = attention.local_attention(prepared, regions, tail("q_nope"), tail("q_pe"), 0)
        empty = prepared.local_kv_lens == 0
        assert (z[empty] == 0).all() and lse[empty].isneginf().all()
        merged = attention.merge(prepared, project(z) if pre_w_uv else z, lse, comm, 0)
        return merged if pre_w_uv else project(merged)

    results = controller.run(CollectiveSchedule(tuple(ops)), rank_program)
    return results, controller.bytes_transferred_by_op["all_gather_into"]


@pytest.mark.parametrize("world_size", [1, 2, 4])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("poison", [torch.nan, 1e30])
def test_interleaved_virtual_1q(world_size: int, dtype: torch.dtype, poison: float) -> None:
    model = TinyDeepSeekAdapter()
    model.load_weights(42, 0, 1)
    oracle = DenseOracle(seed=42, dtype=dtype)
    all_ranks = tuple(range(world_size))
    # The same CP group occurs on both sides of a singleton. Include a window
    # whose initial rows have no KV at all on three members of the full group.
    cases = [((0,), 7, 1), (all_ranks, 3, 2), ((0,), 5, 3), (all_ranks, 19, 4)]
    if world_size == 4:
        cases[2:2] = [((0, 1), 9, 3), ((3,), 4, 1), ((2, 3), 6, 2)]
    windows = [_window(model, i, *case) for i, case in enumerate(cases)]
    padding = _window(model, len(cases), all_ranks, 1, 1)
    windows.append(replace(padding, query=replace(padding.query, is_padding=True)))
    reference = []
    for i, (_, length, q) in enumerate(cases):
        ids = (torch.arange(length) * 13 + i) % model.spec().vocab_size
        reference.append(oracle.attention(0, oracle.embed(ids))[-q:])
    reference.append(torch.zeros_like(reference[0]))
    spec = model.spec()

    def run(pre: bool) -> tuple[list[Tensor], int]:
        return _execute(windows, world_size, spec, lambda z: model.project_value(0, z), pre, poison)

    pre, pre_bytes = run(True)
    post, post_bytes = run(False)
    for rank, (a, b) in enumerate(zip(pre, post, strict=True)):
        expected = torch.cat(
            [
                x
                for w, x in zip(windows, reference, strict=True)
                if rank in w.query.placement.target_team
            ]
        )
        assert a.shape[0] != spec.num_heads
        assert (a[-1] == 0).all() and (b[-1] == 0).all()
        for actual in (a, b):
            torch.testing.assert_close(actual.to(dtype), expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    edges = sum(len(team) * (len(team) - 1) * q for team, _, q in cases)
    edges += world_size * (world_size - 1)  # one padding row
    assert pre_bytes == edges * spec.num_heads * (spec.v_head_dim + 1) * 4
    assert post_bytes == edges * spec.num_heads * (spec.kv_lora_rank + 1) * 4


def test_production_dimensions_payload_and_dense_equivalence() -> None:
    spec = ModelSpec(
        num_layers=1,
        hidden_size=2048,
        num_heads=16,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        block_size=128,
    )
    team, length = (0, 1, 2, 3), 513
    generator = torch.Generator().manual_seed(2)

    def normal(*shape: int) -> Tensor:
        return torch.randn(*shape, generator=generator)

    c, pe = normal(length, 512), normal(length, 64)
    uk, uv = normal(16, 512, 128) / sqrt(512), normal(16, 512, 128) / sqrt(512)
    q, rope = normal(16, 128), normal(16, 64)
    absorbed = torch.einsum("hd,hkd->hk", q, uk)
    qkv = QKVProjection(absorbed[None], rope[None], c, pe)
    query = LogicalQueryPlan(
        RequestKey(0, 1, 0, 7), Placement(0, 3, team), (1,), length - 1, length
    )
    keys = c.double() @ uk.double()
    values = c.double() @ uv.double()
    scores = torch.einsum("hd,htd->ht", q.double(), keys) + rope.double() @ pe.double().T
    weights = (scores / sqrt(128 + 64)).softmax(dim=-1)
    expected = torch.einsum("ht,htd->hd", weights, values)
    traffic = []
    for pre in (False, True):
        outputs, count = _execute(
            [_Window(query, qkv)], 4, spec, lambda z: project_value(z, uv), pre
        )
        for out in outputs:
            torch.testing.assert_close(out[0].double(), expected, atol=1e-5, rtol=1e-5)
        traffic.append(count)
    assert traffic == [4 * 3 * 16 * width * 4 for width in (513, 129)]
    assert traffic[0] / traffic[1] == 513 / 129


def run_boundary_window(future_token: int) -> Tensor:
    """Keep both queries fixed and mutate only KV at position B."""
    model = TinyDeepSeekAdapter()
    model.load_weights(0, 0, 1)
    w = _window(model, 0, (0, 1), 5, 2)
    future = model.project_qkv(0, model.embed(torch.tensor([future_token])), torch.tensor([4]))
    w.qkv.k_nope[-1] = future.k_nope[0]
    w.qkv.k_pe[-1] = future.k_pe[0]
    outputs, _ = _execute([w], 2, model.spec(), lambda z: model.project_value(0, z), True)
    return outputs[0]


def test_real_query_cannot_be_empty() -> None:
    backend = CpuMlaAttentionBackend(ModelSpec())
    query = LogicalQueryPlan(RequestKey(1, 1, 0, 1), Placement(0, 0, (0, 1)), (4,), 0, 1)
    comm = InProcessComm(BuddyGroupRegistry(2))
    op = CollectiveOp(1, 0, 0, 2, 0, "all_gather_into", None, (1, 4, 9), "float32")

    def run(rank: int, endpoint: CommBackend) -> Tensor:
        plan = RankPlan(rank, 2, (query,), ((0,),))
        prepared = backend.prepare(plan, None, 0)
        prepared.local_kv_lens.zero_()
        return backend.merge(
            prepared, torch.full((1, 4, 8), torch.nan), torch.zeros(1, 4), endpoint, 0
        )

    with pytest.raises(AssertionError, match="real query"):
        comm.run(CollectiveSchedule((op,)), run)


def test_feedback_remaps_position_owner_and_visibility_together() -> None:
    key = RequestKey(1, 1, 2, 10)
    query = LogicalQueryPlan(
        key._replace(prev_tick=11),
        Placement(2, 3, (2, 3)),
        (7,),
        2,
        8,
        remap_key=key,
    )
    backend = CpuMlaAttentionBackend(ModelSpec())
    plan = RankPlan(3, 4, (query,), ((7,),))
    step = backend.prepare(plan, DeviceFeedback((key,), (1,)), 0)
    assert (step.positions.item(), step.write_slots.item(), step.actual_seq_lengths_kv) == (
        4,
        28,
        [1],
    )
    for wrong in (
        key._replace(request_id=2),
        key._replace(incarnation=2),
        key._replace(placement_epoch=1),
        key._replace(prev_tick=9),
        key._replace(model_role="draft"),
    ):
        stale = backend.prepare(plan, DeviceFeedback((wrong,), (1,)), 0)
        assert (stale.positions.item(), stale.write_slots.item(), stale.actual_seq_lengths_kv) == (
            2,
            -1,
            [0],
        )


def _tie_gates(model: DenseOracle | TinyDeepSeekAdapter) -> None:
    for layer in model.weights.layers[1:]:
        assert layer.router is not None
        layer.router.zero_()


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("pre_w_uv", [False, True])
def test_three_layers_home_only_and_replicated_ep(tied: bool, pre_w_uv: bool) -> None:
    from nano_dycp.engine.engine import DomainEngine
    from nano_dycp.scheduler.interface import RequestSpec

    seed = 123
    oracle = DenseOracle(seed=seed)
    if tied:
        _tie_gates(oracle)
    # The new KV for position 9 belongs to rank 2. Missing the broadcast from
    # home 3 after the first MoE would change rank 2's layer-2 key and value.
    prompt = (11, 13, 1, 3, 19, 27, 2, 25, 8)
    hidden, logits = oracle.forward(prompt)
    token = int(logits[-1].argmax())
    expected_hidden, expected_logits = oracle.forward((*prompt, token))
    outputs = []
    modes: tuple[MoeMode, ...] = ("replicated", "home_only")
    for mode in modes:
        engine = DomainEngine(world_size=4, seed=seed, pre_w_uv=pre_w_uv)
        models: list[TinyDeepSeekAdapter] = []
        for worker in engine.workers:
            assert isinstance(worker.model, TinyDeepSeekAdapter)
            models.append(worker.model)
            if tied:
                _tie_gates(worker.model)
        engine.submit(RequestSpec(0, prompt, 2, home_rank=3, target_team=(2, 3), moe_mode=mode))
        dp = engine.step()
        assert [p.num_tokens for p in dp.rank_plans] == [0, 0, 0, len(prompt)]
        home = engine.workers[3]
        torch.testing.assert_close(home.hidden.double(), hidden, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(home.logits.double(), logits, rtol=1e-4, atol=1e-4)
        cp = engine.step()
        assert [p.num_tokens for p in cp.rank_plans] == [0, 0, 1, 1]
        broadcasts = [op for op in cp.schedule.ops if op.op_kind == "broadcast_"]
        assert len(broadcasts) == (3 if mode == "home_only" else 1)
        assert all(op.group_src == 1 for op in broadcasts)
        for rank in (2, 3):
            worker = engine.workers[rank]
            torch.testing.assert_close(
                worker.hidden.double(), expected_hidden[-1:], rtol=1e-4, atol=1e-4
            )
            torch.testing.assert_close(
                worker.logits.double(), expected_logits[-1:], rtol=1e-4, atol=1e-4
            )
        outputs.append(home.logits)
        rows = len(prompt) + (1 if mode == "home_only" else 2)
        counts = torch.stack([model.expert_counts[1:] for model in models])
        assert (counts.sum(dim=(0, 2)) == 2 * rows).all()
        if tied:
            # Idle ranks 0 and 1 receive every row. All six other experts get none.
            expected = torch.zeros_like(counts)
            expected[0, :, 0] = expected[1, :, 1] = rows
            assert torch.equal(counts, expected)
    torch.testing.assert_close(*outputs, rtol=1e-4, atol=1e-4)


def test_region_layouts_are_contiguous_and_uniquely_identified() -> None:
    from nano_dycp import DomainEngine
    from nano_dycp.backends.protocols import AttentionBackend, ModelAdapter, StreamEventBackend

    engine = DomainEngine(2, blocks_per_rank=3)
    assert isinstance(engine.comm, CommBackend)
    ids = set()
    for worker in engine.workers:
        assert isinstance(worker.model, ModelAdapter)
        assert isinstance(worker.streams, StreamEventBackend)
        assert isinstance(worker.attention, AttentionBackend)
        assert worker.attention.capabilities().length_mode == "HOST_EXACT"
        for region in worker.kv_regions:
            assert region.storage.is_contiguous()
            assert region.storage.data_ptr() % region.alignment == 0
            assert region.block_count == 3
            assert region.block_stride_bytes == region.storage[0].nbytes
            assert region.storage is worker.regions[region.layer, region.component]
            ids.add(region.region_id)
    assert len(ids) == 2 * 3 * 2
