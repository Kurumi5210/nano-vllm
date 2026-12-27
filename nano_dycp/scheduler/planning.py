"""Derive each rank's row order and the matching global communication program."""

from collections import Counter

from nano_dycp.core.collective import BuddyGroupRegistry, CollectiveOp, CollectiveSchedule
from nano_dycp.core.types import (
    LogicalQueryPlan,
    ModelSpec,
    PeerCopyCmd,
    RankPlan,
    StepPlan,
    home_groups,
    merge_indices,
)
from nano_dycp.memory.page_manager import DomainPageManager


def _schedule(
    tick: int,
    queries: tuple[LogicalQueryPlan, ...],
    registry: BuddyGroupRegistry,
    spec: ModelSpec,
    pre_w_uv: bool,
    ep_capacity: int,
    max_draft: int,
) -> CollectiveSchedule:
    if not queries:
        return CollectiveSchedule()

    world = registry.group_id_for_team(range(registry.world_size))
    width = spec.v_head_dim if pre_w_uv else spec.kv_lora_rank
    counts: Counter[int] = Counter()
    for q in queries:
        if len(q.placement.target_team) > 1:
            counts[registry.group_id_for_team(q.placement.target_team)] += q.q_len
    ops = []
    for layer in range(spec.num_layers):
        # Give merge, dispatch/combine and home broadcasts separate phases.
        # The global key sorts phase before layer and group before ordinal.
        phase = 3 * layer
        for gid, rows in sorted(counts.items()):
            ops.append(
                CollectiveOp(
                    tick,
                    phase,
                    layer,
                    gid,
                    0,
                    "all_gather_into",
                    None,
                    (rows, spec.num_heads, width + 1),
                    spec.dtype,
                )
            )
        if layer == 0:
            continue
        for ordinal, dim in enumerate((spec.hidden_size + 1, spec.hidden_size)):
            shape = (registry.world_size * ep_capacity, dim)
            ops.append(
                CollectiveOp(
                    tick, phase + 1, layer, world, ordinal, "all_to_all_v", None, shape, spec.dtype
                )
            )
        for (gid, src), indices in home_groups(queries, registry, sampling=False).items():
            rows = sum(queries[i].q_len for i in indices)
            ops.append(
                CollectiveOp(
                    tick,
                    phase + 2,
                    layer,
                    gid,
                    src,
                    "broadcast_",
                    src,
                    (rows, spec.hidden_size),
                    spec.dtype,
                )
            )

    for (gid, src), indices in home_groups(queries, registry, sampling=True).items():
        ops.append(
            CollectiveOp(
                tick,
                3 * spec.num_layers,
                spec.num_layers,
                gid,
                src,
                "broadcast_",
                src,
                (len(indices), max_draft + 1),
                "int64",
            )
        )
    return CollectiveSchedule(tuple(ops))


def build_plan(
    tick: int,
    queries: tuple[LogicalQueryPlan, ...],
    copies: tuple[PeerCopyCmd, ...],
    pages: DomainPageManager,
    spec: ModelSpec,
    pre_w_uv: bool,
) -> StepPlan:
    registry = pages.registry
    local_queries = [
        tuple(q for q in queries if rank in q.placement.target_team)
        for rank in range(registry.world_size)
    ]
    # Worst case per destination, even when all top-k assignments hit one rank.
    capacity = spec.top_k * max(
        sum(
            q.q_len
            for q in local
            if q.placement.moe_mode == "replicated" or rank == q.placement.home_rank
        )
        for rank, local in enumerate(local_queries)
    )
    k = max((q.draft_width for q in queries), default=0)
    ranks = []
    for rank, local in enumerate(local_queries):
        ranks.append(
            RankPlan(
                rank=rank,
                world_size=registry.world_size,
                queries=local,
                block_tables=tuple(pages.block_table(q.key.handle, rank) for q in local),
                per_group_merge_indices=merge_indices(local, registry),
                transfer_cmds=tuple(c for c in copies if rank == c.dst_rank),
                ep_capacity=capacity,
                max_draft_tokens=k,
                pre_w_uv=pre_w_uv,
            )
        )
    return StepPlan(
        tick, tuple(ranks), _schedule(tick, queries, registry, spec, pre_w_uv, capacity, k)
    )
