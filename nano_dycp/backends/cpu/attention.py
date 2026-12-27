"""Virtual-1Q paged MLA and group-local log-sum-exp reductions on CPU."""

from dataclasses import replace
from math import sqrt
from typing import Literal

import torch
from torch import Tensor

from nano_dycp.backends.protocols import CommBackend
from nano_dycp.core.collective import BuddyGroupRegistry
from nano_dycp.core.types import (
    AttentionCapabilities,
    DeviceFeedback,
    KVRegionSpec,
    ModelSpec,
    PreparedStep,
    RankPlan,
    RegionHandles,
    local_visible_kv_len,
    merge_indices,
)

LengthMode = Literal["HOST_EXACT", "HOST_UPPER_BOUND_WITH_DEVICE_MASK"]


class CpuMlaAttentionBackend:
    """A query row always carries its own global position and local causal bound.

    The adapter owns the value projection weights. The worker calls project_value
    before merge for pre_w_uv, or on the merged latent for the baseline.
    """

    def __init__(
        self,
        spec: ModelSpec,
        pre_w_uv: bool = True,
        length_mode: LengthMode = "HOST_EXACT",
    ) -> None:
        if length_mode not in ("HOST_EXACT", "HOST_UPPER_BOUND_WITH_DEVICE_MASK"):
            raise ValueError("unsupported FIA length mode")
        self.length_mode = length_mode
        self.spec = spec
        self.pre_w_uv = pre_w_uv
        self.scale = 1.0 / sqrt(spec.qk_nope_head_dim + spec.qk_rope_head_dim)

    def capabilities(self) -> AttentionCapabilities:
        return AttentionCapabilities(self.length_mode, (self.spec.block_size,))

    def kv_layout(self, model_spec: ModelSpec) -> list[KVRegionSpec]:
        components = (
            ("k_nope", model_spec.kv_lora_rank),
            ("k_pe", model_spec.qk_rope_head_dim),
        )
        return [
            KVRegionSpec("target", layer, name, model_spec.dtype, (model_spec.block_size, dim))
            for layer in range(model_spec.num_layers)
            for name, dim in components
        ]

    def _advances(self, plan: RankPlan, feedback: DeviceFeedback | None) -> Tensor:
        """Gather accepted+1 by exact previous-step key, including on CP peers."""
        if feedback is None or not any(q.remap_key for q in plan.queries):
            return torch.zeros(len(plan.queries), dtype=torch.long)

        indices = {key: i for i, key in enumerate(feedback.keys)}
        # Validate both links. An old key copied into a new incarnation's
        # logical plan must not match even if that old feedback is present.
        remap = [
            indices.get(q.remap_key, -1)
            if q.remap_key is not None
            and q.remap_key == q.key._replace(prev_tick=q.key.prev_tick - 1)
            and q.placement.epoch == q.key.placement_epoch
            else -1
            for q in plan.queries
        ]
        if self.length_mode == "HOST_UPPER_BOUND_WITH_DEVICE_MASK" and (
            feedback.accepted_counts_device is not None
        ):
            counts = feedback.accepted_counts_device.reshape(-1).long()
        else:
            if feedback.d2h_event is not None and not feedback.d2h_event.query():
                raise RuntimeError("accepted-count D2H copy has not completed")
            counts = torch.tensor(feedback.accepted_counts_host, dtype=torch.long)
        if counts.numel() != len(feedback.keys):
            raise ValueError("expected one accepted count per feedback key")
        # -1 selects a zero delta for unmatched queries.
        return torch.cat((counts + 1, counts.new_zeros(1)))[remap]

    def prepare(
        self,
        rank_plan: RankPlan,
        prev_feedback: DeviceFeedback | None,
        slot_id: int,
    ) -> PreparedStep:
        """Recompute ownership, slot and visibility together after a remap."""
        advances = self._advances(rank_plan, prev_feedback)
        size = self.spec.block_size
        registry = BuddyGroupRegistry(rank_plan.world_size)
        masked = self.length_mode == "HOST_UPPER_BOUND_WITH_DEVICE_MASK"
        tokens: list[int] = []
        bases: list[int] = []
        query_ids: list[int] = []
        team_widths: list[int] = []
        local_ranks: list[int] = []
        upper_lengths: list[int] = []
        padding: list[bool] = []
        width = max(map(len, rank_plan.block_tables), default=0)
        rows: list[tuple[int, ...]] = []
        plans = zip(rank_plan.queries, rank_plan.block_tables, strict=True)
        for i, (query, table) in enumerate(plans):
            team = query.placement.target_team
            local_rank = team.index(rank_plan.rank)
            padded_table = table + (-1,) * (width - len(table))
            optimistic_start = query.reserved_kv_frontier - query.q_len
            for offset, token in enumerate(query.token_ids):
                tokens.append(token)
                bases.append(query.committed_kv_frontier + offset)
                query_ids.append(i)
                team_widths.append(len(team))
                local_ranks.append(local_rank)
                rows.append(padded_table)
                padding.append(query.is_padding)
                if masked:
                    upper_visible = 0 if query.is_padding else optimistic_start + offset + 1
                    upper = local_visible_kv_len(upper_visible, len(team), size, local_rank)
                    if upper > size * len(table):
                        raise ValueError("optimistic length exceeds the reserved block table")
                    upper_lengths.append(upper)

        limits = torch.tensor(
            [
                q.reserved_kv_frontier - q.committed_kv_frontier - q.q_len
                if not q.is_padding
                else 0
                for q in rank_plan.queries
            ],
            dtype=torch.long,
        )
        if ((advances < 0) | (advances > limits)).any():
            raise ValueError("query exceeds reserved KV frontier")

        # All address and mask calculations use the same corrected position.
        # Upper-bound mode never materializes device counts as a host list.
        is_padding = torch.tensor(padding, dtype=torch.bool)
        positions = torch.tensor(bases, dtype=torch.long) + advances[query_ids]
        positions.masked_fill_(is_padding, 0)
        widths = torch.tensor(team_widths, dtype=torch.long)
        ranks = torch.tensor(local_ranks, dtype=torch.long)
        visible = (positions + 1).masked_fill_(is_padding, 0)
        period = widths * size
        lengths = (visible // period) * size + (visible % period - ranks * size).clamp(0, size)
        tables = torch.tensor(rows, dtype=torch.long).reshape(len(tokens), width)
        if (lengths > (tables >= 0).sum(1) * size).any():
            raise ValueError("rank block table shorter than visible KV")
        # Full-hit replay still reads the final KV and computes logits. Its
        # page may be shared or in a background PUT, so never write it.
        read_only = torch.tensor([q.read_only_kv for q in rank_plan.queries], dtype=torch.bool)
        blocks = positions // size
        owned = (blocks % widths == ranks) & ~is_padding & ~read_only[query_ids]
        columns = blocks[owned] // widths[owned]
        slots = torch.full_like(positions, -1)
        slots[owned] = tables[owned, columns] * size + positions[owned] % size

        indices = merge_indices(rank_plan.queries, registry)
        if rank_plan.per_group_merge_indices and rank_plan.per_group_merge_indices != indices:
            raise ValueError("merge indices disagree with query rows")
        if indices and not rank_plan.per_group_merge_indices:
            rank_plan = replace(rank_plan, per_group_merge_indices=indices)
        return PreparedStep(
            rank_plan=rank_plan,
            slot_id=slot_id,
            token_ids=torch.tensor(tokens, dtype=torch.long),
            positions=positions,
            local_kv_lens=lengths,
            write_slots=slots,
            block_tables=tables,
            is_padding=is_padding,
            host_lengths=tuple(upper_lengths if masked else lengths.tolist()),
            device_mask=torch.arange(max(upper_lengths, default=0)) < lengths[:, None]
            if masked
            else None,
        )

    def write_kv(
        self,
        prepared: PreparedStep,
        kv_regions: RegionHandles,
        k_nope: Tensor,
        k_pe: Tensor,
        layer_id: int,
    ) -> None:
        owned = prepared.write_slots >= 0
        slots = prepared.write_slots[owned]
        for name, values in (("k_nope", k_nope), ("k_pe", k_pe)):
            storage = kv_regions[layer_id, name].flatten(0, 1)
            storage.index_copy_(0, slots, values[owned])

    def local_attention(
        self,
        prepared: PreparedStep,
        kv_regions: RegionHandles,
        q_nope: Tensor,
        q_pe: Tensor,
        layer_id: int,
    ) -> tuple[Tensor, Tensor]:
        """Read only the local prefix of each virtual query, even in its tail page."""
        cache = kv_regions[layer_id, "k_nope"].flatten(0, 1)
        rope = kv_regions[layer_id, "k_pe"].flatten(0, 1)
        size = self.spec.block_size
        # Empty shards are already clean before the adapter's projection.
        latent = torch.zeros_like(q_nope)
        lse = q_nope.new_full(q_nope.shape[:2], -torch.inf, dtype=torch.float32)
        for i, length in enumerate(prepared.actual_seq_lengths_kv):
            if length == 0:
                continue
            offsets = torch.arange(length, device=prepared.block_tables.device)
            if prepared.device_mask is not None:
                # Filter before the gather so even NaNs left in rejected
                # slots cannot contaminate a zero-weight value reduction.
                offsets = offsets[prepared.device_mask[i, :length]]
                if offsets.numel() == 0:
                    continue
            pages = prepared.block_tables[i].index_select(0, offsets // size)
            slots = pages * size + offsets % size
            c = cache.index_select(0, slots)
            pe = rope.index_select(0, slots)
            scores = (q_nope[i] @ c.T + q_pe[i] @ pe.T) * self.scale
            lse[i] = scores.logsumexp(dim=-1)
            latent[i] = scores.softmax(dim=-1) @ c
        return latent, lse

    def _gather_buffer(self, prepared: PreparedStep, gid: int, count: int, pack: Tensor) -> Tensor:
        """Allocate collective scratch inside the communication session."""
        return pack.new_empty((count, *pack.shape))

    def merge(
        self,
        prepared: PreparedStep,
        local_out: Tensor,
        local_lse: Tensor,
        comm: CommBackend,
        layer_id: int,
    ) -> Tensor:
        plan = prepared.rank_plan
        registry = BuddyGroupRegistry(plan.world_size)
        dim = self.spec.v_head_dim if self.pre_w_uv else self.spec.kv_lora_rank
        if local_out.shape != (*local_lse.shape, dim):
            raise ValueError("projection width does not match the scheduled MLA mode")
        empty = prepared.local_kv_lens == 0
        result = local_out.masked_fill(empty[:, None, None], 0)
        lse = local_lse.masked_fill(empty[:, None], -torch.inf)
        valid = lse.isfinite()
        for gid, indices in plan.per_group_merge_indices:
            # Only communicate this team's T_g query rows, preserving their order.
            idx = torch.tensor(indices, dtype=torch.long)
            pack = torch.cat((result[idx], lse[idx, :, None]), dim=-1)
            count = len(registry.groups[gid])
            with comm.session(gid, prepared.slot_id):
                gathered = self._gather_buffer(prepared, gid, count, pack)
                comm.all_gather_into(gid, gathered.flatten(0, 1), pack).wait()
                shard_lse = gathered[..., -1]
                maximum = shard_lse.amax(dim=0)
                valid[idx] = maximum.isfinite()
                # All-empty padding has numerator 0. Use a finite shift and
                # denominator 1 to avoid both -inf - -inf and division by 0.
                missing = maximum.isneginf()
                weights = (shard_lse - maximum.masked_fill(missing, 0)).exp()
                total = weights.sum(dim=0).masked_fill(missing, 1)
                weighted = gathered[..., :-1] * weights[..., None]
                result[idx] = weighted.sum(dim=0) / total[..., None]
        assert (valid | prepared.is_padding[:, None]).all(), "real query has no valid KV shard"
        return result
