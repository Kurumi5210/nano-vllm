"""The single lockstep rank program shared by busy and idle workers."""

from dataclasses import replace

import torch
from torch import Tensor

from nano_dycp.backends.protocols import (
    AttentionBackend,
    CommBackend,
    EventHandle,
    ModelAdapter,
    StreamEventBackend,
)
from nano_dycp.core.collective import BuddyGroupRegistry
from nano_dycp.core.types import (
    Completion,
    DeviceFeedback,
    KVRegion,
    PreparedStep,
    RankPlan,
    RegionHandles,
    StepPlan,
    TensorSpec,
    home_groups,
)

from .speculative import broadcast_samples, clip_verified, logical_rng


class Worker:
    def __init__(
        self,
        rank: int,
        registry: BuddyGroupRegistry,
        model: ModelAdapter,
        attention: AttentionBackend,
        streams: StreamEventBackend,
        comm: CommBackend,
        blocks_per_rank: int,
        *,
        kv_regions: tuple[KVRegion, ...] | None = None,
    ) -> None:
        self.rank = rank
        self.registry = registry
        self.model = model
        self.attention = attention
        self.streams = streams
        self.comm = comm
        if kv_regions is None:
            kv_regions = self._allocate_regions(blocks_per_rank)
        self.kv_regions = kv_regions
        self.regions: RegionHandles = {
            (r.layer, r.component): r.storage for r in self.kv_regions if r.model_role == "target"
        }
        # Draft storage stays on the sampling home across target migrations.
        # Tiny's recurrent layer needs no persistent KV of its own.
        self.draft_regions: RegionHandles = {
            (r.layer, r.component): r.storage for r in self.kv_regions if r.model_role == "draft"
        }
        self.feedback: DeviceFeedback | None = None
        self._counts_host: Tensor | None = None
        self.last_prepared: PreparedStep | None = None
        self._rows: list[range] = []
        self.sample_end_evt: EventHandle
        self.last_broadcasts: dict[tuple[int, int], Tensor] = {}
        self.hidden: Tensor
        self.logits: Tensor

    def _allocate_regions(self, blocks_per_rank: int) -> tuple[KVRegion, ...]:
        # Region generations describe the lifetime of the backing allocation.
        # Individual page generations change independently on each reuse.
        layouts = self.attention.kv_layout(self.model.spec())
        regions = []
        for index, layout in enumerate(layouts):
            spec = TensorSpec((blocks_per_rank, *layout.block_shape), layout.dtype)
            storage = self.streams.allocate(spec)
            regions.append(
                KVRegion(
                    region_id=self.rank * len(layouts) + index,
                    generation=1,
                    model_role=layout.model_role,
                    layer=layout.layer,
                    component=layout.component,
                    dtype=layout.dtype,
                    block_count=blocks_per_rank,
                    block_stride_bytes=storage.stride(0) * storage.element_size(),
                    alignment=layout.alignment,
                    storage=storage,
                    rank=self.rank,
                )
            )
        return tuple(regions)

    def _feed_forward(
        self,
        layer: int,
        plan: RankPlan,
        hidden: Tensor,
        rows: list[range],
    ) -> Tensor:
        # Dense layer 0 runs on every replica. MoE dispatch only includes
        # replicated requests and the current rank's authoritative home rows.
        selected = [
            row
            for q, span in zip(plan.queries, rows, strict=True)
            if layer == 0
            or q.placement.moe_mode == "replicated"
            or q.placement.home_rank == self.rank
            for row in span
        ]
        inputs = hidden[selected]
        routing = replace(self.model.route(layer, inputs), ep_capacity=plan.ep_capacity)
        mode = (
            "home_only"
            if all(q.placement.moe_mode == "home_only" for q in plan.queries)
            else "replicated"
        )
        outputs = self.model.experts(layer, inputs, routing, self.comm, mode)
        hidden[selected] = outputs
        if layer:
            for (gid, src), indices in home_groups(
                plan.queries, self.registry, sampling=False
            ).items():
                group_rows = [row for i in indices for row in rows[i]]
                values = hidden[group_rows]
                self.comm.broadcast_(gid, values, src).wait()
                hidden[group_rows] = values
        return hidden

    def _forward(self, prepared: PreparedStep, rows: list[range]) -> None:
        plan = prepared.rank_plan
        hidden = self.model.embed(prepared.token_ids)
        for layer in range(self.model.spec().num_layers):
            qkv = self.model.project_qkv(layer, hidden, prepared.positions)
            self.attention.write_kv(prepared, self.regions, qkv.k_nope, qkv.k_pe, layer)
            local, lse = self.attention.local_attention(
                prepared,
                self.regions,
                qkv.q_nope,
                qkv.q_pe,
                layer,
            )
            if plan.pre_w_uv:
                local = self.model.project_value(layer, local)
            merged = self.attention.merge(prepared, local, lse, self.comm, layer)
            if not plan.pre_w_uv:
                merged = self.model.project_value(layer, merged)
            hidden = self.model.finish_attention(layer, merged, hidden)
            hidden = self._feed_forward(layer, plan, hidden, rows)
        self.hidden = hidden
        self.logits = self.model.logits(hidden)

    def _sample(self, prepared: PreparedStep, rows: list[range]) -> tuple[Completion, ...]:
        plan = prepared.rank_plan
        emitted: dict[int, tuple[int, ...]] = {}
        counts: dict[int, int] = {}
        # No token is emitted until the final prompt chunk. Every other
        # prefill chunk still returns a completion to commit its KV.
        for i, q in enumerate(plan.queries):
            if q.placement.home_rank != self.rank or q.is_padding:
                continue
            if not q.sample:
                emitted[i], counts[i] = (), 0
                continue
            span = rows[i]
            start = span[-1] if q.is_prefill else span.start
            target = self.logits[None, start : span.stop]
            proposals = torch.tensor([q.spec_tokens], dtype=torch.long)
            # A remapped query retains the old frontier in the logical plan.
            # Seed the draw with the same corrected position used for RoPE.
            if q.rng_seed and q.remap_key is not None:
                q = replace(q, committed_kv_frontier=int(prepared.positions[span.start]))
            result = self.model.verify(target, proposals, logical_rng(q))
            emitted[i], counts[i] = clip_verified(result, q.remaining_tokens, q.eos_token_id)

        self.last_broadcasts = broadcast_samples(plan, self.registry, self.comm, emitted)
        next_drafts: dict[int, tuple[int, ...]] = {}
        # Each recurrent trajectory starts from the last verified hidden
        # state, discarding hidden states after the first rejected proposal.
        for k in range(1, plan.max_draft_tokens + 1):
            batch = []
            for i, tokens in emitted.items():
                q = plan.queries[i]
                if (
                    tokens
                    and q.draft_width == k
                    and tokens[-1] != q.eos_token_id
                    and len(tokens) < q.remaining_tokens
                ):
                    batch.append(i)
            if not batch:
                continue
            last = [
                rows[i][-1] if plan.queries[i].is_prefill else rows[i][counts[i]] for i in batch
            ]
            next_tokens = torch.tensor([emitted[i][-1] for i in batch])
            draft_step = replace(prepared, rank_plan=replace(plan, max_draft_tokens=k))
            drafts = self.model.draft(
                self.hidden[last], next_tokens, draft_step, self.draft_regions
            )
            for i, draft in zip(batch, drafts.token_ids.tolist(), strict=True):
                next_drafts[i] = tuple(draft)
        return tuple(
            Completion(plan.queries[i].key, self.rank, counts[i], tokens, next_drafts.get(i, ()))
            for i, tokens in emitted.items()
        )

    def stage_feedback(
        self, completions: tuple[Completion, ...], *, local_only: bool = False
    ) -> None:
        """Make the home result available on every participating target rank."""
        assert self.last_prepared is not None
        if self._counts_host is not None:
            raise RuntimeError("previous D2H copy has not retired")
        accepted = {(c.key, c.rank): c.accepted_count for c in completions}
        queries = self.last_prepared.rank_plan.queries
        if local_only:
            # A spawned rank sees only its own completions. On CP peers the
            # scheduled [K+1] broadcast already contains the accepted prefix,
            # optional bonus and -1 padding. Matching proposals also handles
            # EOS inside the prefix, where there is no bonus to subtract.
            for group, indices in home_groups(queries, self.registry, sampling=True).items():
                for i, tokens in zip(indices, self.last_broadcasts[group].tolist(), strict=True):
                    q = queries[i]
                    if q.placement.home_rank != self.rank:
                        accepted[q.key, q.placement.home_rank] = sum(
                            a == b for a, b in zip(q.spec_tokens, tokens)
                        )
        keys, values = [], []
        for query in queries:
            if query.is_padding:
                continue
            value = accepted.get((query.key, query.placement.home_rank))
            if value is None:
                raise RuntimeError("missing home completion for staged feedback")
            keys.append(query.key)
            values.append(value)
        if not keys:
            self.feedback = None
            return
        counts = torch.tensor(values, dtype=torch.long)
        copied = None
        if self.attention.capabilities().length_mode == "HOST_EXACT":
            copy = self.streams.stream("copy")
            self.streams.wait(copy, self.sample_end_evt)
            self._counts_host = self.streams.allocate(
                TensorSpec((len(keys),), "int64"), pinned=True
            )
            copied = self.streams.copy_(self._counts_host, counts, copy)
        self.feedback = DeviceFeedback(tuple(keys), (), counts, copied)

    def finish_feedback(self) -> None:
        """Materialize HOST_EXACT counts only after the independent copy fence."""
        if self._counts_host is not None:
            assert self.feedback is not None and self.feedback.d2h_event is not None
            self.streams.synchronize(self.feedback.d2h_event)
            self.feedback = replace(
                self.feedback, accepted_counts_host=tuple(self._counts_host.tolist())
            )
            self._counts_host = None

    @torch.no_grad()
    def forward_tick(self, plan: StepPlan) -> None:
        self.finish_feedback()
        local = plan.rank_plans[self.rank]
        feedback = self.feedback if any(q.remap_key for q in local.queries) else None
        prepared = self.attention.prepare(local, feedback, slot_id=plan.tick % 2)
        rows = []
        offset = 0
        for q in local.queries:
            rows.append(range(offset, offset + q.q_len))
            offset += q.q_len
        self._forward(prepared, rows)
        self.last_prepared = prepared
        self._rows = rows

    @torch.no_grad()
    def sample_tick(self) -> tuple[Completion, ...]:
        assert self.last_prepared is not None
        completions = self._sample(self.last_prepared, self._rows)
        self.sample_end_evt = self.streams.record(self.streams.stream("compute"))
        return completions

    def run_tick(self, plan: StepPlan, *, zos_enabled: bool = False) -> tuple[Completion, ...]:
        """Execute every rank phase, including feedback staging for the next window."""
        if not any(rank.queries for rank in plan.rank_plans):
            self.finish_feedback()
            self.feedback = None
            self.last_broadcasts = {}
            return ()
        self.forward_tick(plan)
        completions = self.sample_tick()
        if zos_enabled:
            self.stage_feedback(completions, local_only=True)
        self.streams.synchronize(self.sample_end_evt)
        if not zos_enabled:
            self.feedback = DeviceFeedback(
                tuple(c.key for c in completions),
                tuple(c.accepted_count for c in completions),
            )
        return completions
