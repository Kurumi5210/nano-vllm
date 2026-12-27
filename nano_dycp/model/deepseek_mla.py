"""Tiny-DeepSeek weights and rank-local computation for the target and drafter."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from nano_dycp.backends.protocols import CommBackend
from nano_dycp.core.collective import BuddyGroupRegistry
from nano_dycp.core.types import (
    DraftOutput,
    ModelSpec,
    PreparedStep,
    QKVProjection,
    RegionHandles,
    RoutingPlan,
    VerifyOutput,
)


@dataclass(frozen=True)
class FFNWeights:
    gate: Tensor
    up: Tensor
    down: Tensor


@dataclass(frozen=True)
class LayerWeights:
    q: Tensor
    kv: Tensor
    uk: Tensor
    uv: Tensor
    out: Tensor
    ffn: FFNWeights  # Dense FFN at layer 0, shared expert at MoE layers.
    router: Tensor | None
    experts: dict[int, FFNWeights]


@dataclass(frozen=True)
class TinyWeights:
    embedding: Tensor
    layers: tuple[LayerWeights, ...]
    lm_head: Tensor
    mtp_hidden: Tensor
    mtp_token: Tensor

    @classmethod
    def random(cls, spec: ModelSpec, seed: int, dtype: torch.dtype = torch.float32) -> TinyWeights:
        """Initialize a reproducible FP32 checkpoint, then widen it for the oracle."""
        generator = torch.Generator().manual_seed(seed)

        def matrix(*shape: int) -> Tensor:
            x = torch.randn(shape, generator=generator, dtype=torch.float32)
            return (x / math.sqrt(shape[-2])).to(dtype)

        def ffn(inter: int) -> FFNWeights:
            return FFNWeights(matrix(d, inter), matrix(d, inter), matrix(inter, d))

        d, h = spec.hidden_size, spec.num_heads
        c, v = spec.kv_lora_rank, spec.v_head_dim
        n, r = spec.qk_nope_head_dim, spec.qk_rope_head_dim
        layers = []
        for layer_id in range(spec.num_layers):
            moe = layer_id > 0
            inter = spec.expert_inter * spec.num_shared_experts if moe else spec.dense_inter
            layers.append(
                LayerWeights(
                    q=matrix(d, h * (n + r)),
                    kv=matrix(d, c + r),
                    uk=matrix(h, c, n),
                    uv=matrix(h, c, v),
                    out=matrix(h * v, d),
                    ffn=ffn(inter),
                    router=matrix(d, spec.num_routed_experts) if moe else None,
                    experts=(
                        {i: ffn(spec.expert_inter) for i in range(spec.num_routed_experts)}
                        if moe
                        else {}
                    ),
                )
            )
        embedding = torch.randn(spec.vocab_size, d, generator=generator, dtype=torch.float32)
        return cls(
            embedding.to(dtype),
            tuple(layers),
            matrix(d, spec.vocab_size),
            matrix(d, d),
            matrix(d, d),
        )

    def shard(self, rank: int, world_size: int) -> TinyWeights:
        """Keep only the routed experts resident on this rank."""
        layers = tuple(
            replace(
                layer, experts={i: w for i, w in layer.experts.items() if i % world_size == rank}
            )
            for layer in self.layers
        )
        return replace(self, layers=layers)


def _norm(x: Tensor) -> Tensor:
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)


def _ffn(x: Tensor, weights: FFNWeights) -> Tensor:
    return (F.silu(x @ weights.gate) * (x @ weights.up)) @ weights.down


def _rope(x: Tensor, angles: Tensor) -> Tensor:
    """Rotate adjacent pairs in [tokens, heads, rope_dim]."""
    even, odd = x[..., 0::2], x[..., 1::2]
    cos, sin = angles.cos(), angles.sin()
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)


def project_value(attn_latent: Tensor, weight: Tensor) -> Tensor:
    """Apply [H, C, V] to a token-major [T, H, C] attention result."""
    per_head = torch.bmm(attn_latent.transpose(0, 1), weight)
    return per_head.transpose(0, 1).contiguous()


class TinyDeepSeekAdapter:
    """Absorbed MLA with deterministic top-k routing and round-robin expert shards."""

    def __init__(self, spec: ModelSpec = ModelSpec()) -> None:
        self._spec = spec

    def spec(self) -> ModelSpec:
        return self._spec

    def load_weights(self, checkpoint_or_seed: Any, rank: int, world_size: int) -> None:
        if not 0 <= rank < world_size:
            raise ValueError("rank outside world")
        self.rank, self.world_size = rank, world_size
        self.world_group = BuddyGroupRegistry(world_size).group_id_for_team(range(world_size))
        weights = checkpoint_or_seed
        if isinstance(weights, int):
            weights = TinyWeights.random(self._spec, weights)
        if not isinstance(weights, TinyWeights):
            raise TypeError("expected TinyWeights checkpoint or integer seed")
        self.weights = weights.shard(rank, world_size)
        self.expert_counts = torch.zeros(
            self._spec.num_layers, self._spec.num_routed_experts, dtype=torch.int64
        )

    def embed(self, token_ids: Tensor) -> Tensor:
        return F.embedding(token_ids, self.weights.embedding)

    def project_qkv(self, layer_id: int, hidden: Tensor, positions: Tensor) -> QKVProjection:
        w, s = self.weights.layers[layer_id], self._spec
        x = _norm(hidden)
        rope_dim = s.qk_rope_head_dim
        q = (x @ w.q).reshape(len(x), s.num_heads, s.qk_nope_head_dim + rope_dim)
        q_nope, q_pe = q[..., : s.qk_nope_head_dim], q[..., s.qk_nope_head_dim :]
        kv = x @ w.kv
        latent, k_pe = kv[:, : s.kv_lora_rank], kv[:, s.kv_lora_rank :]
        # Q_h W_h^{UK,T} lets the attention kernel read a single shared latent.
        absorbed = torch.bmm(q_nope.transpose(0, 1), w.uk.transpose(1, 2)).transpose(0, 1)
        freq = 10000.0 ** (-torch.arange(0, rope_dim, 2, dtype=x.dtype) / rope_dim)
        angles = positions[:, None, None] * freq
        return QKVProjection(
            absorbed.contiguous(),
            _rope(q_pe, angles),
            _norm(latent),
            _rope(k_pe[:, None, :], angles).squeeze(1),
        )

    def project_value(self, layer_id: int, attn_latent: Tensor) -> Tensor:
        return project_value(attn_latent, self.weights.layers[layer_id].uv)

    def finish_attention(self, layer_id: int, attn_v: Tensor, residual: Tensor) -> Tensor:
        return residual + attn_v.flatten(1) @ self.weights.layers[layer_id].out

    def dense_ffn(self, layer_id: int, hidden: Tensor) -> Tensor:
        return hidden + _ffn(_norm(hidden), self.weights.layers[layer_id].ffn)

    def route(self, layer_id: int, hidden: Tensor) -> RoutingPlan:
        router = self.weights.layers[layer_id].router
        if router is None:
            empty = hidden.new_empty((hidden.size(0), 0))
            return RoutingPlan(empty.long(), empty)
        scores = _norm(hidden) @ router
        # Stable sorting resolves ties in favor of smaller expert ids.
        ids = scores.argsort(dim=-1, descending=True, stable=True)[:, : self._spec.top_k]
        # The worker replaces this local upper bound with the plan's domain maximum.
        return RoutingPlan(ids, scores.gather(1, ids).softmax(-1), ep_capacity=ids.numel())

    def experts(
        self,
        layer_id: int,
        hidden: Tensor,
        routing: RoutingPlan,
        comm: CommBackend,
        moe_mode: str,
    ) -> Tensor:
        """Dispatch and combine the worker's selected rows, including empty batches.

        The worker selects replicas or home rows per request. Each destination
        gets a fixed capacity segment with expert id -1 for padding. Returning
        rows in the same slots allows deterministic combination in top-k order.
        """
        if layer_id == 0:
            return self.dense_ffn(layer_id, hidden)
        layer = self.weights.layers[layer_id]
        x = _norm(hidden)
        capacity = routing.ep_capacity
        ids = routing.expert_ids.flatten()
        owners = ids % self.world_size
        slots = torch.empty_like(ids)
        send = x.new_full((self.world_size * capacity, x.size(1) + 1), -1)
        for dest in range(self.world_size):
            routes = (owners == dest).nonzero(as_tuple=True)[0]
            if routes.numel() > capacity:
                raise ValueError("expert dispatch exceeds scheduled capacity")
            start = dest * capacity
            slots[routes] = torch.arange(start, start + routes.numel())
        send[slots, 0] = ids.to(x.dtype)
        send[slots, 1:] = x.repeat_interleave(routing.expert_ids.size(1), dim=0)

        splits = [capacity] * self.world_size
        received = torch.empty_like(send)
        comm.all_to_all_v(self.world_group, received, send, splits, splits).wait()
        local = x.new_zeros((received.size(0), x.size(1)))
        for expert_id, weights in layer.experts.items():
            rows = (received[:, 0] == expert_id).nonzero(as_tuple=True)[0]
            if rows.numel():
                self.expert_counts[layer_id, expert_id] += rows.numel()
                local[rows] = _ffn(received[rows, 1:], weights)
        combined = torch.empty_like(local)
        comm.all_to_all_v(self.world_group, combined, local, splits, splits).wait()
        routed = combined[slots].reshape(*routing.expert_ids.shape, hidden.size(1))
        return hidden + _ffn(x, layer.ffn) + (routed * routing.weights[..., None]).sum(1)

    def logits(self, hidden: Tensor) -> Tensor:
        return _norm(hidden) @ self.weights.lm_head

    def draft(
        self,
        hidden: Tensor,
        token_ids: Tensor,
        prepared: PreparedStep,
        kv_regions: RegionHandles,
    ) -> DraftOutput:
        """Run a single shared recurrent MTP layer on the selected home rows."""
        w = self.weights
        k = prepared.rank_plan.max_draft_tokens
        if not 0 <= k <= 3:
            raise ValueError("draft width must be in [0, 3]")
        result = token_ids.new_empty((hidden.size(0), k))
        for step in range(k):
            token = self.embed(token_ids)
            hidden = token + torch.tanh(_norm(hidden) @ w.mtp_hidden + _norm(token) @ w.mtp_token)
            token_ids = self.logits(hidden).argmax(-1)
            result[:, step] = token_ids
        return DraftOutput(result)

    def verify(
        self, target_logits: Tensor, draft_tokens: Tensor, rng_state: Tensor
    ) -> VerifyOutput:
        from nano_dycp.engine.speculative import verify

        return verify(target_logits, draft_tokens, rng_state)
