"""Independent CPU truth model. Only the checkpoint is shared with the adapter."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from nano_dycp.core.types import ModelSpec

from .deepseek_mla import FFNWeights, TinyWeights


def _rms(x: Tensor) -> Tensor:
    return F.rms_norm(x, (x.shape[-1],), eps=1e-6)


def _rotate(x: Tensor, positions: Tensor) -> Tensor:
    """Complex multiplication implements RoPE independently of the adapter."""
    pairs = x.reshape(*x.shape[:-1], x.size(-1) // 2, 2).contiguous()
    z = torch.view_as_complex(pairs)
    exponent = torch.arange(z.size(-1), dtype=x.dtype) / z.size(-1)
    angles = positions[:, None, None] / (10000.0**exponent)
    rotation = torch.polar(torch.ones_like(angles), angles)
    return torch.view_as_real(z * rotation).flatten(-2)


def _swiglu(x: Tensor, w: FFNWeights) -> Tensor:
    gate = x @ w.gate
    return (gate * gate.sigmoid() * (x @ w.up)) @ w.down


class DenseOracle:
    """Recompute all keys, values, experts and logits for one complete sequence."""

    def __init__(
        self,
        spec: ModelSpec = ModelSpec(),
        seed: int = 0,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("the dense oracle supports FP32 and FP64")
        self.spec, self.dtype = spec, dtype
        self.weights = TinyWeights.random(spec, seed, dtype)

    def embed(self, token_ids: Tensor) -> Tensor:
        return self.weights.embedding[token_ids]

    def attention(self, layer_id: int, hidden: Tensor, positions: Tensor | None = None) -> Tensor:
        """Return [T, heads, value_dim] using explicit uncompressed per-head K and V."""
        w, s = self.weights.layers[layer_id], self.spec
        x = _rms(hidden.to(self.dtype))
        t = len(x)
        if positions is None:
            positions = torch.arange(t)
        q = (x @ w.q).reshape(t, s.num_heads, s.qk_nope_head_dim + s.qk_rope_head_dim)
        kv = x @ w.kv
        compressed = _rms(kv[:, : s.kv_lora_rank])
        k_nope = torch.einsum("tc,hcn->thn", compressed, w.uk)
        v = torch.einsum("tc,hcv->thv", compressed, w.uv)
        k_pe = _rotate(kv[:, None, s.kv_lora_rank :], positions)
        k = torch.cat((k_nope, k_pe.expand(-1, s.num_heads, -1)), -1)
        q_pe = _rotate(q[..., s.qk_nope_head_dim :], positions)
        q = torch.cat((q[..., : s.qk_nope_head_dim], q_pe), -1)
        scores = torch.einsum("thd,shd->hts", q, k) / math.sqrt(q.size(-1))
        future = positions[None, :] > positions[:, None]
        probabilities = scores.masked_fill(future, -torch.inf).softmax(-1)
        return torch.einsum("hts,shv->thv", probabilities, v)

    def _feed_forward(self, layer_id: int, residual: Tensor) -> Tensor:
        layer = self.weights.layers[layer_id]
        x = _rms(residual)
        result = residual + _swiglu(x, layer.ffn)
        if layer.router is None:
            return result
        # Compute every expert on every row, then index the chosen outputs.
        all_outputs = torch.stack([_swiglu(x, w) for w in layer.experts.values()], dim=1)
        scores, indices = torch.sort(x @ layer.router, descending=True, stable=True)
        chosen = indices[:, : self.spec.top_k]
        weights = scores[:, : self.spec.top_k].softmax(-1)
        selected = all_outputs[torch.arange(len(x))[:, None], chosen]
        return result + torch.einsum("tk,tkd->td", weights, selected)

    def forward(self, token_ids: Tensor | Sequence[int]) -> tuple[Tensor, Tensor]:
        """Return final hidden states and next-token logits for every position."""
        hidden = self.embed(torch.as_tensor(token_ids, dtype=torch.long))
        for layer_id, layer in enumerate(self.weights.layers):
            attn = self.attention(layer_id, hidden)
            hidden = self._feed_forward(layer_id, hidden + attn.flatten(1) @ layer.out)
        return hidden, _rms(hidden) @ self.weights.lm_head

    def draft(self, hidden: Tensor, token_ids: Tensor, k: int) -> Tensor:
        """Recurrently predict k tokens for each (target hidden, sampled token) pair."""
        if not 0 <= k <= 3:
            raise ValueError("draft width must be in [0, 3]")
        w = self.weights
        state = hidden.to(self.dtype)
        predictions = token_ids.new_empty((len(state), k))
        for i in range(k):
            embedded = self.embed(token_ids)
            recurrence = _rms(state) @ w.mtp_hidden + _rms(embedded) @ w.mtp_token
            state = embedded + recurrence.tanh()
            token_ids = (_rms(state) @ w.lm_head).argmax(-1)
            predictions[:, i] = token_ids
        return predictions

    def generate(
        self,
        token_ids: Tensor | Sequence[int],
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> tuple[int, ...]:
        """Greedy continuation with a full causal pass at every step."""
        prefix = torch.as_tensor(token_ids, dtype=torch.long).tolist()
        output = []
        for _ in range(max_new_tokens):
            _, logits = self.forward(prefix)
            token = int(logits[-1].argmax())
            output.append(token)
            if token == eos_token_id:
                break
            prefix.append(token)
        return tuple(output)
