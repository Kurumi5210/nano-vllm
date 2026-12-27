"""Home-authoritative rejection sampling for deterministic MTP proposals."""

from hashlib import blake2b
from struct import pack

import torch
from torch import Tensor

from nano_dycp.backends.protocols import CommBackend
from nano_dycp.core.collective import BuddyGroupRegistry
from nano_dycp.core.types import LogicalQueryPlan, RankPlan, VerifyOutput, home_groups


def logical_rng(query: LogicalQueryPlan) -> Tensor:
    """Seed zero selects greedy decoding. Other seeds address one uniform per logit.

    Global token positions keep sampling stable across rank assignments,
    scheduling order, prefill chunks and different speculation widths.
    """
    if not query.rng_seed:
        return torch.empty(0)
    first = query.committed_kv_frontier + (query.q_len - 1 if query.is_prefill else 0)
    draws = []
    for pos in range(first, first + 1 + len(query.spec_tokens)):
        data = pack("<qqq", query.rng_seed, query.key.request_id, pos)
        bits = int.from_bytes(blake2b(data, digest_size=8).digest(), "little")
        draws.append((bits >> 11) / (1 << 53))
    return torch.tensor([draws], dtype=torch.float64)


def verify(target_logits: Tensor, draft_tokens: Tensor, rng_state: Tensor) -> VerifyOutput:
    """Verify [N,K] point-mass proposals against [N,K+1,V] target logits.

    For deterministic proposals a target draw equal to the proposal accepts
    with exactly p(proposal). On rejection the same draw has the conditional
    residual distribution. An empty RNG tensor requests greedy verification.
    """
    n, k = draft_tokens.shape
    if target_logits.ndim != 3 or target_logits.shape[:2] != (n, k + 1):
        raise ValueError("need one target distribution per draft plus one bonus")
    if rng_state.numel():
        if rng_state.shape != (n, k + 1) or not ((rng_state >= 0) & (rng_state < 1)).all():
            raise ValueError("expected one uniform draw in [0,1) per row")
        cdf = target_logits.double().softmax(-1).cumsum(-1)
        cdf[..., -1] = 1
        sampled = (cdf <= rng_state[..., None]).sum(-1)
    else:
        sampled = target_logits.argmax(-1)
    matches = sampled[:, :k] == draft_tokens
    accepted = matches.long().cumprod(1).sum(1)
    keep = torch.arange(k + 1)[None, :] <= accepted[:, None]
    return VerifyOutput(sampled.masked_fill(~keep, -1), accepted)


def clip_verified(
    result: VerifyOutput, remaining: int, eos: int | None
) -> tuple[tuple[int, ...], int]:
    """Clip a single request, retaining EOS and the exact accepted prefix."""
    accepted = int(result.accepted_counts.item())
    tokens = result.token_ids[0, : min(remaining, accepted + 1)].tolist()
    if eos is not None and eos in tokens:
        tokens = tokens[: tokens.index(eos) + 1]
    return tuple(tokens), min(accepted, len(tokens))


def broadcast_samples(
    plan: RankPlan,
    registry: BuddyGroupRegistry,
    comm: CommBackend,
    local: dict[int, tuple[int, ...]],
) -> dict[tuple[int, int], Tensor]:
    """Fixed [C_g,K+1] staging, keyed by group and team-local source."""
    buffers = {}
    for (gid, src), indices in home_groups(plan.queries, registry, sampling=True).items():
        staging = torch.full((len(indices), plan.max_draft_tokens + 1), -1, dtype=torch.long)
        if registry.members(gid)[src] == plan.rank:
            for row, i in enumerate(indices):
                tokens = local[i]
                staging[row, : len(tokens)] = torch.tensor(tokens)
        comm.broadcast_(gid, staging, src).wait()
        buffers[gid, src] = staging
    return buffers
