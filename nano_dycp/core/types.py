"""Immutable logical plans and explicit, worker-local device bindings."""

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Literal, NamedTuple, TypeAlias

from torch import Tensor

from .collective import BuddyGroupRegistry, CollectiveSchedule

if TYPE_CHECKING:
    from nano_dycp.backends.protocols import EventHandle

Team: TypeAlias = tuple[int, ...]
ModelRole: TypeAlias = Literal["target", "draft"]
MoeMode: TypeAlias = Literal["replicated", "home_only"]
TicketId: TypeAlias = int
RegionHandles: TypeAlias = dict[tuple[int, str], Tensor]
MergeIndices: TypeAlias = tuple[tuple[int, tuple[int, ...]], ...]


class RequestHandle(NamedTuple):
    request_id: int
    incarnation: int


class RequestKey(NamedTuple):
    request_id: int
    incarnation: int
    placement_epoch: int
    prev_tick: int
    model_role: ModelRole = "target"

    @property
    def handle(self) -> RequestHandle:
        return RequestHandle(self.request_id, self.incarnation)


@dataclass(frozen=True, slots=True)
class Placement:
    epoch: int
    home_rank: int
    target_team: Team
    draft_team: Team = ()
    moe_mode: MoeMode = "replicated"

    def __post_init__(self) -> None:
        if self.epoch < 0 or self.home_rank not in self.target_team:
            raise ValueError("placement requires a valid epoch and a home in the target team")
        for name, members in (
            ("target_team", self.target_team),
            ("draft_team", self.draft_team or (self.home_rank,)),
        ):
            team = tuple(sorted(members))
            if team[0] < 0 or len(set(team)) != len(team):
                raise ValueError("team ranks must be unique and nonnegative")
            object.__setattr__(self, name, team)
        if self.moe_mode not in ("replicated", "home_only"):
            raise ValueError("unknown MoE mode")


def local_visible_kv_len(
    visible_tokens: int, team_width: int, block_size: int, team_rank: int
) -> int:
    """Number of keys visible on this shard in the global prefix [0, m)."""
    if visible_tokens < 0 or block_size <= 0 or not 0 <= team_rank < team_width:
        raise ValueError("invalid visibility arguments")
    rounds, tail = divmod(visible_tokens, team_width * block_size)
    return rounds * block_size + min(block_size, max(0, tail - team_rank * block_size))


def block_owner_and_col(global_block_idx: int, team: Team, block_size: int) -> tuple[int, int]:
    """Map an already block-aligned logical index to (global rank, local column)."""
    if global_block_idx < 0 or block_size <= 0 or not team:
        raise ValueError("invalid block mapping")
    col, owner = divmod(global_block_idx, len(team))
    return team[owner], col


@dataclass(frozen=True, slots=True)
class ModelSpec:
    num_layers: int = 3
    hidden_size: int = 64
    num_heads: int = 4
    kv_lora_rank: int = 32
    qk_nope_head_dim: int = 12
    qk_rope_head_dim: int = 4
    v_head_dim: int = 8
    dense_inter: int = 128
    num_routed_experts: int = 8
    top_k: int = 2
    num_shared_experts: int = 1
    expert_inter: int = 32
    vocab_size: int = 127
    block_size: int = 4
    num_mtp_layers: int = 1
    dtype: str = "float32"


@dataclass(frozen=True, slots=True)
class TensorSpec:
    shape: tuple[int, ...]
    dtype: str = "float32"


@dataclass(frozen=True, slots=True)
class KVRegionSpec:
    model_role: ModelRole
    layer: int
    component: str
    dtype: str
    block_shape: tuple[int, ...]
    alignment: int = 64


@dataclass(frozen=True, slots=True)
class KVRegion:
    region_id: int
    generation: int
    model_role: ModelRole
    layer: int
    component: str
    dtype: str
    block_count: int
    block_stride_bytes: int
    alignment: int
    storage: Tensor
    rank: int = 0


@dataclass(frozen=True, slots=True)
class GraphKey:
    model_role: ModelRole
    phase: int
    query_bucket: int
    layout: str
    dtype: str
    collective_schedule_sig: int
    ep_capacity: int
    buffer_slot: int


@dataclass(frozen=True, slots=True)
class AttentionCapabilities:
    length_mode: Literal["HOST_EXACT", "DEVICE_EXACT", "HOST_UPPER_BOUND_WITH_DEVICE_MASK"]
    supported_block_sizes: tuple[int, ...]
    supports_graphs: bool = False
    gather_layout: Literal["packed_fp32", "split"] | None = None


class MigrationChannel(StrEnum):
    KV_POOL_RELAY = "kv_pool_relay"
    P2P_DIRECT = "p2p_direct"
    AUTO = "auto"


@dataclass(frozen=True, slots=True)
class TransferGetCmd:
    key: RequestKey
    prefix_key: str
    dst_rank: int
    dst_block: int
    dst_generation: int
    expected_bytes: int


@dataclass(frozen=True, slots=True)
class TransferPutCmd:
    key: RequestKey
    prefix_key: str
    src_rank: int
    src_block: int
    src_generation: int
    expected_bytes: int


@dataclass(frozen=True, slots=True)
class PeerCopyCmd:
    key: RequestKey
    src_rank: int
    src_block: int
    src_generation: int
    dst_rank: int
    dst_block: int
    dst_generation: int
    expected_bytes: int


@dataclass(frozen=True, slots=True)
class TransferReceipt:
    key: RequestKey
    ticket: TicketId
    expected_bytes: int
    actual_bytes: int
    status: str
    dst_generation: int
    prefix_key: str = ""


@dataclass(frozen=True, slots=True)
class LogicalQueryPlan:
    key: RequestKey
    placement: Placement
    token_ids: tuple[int, ...]
    committed_kv_frontier: int
    reserved_kv_frontier: int
    is_padding: bool = False
    is_prefill: bool = False
    sample: bool = True
    draft_width: int = 0
    remaining_tokens: int = 1
    eos_token_id: int | None = None
    rng_seed: int = 0
    remap_key: RequestKey | None = None
    read_only_kv: bool = False

    @property
    def q_len(self) -> int:
        return len(self.token_ids)

    @property
    def spec_tokens(self) -> tuple[int, ...]:
        return () if self.is_prefill else self.token_ids[1:]


@dataclass(frozen=True, slots=True)
class RankPlan:
    rank: int
    world_size: int
    queries: tuple[LogicalQueryPlan, ...]
    block_tables: tuple[tuple[int, ...], ...]
    per_group_merge_indices: MergeIndices = ()
    transfer_cmds: tuple[PeerCopyCmd | TransferGetCmd | TransferPutCmd, ...] = ()
    ep_capacity: int = 0
    max_draft_tokens: int = 0
    pre_w_uv: bool = True

    @property
    def num_tokens(self) -> int:
        return sum(query.q_len for query in self.queries)

    @property
    def spec_tokens(self) -> tuple[int, ...]:
        return tuple(t for q in self.queries for t in q.spec_tokens)


@dataclass(frozen=True, slots=True)
class StepPlan:
    tick: int
    rank_plans: tuple[RankPlan, ...]
    schedule: CollectiveSchedule

    @property
    def world_size(self) -> int:
        return len(self.rank_plans)

    @property
    def empty(self) -> bool:
        return not any(rank.queries or rank.transfer_cmds for rank in self.rank_plans)


@dataclass(frozen=True, slots=True)
class DeviceFeedback:
    keys: tuple[RequestKey, ...]
    accepted_counts_host: tuple[int, ...]
    accepted_counts_device: Tensor | None = None
    d2h_event: "EventHandle | None" = None


@dataclass(frozen=True, slots=True)
class PreparedStep:
    rank_plan: RankPlan
    slot_id: int
    token_ids: Tensor
    positions: Tensor
    local_kv_lens: Tensor
    write_slots: Tensor
    block_tables: Tensor
    is_padding: Tensor
    host_lengths: tuple[int, ...] | None = None
    device_mask: Tensor | None = None
    # Optional device tensors in per_group_merge_indices order, shared by all layers.
    merge_rows: tuple[Tensor, ...] = ()

    @property
    def actual_seq_lengths_kv(self) -> list[int]:
        if self.host_lengths is not None:
            return list(self.host_lengths)
        return self.local_kv_lens.tolist()


@dataclass(frozen=True, slots=True)
class Completion:
    key: RequestKey
    rank: int
    accepted_count: int
    token_ids: tuple[int, ...] = ()
    draft_tokens: tuple[int, ...] = ()
    op_id: int = 0
    status: str = "ok"
    verified_bytes: int = 0

    @property
    def tick(self) -> int:
        return self.key.prev_tick


@dataclass(frozen=True, slots=True)
class QKVProjection:
    q_nope: Tensor
    q_pe: Tensor
    k_nope: Tensor
    k_pe: Tensor


@dataclass(frozen=True, slots=True)
class RoutingPlan:
    expert_ids: Tensor
    weights: Tensor
    ep_capacity: int = 0


@dataclass(frozen=True, slots=True)
class DraftOutput:
    token_ids: Tensor


@dataclass(frozen=True, slots=True)
class VerifyOutput:
    token_ids: Tensor
    accepted_counts: Tensor


def home_groups(
    queries: tuple[LogicalQueryPlan, ...], registry: BuddyGroupRegistry, *, sampling: bool
) -> dict[tuple[int, int], list[int]]:
    """Group query indices by (Buddy id, team-local source) in wire order."""
    groups: dict[tuple[int, int], list[int]] = {}
    for i, query in enumerate(queries):
        placement = query.placement
        if len(placement.target_team) == 1 or query.is_padding:
            continue
        if sampling and not query.sample:
            continue
        if not sampling and placement.moe_mode != "home_only":
            continue
        gid = registry.group_id_for_team(placement.target_team)
        src = registry.local_rank(gid, placement.home_rank)
        groups.setdefault((gid, src), []).append(i)
    return dict(sorted(groups.items()))


def merge_indices(
    queries: tuple[LogicalQueryPlan, ...], registry: BuddyGroupRegistry
) -> MergeIndices:
    """Token rows in each CP group, preserving interleaved request order."""
    groups: dict[int, list[int]] = {}
    offset = 0
    for query in queries:
        team = query.placement.target_team
        if len(team) > 1:
            gid = registry.group_id_for_team(team)
            groups.setdefault(gid, []).extend(range(offset, offset + query.q_len))
        offset += query.q_len
    return tuple((gid, tuple(rows)) for gid, rows in sorted(groups.items()))
