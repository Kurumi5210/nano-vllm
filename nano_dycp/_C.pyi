"""Types at the Python boundary of the standalone CPU extension."""

from collections.abc import Sequence
from typing import Literal, TypeAlias

from torch import Tensor

from nano_dycp.backends.protocols import EventHandle, KVPoolBackend, PeerTransferBackend
from nano_dycp.core.collective import BuddyGroupRegistry
from nano_dycp.core.types import (
    Completion,
    MigrationChannel,
    ModelSpec,
    PeerCopyCmd,
    RequestHandle,
    RequestKey,
    Team,
    TransferGetCmd,
    TransferPutCmd,
)
from nano_dycp.memory.migration import MigrationState
from nano_dycp.memory.page_manager import PageSnapshot
from nano_dycp.scheduler.interface import CanonicalState, EventBatch, RequestSpec

def chain_block_hash(
    previous_hash: int, token_ids: Sequence[int], block_size: int
) -> int: ...
def roundtrip_plan(data: bytes) -> bytes: ...
def dycp_pack_for_gather_ref(
    local_out: Tensor,
    local_lse: Tensor,
    merge_indices: Tensor,
    local_kv_lens: Tensor | None = ...,
    packed: bool = ...,
) -> Tensor | tuple[Tensor, Tensor]: ...
def dycp_attention_update_ref(
    gathered_out: Tensor,
    gathered_lse: Tensor,
    merge_indices: Tensor,
    output: Tensor,
    output_lse: Tensor | None = ...,
) -> Tensor: ...

class ShmTimeout(TimeoutError): ...

class ShmBroadcast:
    @staticmethod
    def create(num_readers: int, capacity: int = ...) -> ShmBroadcast: ...
    @staticmethod
    def attach(name: str, rank: int) -> ShmBroadcast: ...
    @property
    def name(self) -> str: ...
    @property
    def aborted(self) -> bool: ...
    def unlink_name(self, timeout_ms: int = ...) -> None: ...
    def send(self, data: bytes, timeout_ms: int = ...) -> None: ...
    def recv(self, timeout_ms: int = ...) -> bytes: ...
    def ack(self, tick: int) -> None: ...
    def completion(self, rank: int) -> int: ...
    def abort(self) -> None: ...
    def close(self) -> None: ...

class PhysicalBlock:
    rank: int
    block_id: int
    generation: int
    logical_ref_count: int
    io_pin_count: int
    migration_pin_count: int
    outstanding_compute_fences: int
    quarantined: bool
    recyclable: bool

class RankBlockPool:
    rank: int
    blocks: tuple[PhysicalBlock, ...]
    free_count: int

class DomainPageManager:
    block_size: int
    registry: BuddyGroupRegistry
    pools: tuple[RankBlockPool, ...]
    def active_owner(self, handle: RequestHandle, index: int, /) -> int: ...
    def resident_mask(self, handle: RequestHandle, index: int, /) -> int: ...
    def block_table(self, handle: RequestHandle, rank: int, /) -> tuple[int, ...]: ...
    def blocks(self, handle: RequestHandle, /) -> tuple[PhysicalBlock, ...]: ...
    def snapshot(self) -> PageSnapshot: ...

class PrefixEntry:
    prefix_key: str
    prefix_hash: int
    l1_rank_mask: int
    l1_blocks: dict[int, PhysicalBlock]
    l2_state: str

class PrefixDirectory:
    model_ver: str
    block_size: int
    dtype: str
    entries: dict[str, PrefixEntry]
    def keys(self, tokens: Sequence[int], frontier: int, /) -> tuple[str, ...]: ...
    def available(self, name: str, /) -> bool: ...
    def local(self, name: str, rank: int, /) -> PhysicalBlock | None: ...
    def score(self, keys: Sequence[str], team: Team, /) -> int: ...
    def covers(self, keys: Sequence[str], team: Team, /) -> bool: ...

class MigrationTransaction:
    handle: RequestHandle
    team: Team
    channel: MigrationChannel
    also_persist_l2: bool
    state: MigrationState
    history: list[MigrationState]
    failed: bool
    compute_fence: EventHandle | None
    frontier: int
    kept: tuple[int, ...]
    generations: tuple[int, ...]
    sources: tuple[PhysicalBlock, ...]
    destinations: dict[int, PhysicalBlock]

class TransferCoordinator:
    block_bytes: int
    pending: bool
    stalled: bool
    pool: KVPoolBackend | None
    peer: PeerTransferBackend | None
    directory: PrefixDirectory
    def tickets(self) -> list[tuple[bool, int]]: ...

Action: TypeAlias = (
    tuple[Literal["transfer"], PeerCopyCmd | TransferGetCmd | TransferPutCmd]
    | tuple[Literal["fence"], RequestKey]
    | tuple[Literal["route"], int, int]
    | tuple[Literal["cancel"], int]
    | tuple[Literal["forget"], RequestHandle]
)

class SchedulerCore:
    pages: DomainPageManager
    prefix_dir: PrefixDirectory
    io: TransferCoordinator
    tick: int
    has_pending: bool
    waiting: bool
    outputs: dict[RequestHandle, tuple[int, ...]]
    def __init__(
        self,
        world_size: int,
        spec: ModelSpec,
        *,
        blocks_per_rank: int,
        max_tokens_per_rank: int,
        long_threshold: int,
        long_width: int,
        pre_w_uv: bool,
        zos_enabled: bool,
        has_pool: bool,
        has_peer: bool,
        prefix_caching: bool,
        write_through_l2: bool,
        migration_channel: str,
        promote_threshold: int | None,
        max_num_seqs: int | None,
        also_persist_l2: bool,
        promotion_cost: tuple[float, float] | None,
        model_ver: str,
    ) -> None: ...
    def submit(
        self, request: RequestSpec, /
    ) -> tuple[RequestHandle, tuple[str, ...]]: ...
    def abort(self, handle: RequestHandle, /) -> None: ...
    def abort_all(self) -> None: ...
    def record_fence(self, key: RequestKey, /) -> bool: ...
    def promote(
        self, handle: RequestHandle, team: Team, channel: str, persist: bool, /
    ) -> None: ...
    def take_migrations(self) -> dict[RequestHandle, MigrationTransaction]: ...
    def actions(self) -> tuple[Action, ...]: ...
    def acknowledge(self, responses: list[int], /) -> None: ...
    def retire(self, events: EventBatch, begin_tick: bool, /) -> None: ...
    def _measure_advance_ns(self, events: EventBatch, /) -> int: ...
    def advance_bytes(
        self, overlap: tuple[Completion, ...] | None = ...
    ) -> bytes | None: ...
    def progress_prefixes(self) -> None: ...
    def snapshot(self) -> CanonicalState: ...
