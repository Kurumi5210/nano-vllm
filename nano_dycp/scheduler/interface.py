"""The only write interface to scheduler-owned request and page state."""

from dataclasses import dataclass
from typing import Protocol

from nano_dycp.core.types import (
    Completion,
    LogicalQueryPlan,
    MoeMode,
    PeerCopyCmd,
    Placement,
    RequestHandle,
    RequestKey,
    StepPlan,
    Team,
    TransferReceipt,
)
from nano_dycp.memory.page_manager import PageSnapshot


@dataclass(frozen=True, slots=True)
class RequestSpec:
    request_id: int
    prompt_token_ids: tuple[int, ...]
    max_new_tokens: int
    home_rank: int | None = None
    target_team: Team | None = None
    moe_mode: MoeMode = "replicated"
    draft_tokens: int = 0
    eos_token_id: int | None = None
    rng_seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "prompt_token_ids", tuple(self.prompt_token_ids))
        if self.target_team is not None:
            object.__setattr__(self, "target_team", tuple(sorted(self.target_team)))
        if not self.prompt_token_ids or self.max_new_tokens < 1:
            raise ValueError("a request requires a prompt and positive generation limit")
        if not 0 <= self.draft_tokens <= 3:
            raise ValueError("the Tiny MTP layer supports draft widths 0 through 3")


@dataclass(frozen=True, slots=True)
class PrefixLookup:
    key: RequestKey
    names: tuple[str, ...]
    hits: tuple[bool, ...]


@dataclass(frozen=True, slots=True)
class EventBatch:
    completions: tuple[Completion, ...] = ()
    receipts: tuple[TransferReceipt, ...] = ()
    pool_receipts: tuple[TransferReceipt, ...] = ()
    peer_receipts: tuple[TransferReceipt, ...] = ()
    lookups: tuple[PrefixLookup, ...] = ()


@dataclass(frozen=True, slots=True)
class RequestState:
    handle: RequestHandle
    spec: RequestSpec
    placement: Placement
    decode_team: Team
    committed_kv_frontier: int = 0
    reserved_kv_frontier: int = 0
    generated: tuple[int, ...] = ()
    draft_tokens: tuple[int, ...] = ()
    pending: LogicalQueryPlan | None = None
    handoff: tuple[PeerCopyCmd, ...] = ()
    aborted: bool = False
    status: str = "RUNNING"
    following: LogicalQueryPlan | None = None
    prefix_blocks: int = 0


@dataclass(frozen=True, slots=True)
class CanonicalState:
    tick: int
    requests: tuple[RequestState, ...]
    incarnations: tuple[tuple[int, int], ...]
    outputs: tuple[tuple[RequestHandle, tuple[int, ...]], ...]
    pages: PageSnapshot


class SchedulerCore(Protocol):
    def submit(self, request: RequestSpec) -> RequestHandle: ...
    def abort(self, handle: RequestHandle) -> None: ...
    def advance(self, events: EventBatch) -> StepPlan: ...
    def snapshot(self) -> CanonicalState: ...
    def drain(self) -> StepPlan: ...
