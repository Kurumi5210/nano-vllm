"""Parallelism-independent committed prefixes, with weak per-rank L1 entries."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Literal

from nano_dycp.core.abi import committed_prefix_keys
from nano_dycp.core.types import RequestKey, Team

from .page_manager import DomainPageManager, PhysicalBlock
from .transfers import TransferCoordinator

L2State = Literal["UNKNOWN", "PUTTING", "AVAILABLE"]


@dataclass(slots=True)
class PrefixEntry:
    prefix_hash: int
    prefix_key: str
    l1_rank_mask: int = 0
    l1_blocks: dict[int, PhysicalBlock] = field(default_factory=dict)
    l2_state: L2State = "UNKNOWN"

    def __post_init__(self) -> None:
        if self.l2_state not in ("UNKNOWN", "PUTTING", "AVAILABLE"):
            raise ValueError("invalid L2 state")


@dataclass(slots=True)
class PrefixLoad:
    """One slot and page lease, including any still-unverified GETs."""

    keys: tuple[str, ...]
    results: list[bool | None]

    def received(self, index: int, ok: bool) -> None:
        self.results[index] = ok

    @property
    def complete(self) -> bool:
        return None not in self.results

    @property
    def verified(self) -> int:
        return next((i for i, ok in enumerate(self.results) if not ok), len(self.results))


class PrefixDirectory:
    """Only the scheduler publishes blocks, after the last writer's fence.

    L1 is a weak cache. A hit takes a logical reference before any new
    allocations, and page reuse removes the mapping before a new generation.
    """

    def __init__(self, model_ver: str = "tiny", block_size: int = 4, dtype: str = "float32"):
        self.model_ver = model_ver
        self.block_size = block_size
        self.dtype = dtype
        self.entries: dict[str, PrefixEntry] = {}

    def keys(self, tokens: Sequence[int], frontier: int) -> tuple[str, ...]:
        return committed_prefix_keys(self.model_ver, self.block_size, self.dtype, tokens, frontier)

    def _entry(self, name: str) -> PrefixEntry:
        if name not in self.entries:
            self.entries[name] = PrefixEntry(int(name.rsplit("/", 1)[-1], 16), name)
        return self.entries[name]

    def set_l2(self, name: str, state: L2State) -> None:
        if state not in ("UNKNOWN", "PUTTING", "AVAILABLE"):
            raise ValueError("invalid L2 state")
        entry = self._entry(name)
        entry.l2_state = state
        if state == "UNKNOWN" and not entry.l1_rank_mask:
            del self.entries[name]

    def available(self, name: str) -> bool:
        entry = self.entries.get(name)
        return entry is not None and entry.l2_state == "AVAILABLE"

    def publish(self, name: str, block: PhysicalBlock) -> None:
        if block.quarantined or not block.logical_ref_count:
            raise ValueError("cannot publish an unleased or quarantined block")
        entry = self._entry(name)
        rank = block.rank
        if entry.l1_blocks.get(rank) is block:
            return
        if block.evict is not None:
            raise ValueError("immutable page already belongs to a different prefix")
        old = entry.l1_blocks.get(rank)
        if old is not None:
            old.evict = None
        entry.l1_blocks[rank] = block
        entry.l1_rank_mask |= 1 << rank

        def evict() -> None:
            del entry.l1_blocks[rank]
            entry.l1_rank_mask &= ~(1 << rank)
            if not entry.l1_rank_mask and entry.l2_state == "UNKNOWN":
                del self.entries[name]

        block.evict = evict

    def local(self, name: str, rank: int) -> PhysicalBlock | None:
        entry = self.entries.get(name)
        if entry is None or not entry.l1_rank_mask & (1 << rank):
            return None
        return entry.l1_blocks[rank]

    def score(self, keys: Sequence[str], team: Team) -> int:
        return sum(self.local(k, team[i % len(team)]) is not None for i, k in enumerate(keys))

    def covers(self, keys: Sequence[str], team: Team) -> bool:
        return all(
            self.available(k) or self.local(k, team[i % len(team)]) is not None
            for i, k in enumerate(keys)
        )

    def load(
        self,
        key: RequestKey,
        keys: tuple[str, ...],
        team: Team,
        pages: DomainPageManager,
        io: TransferCoordinator,
    ) -> PrefixLoad:
        """Atomically bind the contiguous candidate prefix before issuing GETs."""
        hits: dict[int, PhysicalBlock] = {}
        missing: dict[int, int] = {}
        for i, name in enumerate(keys):
            rank = team[i % len(team)]
            block = self.local(name, rank)
            if block is not None:
                hits[i] = block
            elif self.available(name) and io.pool is not None:
                missing[i] = rank
            else:
                break
        count = len(hits) + len(missing)
        load = PrefixLoad(keys[:count], [True if i in hits else None for i in range(count)])
        if not count:
            return load

        for block in hits.values():
            block.pin("logical")
        try:
            destinations = pages.allocate_pages(missing)
        except MemoryError:
            for block in hits.values():
                block.unpin("logical")
            raise
        bindings = hits | destinations
        pages.install(
            key.handle, team, count * self.block_size, tuple(bindings[i] for i in range(count))
        )
        for i, block in destinations.items():
            io.get(key, keys[i], block, partial(load.received, i))
        return load
