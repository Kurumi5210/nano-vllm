"""Physical target-KV leases owned exclusively by the scheduler."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import islice
from typing import Literal

from nano_dycp.core.collective import BuddyGroupRegistry
from nano_dycp.core.types import RequestHandle, block_owner_and_col

Pin = Literal["logical", "io", "migration", "compute"]
_PIN_FIELDS = {
    "logical": "logical_ref_count",
    "io": "io_pin_count",
    "migration": "migration_pin_count",
    "compute": "outstanding_compute_fences",
}


@dataclass(slots=True)
class PhysicalBlock:
    rank: int
    block_id: int
    generation: int = 0
    logical_ref_count: int = 0
    io_pin_count: int = 0
    migration_pin_count: int = 0
    outstanding_compute_fences: int = 0
    quarantined: bool = False
    # A cached immutable page remains reclaimable. Invalidate the weak L1
    # mapping before changing its generation or allowing any new writers.
    evict: Callable[[], None] | None = field(default=None, repr=False, compare=False)

    @property
    def recyclable(self) -> bool:
        return (
            self.logical_ref_count == 0
            and self.io_pin_count == 0
            and self.migration_pin_count == 0
            and self.outstanding_compute_fences == 0
            and not self.quarantined
        )

    def allocate(self) -> None:
        if not self.recyclable:
            raise MemoryError("cannot reuse a pinned or quarantined block")
        if self.evict is not None:
            self.evict()
            self.evict = None
        self.generation += 1
        self.pin("logical")

    def pin(self, kind: Pin) -> None:
        name = _PIN_FIELDS[kind]
        setattr(self, name, getattr(self, name) + 1)

    def unpin(self, kind: Pin) -> None:
        name = _PIN_FIELDS[kind]
        count = getattr(self, name)
        if count <= 0:
            raise ValueError(f"unbalanced {kind} unpin")
        setattr(self, name, count - 1)


class RankBlockPool:
    """Deterministic first-fit. The counters themselves govern free status."""

    def __init__(self, rank: int, block_count: int):
        if rank < 0 or block_count < 0:
            raise ValueError("negative rank or pool size")
        self.rank = rank
        self.blocks = tuple(PhysicalBlock(rank, i) for i in range(block_count))

    @property
    def free_count(self) -> int:
        return sum(b.recyclable for b in self.blocks)

    def candidates(self, count: int) -> tuple[PhysicalBlock, ...]:
        free = (
            b
            for cached in (False, True)
            for b in self.blocks
            if (b.evict is not None) == cached and b.recyclable
        )
        return tuple(islice(free, count))

    def allocate(self) -> PhysicalBlock:
        free = self.candidates(1)
        if not free:
            raise MemoryError(f"rank {self.rank} cannot allocate a page")
        free[0].allocate()
        return free[0]

    def release(self, block_id: int) -> None:
        if not 0 <= block_id < len(self.blocks):
            raise ValueError("invalid physical block id")
        self.blocks[block_id].unpin("logical")


@dataclass(slots=True)
class _Lease:
    team: tuple[int, ...]
    frontier: int = 0
    # One active owner per global block. Temporary old copies never enter attention.
    pages: list[PhysicalBlock] = field(default_factory=list)
    sources: dict[int, PhysicalBlock] = field(default_factory=dict)
    # Verified destinations remain inactive until the epoch changes.
    staged: dict[int, PhysicalBlock] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LeaseSnapshot:
    handle: RequestHandle
    team: tuple[int, ...]
    frontier: int
    pages: tuple[tuple[int, int], ...]
    sources: tuple[tuple[int, int, int], ...]
    staged: tuple[tuple[int, int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class PageSnapshot:
    block_size: int
    # Indexed by rank, block id. Values in generation, four counters, quarantine order.
    pools: tuple[tuple[tuple[int, int, int, int, int, bool], ...], ...]
    leases: tuple[LeaseSnapshot, ...]


class DomainPageManager:
    def __init__(self, world_size: int, blocks_per_rank: int, block_size: int):
        if block_size < 1:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        self.registry = BuddyGroupRegistry(world_size)
        self.pools = tuple(RankBlockPool(r, blocks_per_rank) for r in range(world_size))
        self._leases: dict[RequestHandle, _Lease] = {}

    def _missing(self, lease: _Lease, team: tuple[int, ...], frontier: int) -> dict[int, int]:
        """Global block index -> required rank, including changes of owner."""
        if frontier < lease.frontier:
            raise ValueError("use rollback to decrease the frontier")
        if self.registry.members(self.registry.group_id_for_team(team)) != team:
            raise ValueError("team must be canonical")
        total = (frontier + self.block_size - 1) // self.block_size
        start = len(lease.pages) if team == lease.team else 0
        missing = {}
        for index in range(start, total):
            rank, _ = block_owner_and_col(index, team, self.block_size)
            if index >= len(lease.pages) or lease.pages[index].rank != rank:
                missing[index] = rank
        return missing

    def can_reserve(
        self,
        handle: RequestHandle,
        team: tuple[int, ...],
        frontier: int,
        reuse: dict[int, PhysicalBlock] | None = None,
    ) -> bool:
        lease = self._leases.get(handle, _Lease(team))
        missing = self._missing(lease, team, frontier)
        # A recyclable hit still consumes a free page when we pin it.
        if reuse:
            for index, block in reuse.items():
                if not block.recyclable:
                    del missing[index]
        need = Counter(missing.values())
        return all(len(self.pools[r].candidates(n)) == n for r, n in need.items())

    def allocate_pages(self, missing: dict[int, int]) -> dict[int, PhysicalBlock]:
        """Reserve detached pages atomically, indexed by global block number."""
        # The single writer can preflight the entire delta before changing even
        # one generation. No other request can consume capacity between passes.
        need = Counter(missing.values())
        free = {}
        for rank, count in need.items():
            candidates = self.pools[rank].candidates(count)
            if len(candidates) != count:
                raise MemoryError(f"rank {rank} cannot allocate {count} pages")
            free[rank] = iter(candidates)
        delta = {index: next(free[rank]) for index, rank in missing.items()}
        for block in delta.values():
            block.allocate()
        return delta

    def reserve_to_frontier(
        self, handle: RequestHandle, team: tuple[int, ...], frontier: int
    ) -> None:
        lease = self._leases.get(handle, _Lease(team))
        if lease.team != team:
            raise ValueError("use redistribute to change team")
        delta = self.allocate_pages(self._missing(lease, team, frontier))
        lease.pages.extend(delta.values())
        lease.frontier = frontier
        self._leases[handle] = lease

    def redistribute(
        self,
        handle: RequestHandle,
        new_team: tuple[int, ...],
        reuse: dict[int, PhysicalBlock] | None = None,
    ) -> tuple[tuple[int, int, int, int], ...]:
        """Plan the synchronous DP prefill handoff. Preserve same-rank pages."""
        lease = self._leases[handle]
        if lease.sources:
            raise ValueError("prior handoff still pending")
        missing = self._missing(lease, new_team, lease.frontier)
        hits = reuse or {}
        if any(missing.get(i) != block.rank or block.quarantined for i, block in hits.items()):
            raise ValueError("invalid handoff replica")
        for i, block in hits.items():
            block.pin("logical")
            del missing[i]
        try:
            changes = self.allocate_pages(missing)
        except MemoryError:
            for block in hits.values():
                block.unpin("logical")
            raise
        for i, block in hits.items():
            lease.pages[i].unpin("logical")
            lease.pages[i] = block
        copies = []
        for index, dst in changes.items():
            src = lease.pages[index]
            src.pin("migration")
            src.unpin("logical")
            dst.pin("migration")
            dst.pin("io")
            lease.sources[index] = src
            lease.pages[index] = dst
            copies.append((src.rank, src.block_id, dst.rank, dst.block_id))
        lease.team = new_team
        return tuple(copies)

    def finish_redistribution(self, handle: RequestHandle) -> tuple[int, ...]:
        """Release handoff pins and identify the newly installed replicas."""
        lease = self._leases[handle]
        moved = tuple(lease.sources)
        for index, src in lease.sources.items():
            src.unpin("migration")
            dst = lease.pages[index]
            dst.unpin("migration")
            dst.unpin("io")
        lease.sources.clear()
        return moved

    def rollback(self, handle: RequestHandle, frontier: int) -> None:
        lease = self._leases[handle]
        if not 0 <= frontier <= lease.frontier:
            raise ValueError("rollback must shrink a reservation")
        keep = (frontier + self.block_size - 1) // self.block_size
        if any(index >= keep for index in lease.sources):
            raise ValueError("handoff still pending on discarded pages")
        for block in lease.pages[keep:]:
            block.unpin("logical")
        del lease.pages[keep:]
        lease.frontier = frontier

    def release(self, handle: RequestHandle) -> None:
        """Retire a synchronous request after its issued copies are quiescent."""
        if handle in self._leases:
            self.finish_redistribution(handle)
            self.rollback(handle, 0)
            del self._leases[handle]

    def block_table(self, handle: RequestHandle, rank: int) -> tuple[int, ...]:
        return tuple(b.block_id for b in self._leases[handle].pages if b.rank == rank)

    def blocks(self, handle: RequestHandle) -> tuple[PhysicalBlock, ...]:
        return tuple(self._leases[handle].pages)

    def install(
        self,
        handle: RequestHandle,
        team: tuple[int, ...],
        frontier: int,
        blocks: tuple[PhysicalBlock, ...],
    ) -> None:
        """Publish a pre-pinned prefix or migration in one page-table swap.

        The caller owns the references on both sides of this transition.
        """
        self.registry.group_id_for_team(team)
        if len(blocks) != (frontier + self.block_size - 1) // self.block_size or any(
            b.rank != team[i % len(team)] or not b.logical_ref_count or b.quarantined
            for i, b in enumerate(blocks)
        ):
            raise ValueError("invalid page-table binding")
        self._leases[handle] = _Lease(team, frontier, list(blocks))

    def active_owner(self, handle: RequestHandle, global_block_idx: int) -> int:
        return self._leases[handle].pages[global_block_idx].rank

    def stage(self, handle: RequestHandle, destinations: dict[int, PhysicalBlock]) -> None:
        """Record verified replicas while the transaction owns all their pins."""
        self._leases[handle].staged = destinations.copy()

    def resident_mask(self, handle: RequestHandle, global_block_idx: int) -> int:
        lease = self._leases[handle]
        replica = lease.sources.get(global_block_idx) or lease.staged.get(global_block_idx)
        return (1 << lease.pages[global_block_idx].rank) | (1 << replica.rank if replica else 0)

    def snapshot(self) -> PageSnapshot:
        pools = tuple(
            tuple(
                (
                    b.generation,
                    b.logical_ref_count,
                    b.io_pin_count,
                    b.migration_pin_count,
                    b.outstanding_compute_fences,
                    b.quarantined,
                )
                for b in pool.blocks
            )
            for pool in self.pools
        )
        leases = tuple(
            LeaseSnapshot(
                key,
                lease.team,
                lease.frontier,
                tuple((b.rank, b.block_id) for b in lease.pages),
                tuple((i, b.rank, b.block_id) for i, b in lease.sources.items()),
                tuple((i, b.rank, b.block_id) for i, b in lease.staged.items()),
            )
            for key, lease in sorted(self._leases.items())
        )
        return PageSnapshot(self.block_size, pools, leases)
