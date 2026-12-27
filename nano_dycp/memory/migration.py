"""Single-writer DP to Buddy CP promotion, independent of the data channel."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING

from nano_dycp.core.types import MigrationChannel, RequestHandle, RequestKey, Team

if TYPE_CHECKING:
    from nano_dycp.backends.protocols import EventHandle
    from nano_dycp.scheduler.interface import RequestState

    from .page_manager import DomainPageManager, PhysicalBlock
    from .prefix_dir import PrefixDirectory
    from .transfers import TransferCoordinator


class MigrationState(StrEnum):
    DRAINING = "DRAINING"
    SNAPSHOT = "SNAPSHOT"
    TRANSFERRING = "TRANSFERRING"
    EPOCH_COMMIT = "EPOCH_COMMIT"
    RUNNING = "RUNNING"


@dataclass(frozen=True, slots=True)
class PromotionCostModel:
    """Predicted step and pause times in the same units, for the target width."""

    dp_step: float
    cp_step: float
    migration: Mapping[MigrationChannel, float]

    def profitable(self, remaining: int, channel: MigrationChannel) -> bool:
        return remaining * (self.dp_step - self.cp_step) > self.migration[channel]


class MigrationTransaction:
    """Keep the original DP lease active until every moved page is verified.

    The scheduler drives transitions and dispatches receipts on its own thread.
    A destination reservation owns one logical reference, transferred to the
    new lease on commit or returned on rollback. Draft state stays at home.
    """

    def __init__(
        self,
        handle: RequestHandle,
        team: Team,
        channel: MigrationChannel = MigrationChannel.AUTO,
        also_persist_l2: bool = False,
    ) -> None:
        self.handle = handle
        self.team = team
        self.channel = MigrationChannel(channel)
        self.also_persist_l2 = also_persist_l2
        self.state = MigrationState.DRAINING
        self.history = [self.state]
        self.failed = False
        self.compute_fence: EventHandle | None = None
        self.frontier = 0
        self.kept: tuple[int, ...] = ()
        self.sources: tuple[PhysicalBlock, ...] = ()
        self.generations: tuple[int, ...] = ()
        self.destinations: dict[int, PhysicalBlock] = {}
        self._prefixes: tuple[str, ...] = ()
        self._epoch = 0
        self._remaining = 0
        self._persist: list[int] = []
        self._staging_key: RequestKey | None = None

    def _enter(self, state: MigrationState) -> None:
        self.state = state
        self.history.append(state)

    def _snapshot(
        self,
        request: RequestState,
        pages: DomainPageManager,
        directory: PrefixDirectory,
    ) -> None:
        home = request.placement.home_rank
        gid = pages.registry.group_id_for_team(self.team)
        if (
            len(self.team) <= 1
            or pages.registry.members(gid) != self.team
            or home not in self.team
            or request.placement.target_team != (home,)
        ):
            raise ValueError("promotion requires DP and a canonical Buddy team containing home")
        self._epoch = request.placement.epoch
        self.frontier = request.committed_kv_frontier
        self.sources = pages.blocks(self.handle)
        if len(self.sources) != (self.frontier + pages.block_size - 1) // pages.block_size:
            raise ValueError("speculative pages remain after draining")
        if self.frontier % pages.block_size and self.sources[-1].logical_ref_count != 1:
            raise ValueError("a mutable partial tail requires exclusive ownership")
        self._prefixes = directory.keys(
            request.spec.prompt_token_ids + request.generated, self.frontier
        )
        self.generations = tuple(block.generation for block in self.sources)
        self.kept = tuple(range(self.team.index(home), len(self.sources), len(self.team)))
        for src in self.sources:
            src.pin("migration")
        self._enter(MigrationState.SNAPSHOT)

    def _reserve(self, pages: DomainPageManager, directory: PrefixDirectory) -> dict[int, int]:
        """Protect all local hits before first-fit can recycle one for a miss."""
        misses = {}
        for index, src in enumerate(self.sources):
            rank = self.team[index % len(self.team)]
            if rank == src.rank:
                continue
            hit = (
                directory.local(self._prefixes[index], rank)
                if index < len(self._prefixes)
                else None
            )
            if hit is None:
                misses[index] = rank
                continue
            hit.pin("logical")
            hit.pin("migration")
            self.destinations[index] = hit
        for index, dst in pages.allocate_pages(misses).items():
            dst.pin("migration")
            self.destinations[index] = dst
        return misses

    def _received(self, ok: bool) -> None:
        self._remaining -= 1
        if not ok:
            self.failed = True

    def _transfer(
        self,
        index: int,
        key: RequestKey,
        directory: PrefixDirectory,
        io: TransferCoordinator,
    ) -> None:
        src, dst = self.sources[index], self.destinations[index]
        full = index < len(self._prefixes)
        # A private single-use relay object can carry the tail, but can never
        # be found by prefix lookup or persisted as a committed prefix.
        name = (
            self._prefixes[index]
            if full
            else (
                f"migration/{key.request_id}/{key.incarnation}/"
                f"{key.placement_epoch}/{key.prev_tick}/{index}"
            )
        )
        warm = full and io.pool is not None and directory.available(name)
        direct = self.channel == MigrationChannel.P2P_DIRECT or (
            self.channel == MigrationChannel.AUTO
            and not warm
            and io.peer is not None
            and io.peer.can_direct_transfer(src.rank, dst.rank)
        )
        if direct:
            if io.peer is None:
                self._received(False)
                return
            if full and not warm and self.also_persist_l2 and io.pool is not None:
                self._persist.append(index)
            io.copy(key, src, dst, self._received)
            return
        if io.pool is None:
            self._received(False)
            return

        # The coordinator holds IO pins on each DMA endpoint. Protect its
        # counterpart during each relay hop as well, including a warm GET.
        def fetched(ok: bool) -> None:
            src.unpin("io")
            self._received(ok)

        def fetch() -> None:
            src.pin("io")
            io.get(key, name, dst, fetched)

        def uploaded(ok: bool) -> None:
            dst.unpin("io")
            if ok and self.state == MigrationState.TRANSFERRING:
                fetch()
            else:
                self._received(False)

        if warm:
            fetch()
        else:
            if not full:
                self._staging_key = key
            dst.pin("io")
            io.put(key, name, src, uploaded, publish=full)

    def _finish(self, pages: DomainPageManager) -> None:
        if self.failed and self.state == MigrationState.EPOCH_COMMIT:
            pages.stage(self.handle, {})
        for index, dst in self.destinations.items():
            dst.unpin("migration")
            (dst if self.failed else self.sources[index]).unpin("logical")
        for src in self.sources:
            src.unpin("migration")
        self._enter(MigrationState.RUNNING)

    def rollback(self, pages: DomainPageManager, io: TransferCoordinator) -> None:
        """Abandon the staged epoch while preserving every outstanding DMA pin."""
        if self.state == MigrationState.RUNNING:
            return
        self.failed = True
        if self._staging_key is not None:
            io.cancel_staging(self._staging_key)
        self._finish(pages)

    def advance(
        self,
        state: RequestState,
        pages: DomainPageManager,
        directory: PrefixDirectory,
        io: TransferCoordinator,
        tick: int,
        compute_fence: EventHandle | None,
    ) -> RequestState:
        """Advance at most one state. Pending work never blocks another request."""
        if state.handle != self.handle:
            raise ValueError("migration belongs to a different request incarnation")
        if self.state == MigrationState.RUNNING:
            return state
        if state.aborted:
            self.rollback(pages, io)
            return state
        if state.pending is not None or state.handoff:
            return state
        if self.state == MigrationState.DRAINING:
            if compute_fence is not None:
                self.compute_fence = compute_fence
            if self.compute_fence is None or self.compute_fence.query():
                self._snapshot(state, pages, directory)
                return replace(state, draft_tokens=())
            return state

        key = RequestKey(*self.handle, self._epoch, tick)
        if self.state == MigrationState.SNAPSHOT:
            try:
                misses = self._reserve(pages, directory)
            except MemoryError:
                self.rollback(pages, io)
                return state
            self._enter(MigrationState.TRANSFERRING)
            self._remaining = len(misses)
            for index in misses:
                self._transfer(index, key, directory, io)
            return state

        if self.state == MigrationState.TRANSFERRING:
            if self._remaining == 0:
                if self.failed:
                    self._finish(pages)
                else:
                    pages.stage(self.handle, self.destinations)
                    self._enter(MigrationState.EPOCH_COMMIT)
            return state

        # All IO receipts have been verified. The single writer swaps the
        # compacted page tables and placement together, before any scheduling.
        if (
            state.placement.epoch != self._epoch
            or state.committed_kv_frontier != self.frontier
            or tuple(src.generation for src in self.sources) != self.generations
        ):
            self.rollback(pages, io)
            return state
        blocks = tuple(self.destinations.get(i, src) for i, src in enumerate(self.sources))
        placement = replace(state.placement, epoch=self._epoch + 1, target_team=self.team)
        pages.install(self.handle, self.team, self.frontier, blocks)
        for i, name in enumerate(self._prefixes):
            directory.publish(name, blocks[i])
        for index in self._persist:
            io.put(key, self._prefixes[index], self.sources[index])
        self._finish(pages)
        return replace(state, placement=placement, decode_team=self.team)
