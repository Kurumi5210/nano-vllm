"""Single-writer reference scheduler."""

from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from time import sleep

from nano_dycp.backends.protocols import EventHandle, KVPoolBackend, PeerTransferBackend
from nano_dycp.core.types import (
    Completion,
    LogicalQueryPlan,
    MigrationChannel,
    ModelSpec,
    PeerCopyCmd,
    Placement,
    RequestHandle,
    RequestKey,
    StepPlan,
    Team,
    TransferReceipt,
)
from nano_dycp.memory.migration import MigrationState, MigrationTransaction, PromotionCostModel
from nano_dycp.memory.page_manager import DomainPageManager, PhysicalBlock
from nano_dycp.memory.prefix_dir import PrefixDirectory, PrefixLoad
from nano_dycp.memory.transfers import TransferCoordinator

from .interface import CanonicalState, EventBatch, PrefixLookup, RequestSpec, RequestState
from .planning import build_plan


def _lookup(pool: KVPoolBackend, key: RequestKey, names: tuple[str, ...]) -> PrefixLookup:
    """Admission thread. Return an immutable event even on a lookup miss."""
    try:
        hits = tuple(pool.lookup(list(names)))
        if len(hits) != len(names):
            raise ValueError("incomplete lookup")
    except (OSError, RuntimeError, ValueError):
        hits = (False,) * len(names)
    return PrefixLookup(key, names, hits)


class PythonSchedulerCore:
    """Own request progress, physical page leases and placement changes.

    Admission order is stable. A request which cannot fit the remaining budget
    or page capacity leaves both untouched for later, shorter requests.
    """

    def __init__(
        self,
        world_size: int = 1,
        spec: ModelSpec = ModelSpec(),
        *,
        blocks_per_rank: int = 128,
        max_tokens_per_rank: int = 128,
        long_threshold: int = 32,
        long_width: int | None = None,
        pre_w_uv: bool = True,
        zos_enabled: bool = False,
        kv_pool: KVPoolBackend | None = None,
        peer_transfer: PeerTransferBackend | None = None,
        prefix_caching: bool = False,
        write_through_l2: bool = False,
        migration_channel: MigrationChannel = MigrationChannel.AUTO,
        promote_threshold: int | None = None,
        max_num_seqs: int | None = None,
        also_persist_l2: bool = False,
        promotion_cost: PromotionCostModel | None = None,
        model_ver: str = "tiny",
    ) -> None:
        self.pages = DomainPageManager(world_size, blocks_per_rank, spec.block_size)
        self.registry = self.pages.registry
        self.long_width = world_size if long_width is None else long_width
        self.registry.group_id_for_team(range(self.long_width))
        if max_tokens_per_rank < 1:
            raise ValueError("token budget must be positive")
        if spec.dtype != "float32":
            raise ValueError("the reference worker uses float32")
        self.spec = spec
        self.max_tokens_per_rank = max_tokens_per_rank
        self.long_threshold = long_threshold
        self.pre_w_uv = pre_w_uv
        if max_num_seqs is not None and max_num_seqs < 1:
            raise ValueError("max_num_seqs must be positive")
        self.max_num_seqs = max_num_seqs
        self.zos_enabled = zos_enabled
        self.prefix_caching = prefix_caching
        self.write_through_l2 = write_through_l2
        self.migration_channel = MigrationChannel(migration_channel)
        self.promote_threshold = promote_threshold
        self.promotion_cost = promotion_cost
        self.also_persist_l2 = also_persist_l2
        self.prefix_dir = PrefixDirectory(model_ver, spec.block_size, spec.dtype)
        block_bytes = (
            spec.num_layers * spec.block_size * (spec.kv_lora_rank + spec.qk_rope_head_dim) * 4
        )
        self.io = TransferCoordinator(kv_pool, peer_transfer, self.prefix_dir, block_bytes)
        self.migrations: dict[RequestHandle, MigrationTransaction] = {}
        self._admitted: set[RequestHandle] = set()
        self._loads: dict[RequestHandle, PrefixLoad] = {}
        self._lookups: dict[RequestHandle, tuple[RequestKey, Future[PrefixLookup]]] = {}
        self._lookup_thread = ThreadPoolExecutor(max_workers=1)
        self._compute: dict[RequestKey, tuple[PhysicalBlock, ...]] = {}
        self._fences: dict[RequestHandle, EventHandle] = {}
        self.tick = 0
        self._requests: dict[RequestHandle, RequestState] = {}
        self._incarnations: dict[int, int] = {}
        self.outputs: dict[RequestHandle, tuple[int, ...]] = {}

    @property
    def has_pending(self) -> bool:
        return bool(self._requests)

    @property
    def waiting(self) -> bool:
        return bool(
            self.io.pending
            or self._lookups
            or self._loads
            or any(s.status != "RUNNING" for s in self._requests.values())
        )

    def _prompt_keys(self, request: RequestSpec) -> tuple[str, ...]:
        return self.prefix_dir.keys(request.prompt_token_ids, len(request.prompt_token_ids))

    def _placement(self, request: RequestSpec) -> tuple[Placement, Team]:
        team = request.target_team
        if team is not None:
            self.registry.group_id_for_team(team)
        home = request.home_rank
        if home is None:
            load = [0] * self.registry.world_size
            for state in self._requests.values():
                load[state.placement.home_rank] += 1
            if team is None and self.prefix_caching:
                width = (
                    self.long_width if len(request.prompt_token_ids) >= self.long_threshold else 1
                )
                keys = self._prompt_keys(request)
                candidates = (t for t in self.registry.groups if len(t) == width)
                team = max(
                    candidates,
                    key=lambda t: (self.prefix_dir.score(keys, t), -min(load[r] for r in t)),
                )
            home = min(team or range(self.registry.world_size), key=load.__getitem__)
        self.registry.group_id_for_team((home,))
        if team is None:
            width = self.long_width if len(request.prompt_token_ids) >= self.long_threshold else 1
            start = (home // width) * width
            team = tuple(range(start, start + width))
        if home not in team:
            raise ValueError("home rank must be a member of the decode team")
        return Placement(0, home, (home,), moe_mode=request.moe_mode), team

    def submit(self, request: RequestSpec) -> RequestHandle:
        rid = request.request_id
        prev = self._incarnations.get(rid, 0)
        current = self._requests.get(RequestHandle(rid, prev))
        if current is not None and not current.aborted:
            raise ValueError("request id is already active")
        if any(t < 0 or t >= self.spec.vocab_size for t in request.prompt_token_ids):
            raise ValueError("prompt token outside vocabulary")
        placement, team = self._placement(request)
        handle = RequestHandle(rid, prev + 1)
        self._incarnations[rid] = handle.incarnation
        self._requests[handle] = RequestState(handle, request, placement, team)
        if self.prefix_caching and self.io.pool is not None:
            keys = self._prompt_keys(request)
            if keys:
                # The network operation owns no mutable scheduler state. Only
                # advance() consumes its result, in stable admission order.
                key = RequestKey(*handle, placement.epoch, self.tick)
                self._lookups[handle] = (
                    key,
                    self._lookup_thread.submit(_lookup, self.io.pool, key, keys),
                )
        return handle

    def abort(self, handle: RequestHandle) -> None:
        state = self._requests.get(handle)
        if state is None:
            return
        if state.pending is None and not state.handoff:
            self._release(handle)
        else:
            # The old worker may still write these pages. Only its matching
            # completion can retire the lease, even after the id is reused.
            self._requests[handle] = replace(state, aborted=True)

    def _release(self, handle: RequestHandle) -> None:
        txn = self.migrations.get(handle)
        if txn is not None:
            txn.rollback(self.pages, self.io)
        self._loads.pop(handle, None)
        lookup = self._lookups.pop(handle, None)
        if lookup is not None:
            lookup[1].cancel()
        self._fences.pop(handle, None)
        self._admitted.discard(handle)
        self.pages.release(handle)
        del self._requests[handle]

    def record_fence(self, key: RequestKey, fence: EventHandle) -> None:
        if key in self._compute:
            self._fences[key.handle] = fence

    def _publish(
        self,
        state: RequestState,
        query: LogicalQueryPlan,
        frontier: int,
        generated: tuple[int, ...],
        moved: tuple[int, ...],
    ) -> None:
        if not (self.prefix_caching or self.write_through_l2):
            return
        b = self.spec.block_size
        start = state.committed_kv_frontier // b
        if frontier // b <= start and not moved:
            return
        keys = self.prefix_dir.keys(state.spec.prompt_token_ids + generated, frontier)
        blocks = self.pages.blocks(state.handle)
        # Existing immutable replicas only need a new L1 binding.
        for i in moved:
            if i < start:
                self.prefix_dir.publish(keys[i], blocks[i])
        for i in range(start, len(keys)):
            name = keys[i]
            self.prefix_dir.publish(name, blocks[i])
            if self.write_through_l2 and not self.prefix_dir.available(name):
                self.io.put(query.key, name, blocks[i])

    def _complete(self, event: Completion) -> None:
        handle = event.key.handle
        state = self._requests.get(handle)
        if state is None or state.pending is None:
            return
        query = state.pending
        if query.key != event.key or event.rank != state.placement.home_rank:
            return
        if not state.aborted:
            if event.status != "ok":
                raise RuntimeError(f"worker failed for {event.key}")
            emitted = len(event.token_ids)
            if query.sample:
                limit = 1 if query.is_prefill else min(query.remaining_tokens, query.q_len)
                if not 1 <= emitted <= limit or not 0 <= event.accepted_count <= len(
                    query.spec_tokens
                ):
                    raise ValueError("invalid verification result")
                if emitted != event.accepted_count + 1 and not (
                    emitted == event.accepted_count and event.token_ids[-1] == query.eos_token_id
                ):
                    raise ValueError("emitted length disagrees with accepted draft count")
                if (
                    event.token_ids[: event.accepted_count]
                    != query.spec_tokens[: event.accepted_count]
                ):
                    raise ValueError("invalid accepted draft prefix")
            elif emitted or event.accepted_count:
                raise ValueError("partial prefill cannot sample")
            if len(event.draft_tokens) > query.draft_width:
                raise ValueError("completion exceeds draft width")
        for block in self._compute.pop(query.key):
            block.unpin("compute")
        moved = self.pages.finish_redistribution(handle)
        if state.aborted:
            # An abort may arrive between scheduling the following window
            # and retiring this one. Keep its lease until its own completion.
            if state.following is None:
                self._release(handle)
            else:
                self._requests[handle] = replace(state, pending=state.following, following=None)
            return

        generated = state.generated + event.token_ids
        frontier = state.committed_kv_frontier + (query.q_len if query.is_prefill else emitted)
        self._publish(state, query, frontier, generated, moved)
        if len(generated) == state.spec.max_new_tokens or (
            generated and generated[-1] == state.spec.eos_token_id
        ):
            self.outputs[handle] = generated
            self._release(handle)
            return

        # The following forward has already used the corrected addresses.
        # Rebase its reservation, retaining exactly that in-flight window.
        following = state.following
        reserved = frontier
        if following is not None:
            reserved += following.q_len
            following = replace(
                following,
                committed_kv_frontier=frontier,
                reserved_kv_frontier=reserved,
                remap_key=None,
            )
        self.pages.rollback(handle, reserved)
        self._requests[handle] = replace(
            state,
            pending=following,
            following=None,
            committed_kv_frontier=frontier,
            reserved_kv_frontier=reserved,
            generated=generated,
            draft_tokens=event.draft_tokens,
        )

    def _finish_copy(self, receipt: TransferReceipt) -> None:
        """Retire a copy-only handoff once every destination is ready."""
        handle = receipt.key.handle
        state = self._requests.get(handle)
        if state is None:
            return
        for cmd in state.handoff:
            if (cmd.key, cmd.src_block, cmd.dst_generation) != (
                receipt.key,
                receipt.ticket,
                receipt.dst_generation,
            ):
                continue
            if (
                receipt.status != "ok"
                or receipt.expected_bytes != cmd.expected_bytes
                or receipt.actual_bytes != cmd.expected_bytes
            ):
                raise RuntimeError("incomplete synchronous handoff")
            remaining = tuple(c for c in state.handoff if c != cmd)
            self._requests[handle] = replace(state, handoff=remaining)
            if not remaining:
                moved = self.pages.finish_redistribution(handle)
                if state.aborted:
                    self._release(handle)
                elif self.prefix_caching:
                    keys = self.prefix_dir.keys(
                        state.spec.prompt_token_ids, state.committed_kv_frontier
                    )
                    blocks = self.pages.blocks(handle)
                    for i in moved:
                        if i < len(keys):
                            self.prefix_dir.publish(keys[i], blocks[i])
            return

    def retire(self, events: EventBatch) -> None:
        """Consume immutable events in order, on the scheduler thread only."""
        for result in events.lookups:
            pending = self._lookups.get(result.key.handle)
            if pending is None or pending[0] != result.key:
                continue
            del self._lookups[result.key.handle]
            for name, hit in zip(result.names, result.hits, strict=True):
                entry = self.prefix_dir.entries.get(name)
                if entry is None or entry.l2_state != "PUTTING":
                    self.prefix_dir.set_l2(name, "AVAILABLE" if hit else "UNKNOWN")
        for receipt in events.pool_receipts:
            self.io.receive(False, receipt)
        for receipt in events.peer_receipts:
            self.io.receive(True, receipt)
        for receipt in events.receipts:
            self._finish_copy(receipt)
        for completion in events.completions:
            self._complete(completion)

    def _peak_pages(self, state: RequestState) -> Counter[int]:
        """Bound the DP and CP footprints without allocating future pages.

        With no preemption in the synchronous scheduler, filling the pool with
        prompts can strand every request at its next decode block boundary.
        """
        b = self.spec.block_size
        n = len(state.spec.prompt_token_ids)
        home = state.placement.home_rank
        peak: Counter[int] = Counter()
        # A full striped hit can be larger than the DP home. It needs
        # only the team's decode footprint, even while its GETs are pending.
        cached = state.prefix_blocks
        if self.prefix_caching and not cached and not state.generated:
            if state.handle in self._loads:
                cached = len(self._loads[state.handle].keys)
            elif state.handle not in self._admitted and n % b <= 1:
                keys = self._prompt_keys(state.spec)
                if self.prefix_dir.covers(keys, state.decode_team):
                    cached = len(keys)
        if (not state.generated or state.placement.target_team != state.decode_team) and (
            not cached or cached * b < n - 1
        ):
            peak[home] = (n + b - 1) // b
        if state.spec.max_new_tokens > 1 or self.prefix_caching:
            # The final sample is never fed back into the model.
            blocks = (n + state.spec.max_new_tokens - 1 + b - 1) // b
            rounds, tail = divmod(blocks, len(state.decode_team))
            for i, rank in enumerate(state.decode_team):
                peak[rank] = max(peak[rank], rounds + (i < tail))
        return peak

    def _fits(self, peak: Counter[int], usage: Counter[int]) -> bool:
        return all(usage[r] + count <= len(self.pages.pools[r].blocks) for r, count in peak.items())

    def _usage(self, exclude: RequestHandle | None = None) -> Counter[int]:
        usage: Counter[int] = Counter()
        for handle in self._admitted:
            if handle != exclude:
                usage.update(self._peak_pages(self._requests[handle]))
        return usage

    def promote(
        self,
        handle: RequestHandle,
        team: Team,
        *,
        channel: MigrationChannel | None = None,
        also_persist_l2: bool | None = None,
    ) -> MigrationTransaction:
        state = self._requests[handle]
        gid = self.registry.group_id_for_team(team)
        if (
            self.registry.members(gid) != team
            or len(team) <= 1
            or state.placement.home_rank not in team
            or len(state.placement.target_team) != 1
            or state.status != "RUNNING"
            or state.aborted
            or not (state.generated or (state.pending and state.pending.sample))
        ):
            raise ValueError(
                "promotion requires an active DP decode and a Buddy team containing home"
            )
        txn = MigrationTransaction(
            handle,
            team,
            channel or self.migration_channel,
            self.also_persist_l2 if also_persist_l2 is None else also_persist_l2,
        )
        self.migrations[handle] = txn
        self._requests[handle] = replace(state, status=txn.state.value)
        return txn

    def _progress_migrations(self) -> None:
        for handle, state in self._requests.items():
            if state.aborted:
                continue
            txn = self.migrations.get(handle)
            if (
                txn is None
                and (self.promote_threshold is not None or self.promotion_cost is not None)
                and self.long_width > 1
                and state.generated
                and len(state.decode_team) == 1
                and state.committed_kv_frontier >= (self.promote_threshold or 0)
            ):
                remaining = state.spec.max_new_tokens - len(state.generated)
                if self.promotion_cost is None or self.promotion_cost.profitable(
                    remaining, self.migration_channel
                ):
                    start = state.placement.home_rank // self.long_width * self.long_width
                    txn = self.promote(handle, tuple(range(start, start + self.long_width)))
            if txn is not None and txn.state != MigrationState.RUNNING:
                if txn.state == MigrationState.EPOCH_COMMIT:
                    # A different migration or admission may have claimed a
                    # peer's future capacity while these copies were in flight.
                    peak = self._peak_pages(replace(state, decode_team=txn.team))
                    if not self._fits(peak, self._usage(handle)):
                        txn.rollback(self.pages, self.io)
                state = txn.advance(
                    state, self.pages, self.prefix_dir, self.io, self.tick, self._fences.get(handle)
                )
                self._requests[handle] = replace(state, status=txn.state.value)

    def _poll_io(self) -> EventBatch:
        if self._lookups and not any(f.done() for _, f in self._lookups.values()):
            # Give the admission thread a turn even when all ranks are idle.
            sleep(0)
        return EventBatch(
            lookups=tuple(f.result() for _, f in self._lookups.values() if f.done()),
            pool_receipts=tuple(self.io.pool.poll()) if self.io.pool is not None else (),
            peer_receipts=tuple(self.io.peer.poll()) if self.io.peer is not None else (),
        )

    def _progress_prefixes(self) -> None:
        for handle, load in list(self._loads.items()):
            if load.complete:
                self._loaded(self._requests[handle], load)

    def _loaded(self, state: RequestState, load: PrefixLoad) -> RequestState:
        handle = state.handle
        self._loads.pop(handle, None)
        frontier = load.verified * self.spec.block_size
        self.pages.rollback(handle, frontier)
        for name, block in zip(load.keys[: load.verified], self.pages.blocks(handle), strict=True):
            self.prefix_dir.publish(name, block)
        # If only the final prompt row remains, run it as a single target
        # decode over the sharded context. Longer misses still prefill in DP.
        committed = min(frontier, len(state.spec.prompt_token_ids) - 1)
        state = replace(
            state,
            status="RUNNING",
            committed_kv_frontier=committed,
            reserved_kv_frontier=frontier,
            prefix_blocks=load.verified,
        )
        self._requests[handle] = state
        return state

    def _start_prefix(self, state: RequestState) -> RequestState:
        handle = state.handle
        placement = replace(state.placement, target_team=state.decode_team)
        key = RequestKey(*handle, placement.epoch, self.tick)
        load = self.prefix_dir.load(
            key, self._prompt_keys(state.spec), state.decode_team, self.pages, self.io
        )
        if not load.keys:
            return state
        self._admitted.add(handle)
        state = replace(
            state,
            status="LOADING_KV",
            placement=placement,
            reserved_kv_frontier=len(load.keys) * self.spec.block_size,
        )
        self._requests[handle] = state
        self._loads[handle] = load
        return self._loaded(state, load) if load.complete else state

    def _candidate(self, state: RequestState, hint: Completion | None) -> LogicalQueryPlan | None:
        spec, placement = state.spec, state.placement
        frontier = state.committed_kv_frontier
        generated, drafts = state.generated, state.draft_tokens
        remap = None
        pending = state.pending
        if pending is not None:
            if (
                not self.zos_enabled
                or state.following is not None
                or hint is None
                or hint.key != pending.key
                or hint.rank != placement.home_rank
                or hint.key.prev_tick != self.tick - 1
                or hint.status != "ok"
            ):
                return None
            generated += hint.token_ids
            drafts = hint.draft_tokens
            if len(generated) >= spec.max_new_tokens or (
                generated and generated[-1] == spec.eos_token_id
            ):
                return None
            if pending.is_prefill:
                # Prefill advances by a known chunk, independent of acceptance.
                frontier += pending.q_len
            else:
                remap = pending.key
        remaining = spec.max_new_tokens - len(generated)
        n = len(spec.prompt_token_ids)
        replay = state.prefix_blocks * self.spec.block_size == n and not generated
        if not generated:
            tokens = spec.prompt_token_ids[frontier : frontier + self.max_tokens_per_rank]
            sample = frontier + len(tokens) == n
            prefill = not (state.prefix_blocks and n - frontier == 1)
            team = (placement.home_rank,) if prefill else state.decode_team
        else:
            prefill = False
            team = state.decode_team
            window = min(remaining, self.max_tokens_per_rank)
            tokens = (generated[-1], *drafts[: window - 1])
            sample = True
        if team != placement.target_team:
            if pending is not None:
                # Neither change owners nor copy pages under a pending writer.
                return None
            placement = replace(placement, epoch=placement.epoch + 1, target_team=team)
        reserve = frontier + len(tokens)
        if remap is not None:
            assert pending is not None
            reserve += pending.q_len
        key = RequestKey(*state.handle, placement.epoch, self.tick)
        return LogicalQueryPlan(
            key,
            placement,
            tokens,
            frontier,
            reserve,
            is_prefill=prefill,
            sample=sample,
            draft_width=spec.draft_tokens,
            remaining_tokens=remaining,
            eos_token_id=spec.eos_token_id,
            rng_seed=spec.rng_seed,
            remap_key=remap,
            read_only_kv=replay,
        )

    def _replicas(self, state: RequestState, team: Team) -> dict[int, PhysicalBlock]:
        """Use the original striped pages again after DP suffix recomputation."""
        if not self.prefix_caching or state.placement.target_team == team:
            return {}
        keys = self.prefix_dir.keys(state.spec.prompt_token_ids, state.committed_kv_frontier)
        hits = {}
        for i, name in enumerate(keys):
            rank = team[i % len(team)]
            if self.pages.active_owner(state.handle, i) != rank:
                block = self.prefix_dir.local(name, rank)
                if block is not None:
                    hits[i] = block
        return hits

    def _handoff(
        self,
        query: LogicalQueryPlan,
        reuse: dict[int, PhysicalBlock],
    ) -> list[PeerCopyCmd]:
        moves = self.pages.redistribute(query.key.handle, query.placement.target_team, reuse)
        return [
            PeerCopyCmd(
                query.key,
                src,
                old,
                self.pages.pools[src].blocks[old].generation,
                dst,
                new,
                self.pages.pools[dst].blocks[new].generation,
                self.io.block_bytes,
            )
            for src, old, dst, new in moves
        ]

    def advance(
        self, events: EventBatch = EventBatch(), *, overlap: EventBatch = EventBatch()
    ) -> StepPlan:
        """Issue one immutable tick. Overlap supplies inputs, never commits."""
        self.retire(events)
        self.tick += 1
        self.retire(self._poll_io())
        self._progress_prefixes()
        self._progress_migrations()
        hints = {c.key: c for c in overlap.completions}
        budget = [self.max_tokens_per_rank] * self.registry.world_size
        scheduled = []
        copies = []
        usage = self._usage()
        for handle, state in self._requests.items():
            if (
                state.status != "RUNNING"
                or state.handoff
                or state.aborted
                or handle in self._lookups
            ):
                continue
            new = handle not in self._admitted
            if new:
                if self.max_num_seqs is not None and len(self._admitted) >= self.max_num_seqs:
                    continue
                peak = self._peak_pages(state)
                if not self._fits(peak, usage):
                    continue
                if self.prefix_caching:
                    try:
                        state = self._start_prefix(state)
                    except MemoryError:
                        continue
                    if handle in self._admitted:
                        usage.update(peak)
                        new = False
                    if state.status == "LOADING_KV":
                        continue

            hint = hints.get(state.pending.key) if state.pending else None
            query = self._candidate(state, hint)
            if query is None:
                continue
            team = query.placement.target_team
            if any(budget[r] < query.q_len for r in team):
                continue
            # A rolled-back DMA may still be reading the source tail.
            if (
                state.pending is None
                and state.committed_kv_frontier % self.spec.block_size
                and not query.read_only_kv
                and self.pages.blocks(handle)[
                    state.committed_kv_frontier // self.spec.block_size
                ].io_pin_count
            ):
                continue
            reuse = self._replicas(state, team)
            if not self.pages.can_reserve(handle, team, query.reserved_kv_frontier, reuse):
                # A pinned DP source can be the only freeable page for the next token.
                if (
                    len(team) == 1
                    or state.placement.target_team == team
                    or not self.pages.can_reserve(handle, team, query.committed_kv_frontier, reuse)
                ):
                    continue
                moves = self._handoff(query, reuse)
                state = replace(state, placement=query.placement, handoff=tuple(moves))
                self._requests[handle] = state
                copies.extend(moves)
                if moves or not self.pages.can_reserve(handle, team, query.reserved_kv_frontier):
                    continue
            if new:
                usage.update(peak)
                self._admitted.add(handle)
            if state.placement.target_team != team:
                copies.extend(self._handoff(query, reuse))
            self.pages.reserve_to_frontier(handle, team, query.reserved_kv_frontier)
            # Pin this exact generation set. A later reservation can extend
            # the physical table before this tick reaches postprocessing.
            self._compute[query.key] = self.pages.blocks(handle)
            for block in self._compute[query.key]:
                block.pin("compute")
            for rank in team:
                budget[rank] -= query.q_len
            self._requests[handle] = replace(
                state,
                placement=query.placement,
                pending=state.pending or query,
                following=query if state.pending else None,
                reserved_kv_frontier=query.reserved_kv_frontier,
            )
            scheduled.append(query)
        return build_plan(
            self.tick, tuple(scheduled), tuple(copies), self.pages, self.spec, self.pre_w_uv
        )

    def drain_io(self) -> None:
        """Retire chained transfers and confirm quiescence on the single writer."""
        self.io.drain()
        self._progress_prefixes()

    def close(self) -> None:
        for handle in list(self._requests):
            self.abort(handle)
        self._lookup_thread.shutdown(cancel_futures=True)
        self.drain_io()

    def drain(self) -> StepPlan:
        """Issue a final empty tick when all outstanding work has retired."""
        return self.advance()

    def snapshot(self) -> CanonicalState:
        return CanonicalState(
            self.tick,
            tuple(self._requests.values()),
            tuple(sorted(self._incarnations.items())),
            tuple(sorted(self.outputs.items())),
            self.pages.snapshot(),
        )
