"""Deterministic scheduler interchange primitives.

Plan v1 uses little-endian, unaligned fixed-width fields. A header and W
absolute u32 rank offsets precede the rank sections and the schedule section.
Vectors have a u32 element count, strings a u32 UTF-8 byte count. The format
requires neither object references nor a Python type registry to decode.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Sequence
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, TypeAlias

from .collective import BuddyGroupRegistry, CollectiveOp, CollectiveSchedule
from .types import (
    Completion,
    LogicalQueryPlan,
    PeerCopyCmd,
    Placement,
    RankPlan,
    RequestKey,
    StepPlan,
    TransferGetCmd,
    TransferPutCmd,
)


def chain_block_hash(previous_hash: int, token_ids: Sequence[int], block_size: int) -> int:
    """BLAKE2b-64 over LE u64 parent (initially 0) followed by B LE u32s."""
    if block_size <= 0 or len(token_ids) != block_size:
        raise ValueError("hashing requires one complete block")
    data = struct.pack(f"<Q{block_size}I", previous_hash, *token_ids)
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def prefix_key(model_ver: str, block_size: int, dtype: str, hash64: int) -> str:
    if block_size <= 0 or not 0 <= hash64 < 1 << 64:
        raise ValueError("invalid block size or hash")
    return f"dycp-v1/{model_ver}/b{block_size}-pa-{dtype}/target/{hash64:016x}"


def committed_prefix_keys(
    model_ver: str, block_size: int, dtype: str, tokens: Sequence[int], committed_frontier: int
) -> tuple[str, ...]:
    """Ignore the partial tail and all speculative rows beyond the commit."""
    if block_size <= 0 or not 0 <= committed_frontier <= len(tokens):
        raise ValueError("invalid block size or committed frontier")
    keys = []
    parent = 0
    for stop in range(block_size, committed_frontier + 1, block_size):
        parent = chain_block_hash(parent, tokens[stop - block_size : stop], block_size)
        keys.append(prefix_key(model_ver, block_size, dtype, parent))
    return tuple(keys)


@dataclass(frozen=True, slots=True)
class StateSnapshot:
    """Canonical JSON for debugging and full-state differential comparisons."""

    state: object

    def to_bytes(self) -> bytes:
        value = self.state
        if is_dataclass(value) and not isinstance(value, type):
            value = asdict(value)
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")


def serialize_snapshot(state: object) -> bytes:
    return StateSnapshot(state).to_bytes()


ABI_VERSION = 1
_HEADER = struct.Struct("<4sIIQIII")


@dataclass(frozen=True, slots=True)
class PlanHeader:
    abi_version: int
    total_bytes: int
    tick: int
    world_size: int
    rank_offsets: tuple[int, ...]
    schedule_offset: int

    def __post_init__(self) -> None:
        w = self.world_size
        if self.abi_version != ABI_VERSION or w <= 0 or w & (w - 1):
            raise ValueError("unsupported plan version or world size")
        offsets = (*self.rank_offsets, self.schedule_offset, self.total_bytes)
        if (
            len(self.rank_offsets) != w
            or offsets[0] != _HEADER.size + 4 * w
            or any(a >= b for a, b in zip(offsets, offsets[1:]))
        ):
            raise ValueError("invalid plan section offsets")

    def pack(self) -> bytes:
        return _HEADER.pack(
            b"DYCP",
            self.abi_version,
            self.total_bytes,
            self.tick,
            self.world_size,
            _HEADER.size,
            self.schedule_offset,
        ) + struct.pack(f"<{self.world_size}I", *self.rank_offsets)

    @classmethod
    def unpack(cls, data: bytes) -> PlanHeader:
        if len(data) < _HEADER.size:
            raise ValueError("truncated plan header")
        magic, version, total, tick, w, directory, schedule = _HEADER.unpack_from(data)
        if magic != b"DYCP" or directory != _HEADER.size or len(data) < directory + 4 * w:
            raise ValueError("invalid plan header")
        offsets = struct.unpack_from(f"<{w}I", data, directory)
        return cls(version, total, tick, w, offsets, schedule)


class _Writer(bytearray):
    def put(self, fmt: str, *values: int) -> None:
        self.extend(struct.pack("<" + fmt, *values))

    def vector(self, items: tuple[int, ...]) -> None:
        self.put(f"I{len(items)}i", len(items), *items)

    def text(self, value: str) -> None:
        encoded = value.encode("utf-8")
        self.put("I", len(encoded))
        self.extend(encoded)

    def key(self, key: RequestKey) -> None:
        self.put("qqqqB", *key[:4], int(key.model_role == "draft"))


class _Reader:
    def __init__(self, data: memoryview):
        self.data = data
        self.offset = 0

    def get(self, fmt: str) -> tuple[Any, ...]:
        layout = struct.Struct("<" + fmt)
        if self.offset + layout.size > len(self.data):
            raise ValueError("truncated plan section")
        fields = layout.unpack_from(self.data, self.offset)
        self.offset += layout.size
        return fields

    def count(self) -> int:
        count: int = self.get("I")[0]
        return count

    def vector(self) -> tuple[int, ...]:
        return self.get(f"{self.count()}i")

    def text(self) -> str:
        encoded: bytes = self.get(f"{self.count()}s")[0]
        return encoded.decode("utf-8")

    def key(self) -> RequestKey:
        request, incarnation, epoch, tick, role = self.get("qqqqB")
        if role > 1:
            raise ValueError("invalid model role")
        return RequestKey(request, incarnation, epoch, tick, "draft" if role else "target")

    def finish(self) -> None:
        if self.offset != len(self.data):
            raise ValueError("trailing data in plan section")


def pack_completions(tick: int, completions: tuple[Completion, ...]) -> bytes:
    """One independently framed reply per rank, including idle ranks."""
    out = _Writer(b"DONE")
    out.put("IQI", ABI_VERSION, tick, len(completions))
    for event in completions:
        out.key(event.key)
        out.put("IIIQ", event.rank, event.accepted_count, event.op_id, event.verified_bytes)
        out.text(event.status)
        out.vector(event.token_ids)
        out.vector(event.draft_tokens)
    return bytes(out)


def unpack_completions(data: bytes, tick: int, rank: int) -> tuple[Completion, ...]:
    inp = _Reader(memoryview(data))
    if inp.get("4sIQ") != (b"DONE", ABI_VERSION, tick):
        raise ValueError("unexpected completion header")
    events = []
    for _ in range(inp.count()):
        key = inp.key()
        source, accepted, op_id, verified = inp.get("IIIQ")
        if source != rank or key.prev_tick != tick:
            raise ValueError("completion belongs to a different rank or tick")
        status = inp.text()
        events.append(
            Completion(key, rank, accepted, inp.vector(), inp.vector(), op_id, status, verified)
        )
    inp.finish()
    return tuple(events)


# Placement uses Buddy IDs, with no implicit assumption about the home rank.
_PLACEMENT = "qIIIB"
# The low bit of the sample byte retains the original v1 encoding.
_QUERY = "QQ??BIQ?iq?"
_RANK = "III?"
_COPY = "IIQIIQQ"
_TRANSFER = "IIQQ"
_OP = "QiiIIi"
_Transfer: TypeAlias = PeerCopyCmd | TransferGetCmd | TransferPutCmd


def _write_query(out: _Writer, q: LogicalQueryPlan, groups: BuddyGroupRegistry) -> None:
    out.key(q.key)
    p = q.placement
    out.put(
        _PLACEMENT,
        p.epoch,
        p.home_rank,
        groups.group_id_for_team(p.target_team),
        groups.group_id_for_team(p.draft_team),
        int(p.moe_mode == "home_only"),
    )
    out.put(
        _QUERY,
        q.committed_kv_frontier,
        q.reserved_kv_frontier,
        q.is_padding,
        q.is_prefill,
        int(q.sample) | (int(q.read_only_kv) << 1),
        q.draft_width,
        q.remaining_tokens,
        q.eos_token_id is not None,
        q.eos_token_id or 0,
        q.rng_seed,
        q.remap_key is not None,
    )
    if q.remap_key is not None:
        out.key(q.remap_key)
    out.vector(q.token_ids)


def _read_query(inp: _Reader, groups: BuddyGroupRegistry) -> LogicalQueryPlan:
    key = inp.key()
    epoch, home, target, draft, mode = inp.get(_PLACEMENT)
    if mode > 1:
        raise ValueError("invalid MoE mode")
    placement = Placement(
        epoch,
        home,
        groups.members(target),
        groups.members(draft),
        "home_only" if mode else "replicated",
    )
    committed, reserved, pad, prefill, sample, k, remaining, has_eos, eos, seed, remap = inp.get(
        _QUERY
    )
    if sample & ~3:
        raise ValueError("unknown query flags")
    previous = inp.key() if remap else None
    return LogicalQueryPlan(
        key,
        placement,
        inp.vector(),
        committed,
        reserved,
        pad,
        prefill,
        bool(sample & 1),
        k,
        remaining,
        eos if has_eos else None,
        seed,
        previous,
        bool(sample & 2),
    )


def _write_transfer(out: _Writer, cmd: _Transfer) -> None:
    out.key(cmd.key)
    if isinstance(cmd, PeerCopyCmd):
        out.put(
            "B" + _COPY,
            0,
            cmd.src_rank,
            cmd.src_block,
            cmd.src_generation,
            cmd.dst_rank,
            cmd.dst_block,
            cmd.dst_generation,
            cmd.expected_bytes,
        )
    elif isinstance(cmd, TransferGetCmd):
        out.put(
            "B" + _TRANSFER, 1, cmd.dst_rank, cmd.dst_block, cmd.dst_generation, cmd.expected_bytes
        )
        out.text(cmd.prefix_key)
    else:
        out.put(
            "B" + _TRANSFER, 2, cmd.src_rank, cmd.src_block, cmd.src_generation, cmd.expected_bytes
        )
        out.text(cmd.prefix_key)


def _read_transfer(inp: _Reader) -> _Transfer:
    key = inp.key()
    (tag,) = inp.get("B")
    if tag == 0:
        return PeerCopyCmd(key, *inp.get(_COPY))
    if tag not in (1, 2):
        raise ValueError("unknown transfer type")
    fields = inp.get(_TRANSFER)
    if tag == 1:
        return TransferGetCmd(key, inp.text(), *fields)
    return TransferPutCmd(key, inp.text(), *fields)


def _write_rank(out: _Writer, rank: RankPlan, groups: BuddyGroupRegistry) -> None:
    out.put(_RANK, rank.rank, rank.ep_capacity, rank.max_draft_tokens, rank.pre_w_uv)
    out.put("I", len(rank.queries))
    for q in rank.queries:
        _write_query(out, q, groups)
    out.put("I", len(rank.block_tables))
    for table in rank.block_tables:
        out.vector(table)
    out.put("I", len(rank.per_group_merge_indices))
    for group, rows in rank.per_group_merge_indices:
        out.put("I", group)
        out.vector(rows)
    out.put("I", len(rank.transfer_cmds))
    for cmd in rank.transfer_cmds:
        _write_transfer(out, cmd)


def _read_rank(inp: _Reader, groups: BuddyGroupRegistry) -> RankPlan:
    rank, capacity, k, pre = inp.get(_RANK)
    queries = tuple(_read_query(inp, groups) for _ in range(inp.count()))
    tables = tuple(inp.vector() for _ in range(inp.count()))
    merge = tuple((inp.count(), inp.vector()) for _ in range(inp.count()))
    transfers = tuple(_read_transfer(inp) for _ in range(inp.count()))
    inp.finish()
    return RankPlan(rank, groups.world_size, queries, tables, merge, transfers, capacity, k, pre)


def pack_step_plan(plan: StepPlan) -> bytes:
    groups = BuddyGroupRegistry(plan.world_size)
    out = _Writer(_HEADER.size + 4 * plan.world_size)
    offsets = []
    for index, rank in enumerate(plan.rank_plans):
        if rank.rank != index or rank.world_size != plan.world_size:
            raise ValueError("rank plan order or world size mismatch")
        offsets.append(len(out))
        _write_rank(out, rank, groups)
    schedule_offset = len(out)
    out.put("I", len(plan.schedule.ops))
    for op in plan.schedule.ops:
        out.put(_OP, *op.order_key, -1 if op.group_src is None else op.group_src)
        out.text(op.op_kind)
        out.vector(op.shape)
        out.text(op.dtype)
    header = PlanHeader(
        ABI_VERSION, len(out), plan.tick, plan.world_size, tuple(offsets), schedule_offset
    )
    out[: offsets[0]] = header.pack()
    return bytes(out)


def unpack_step_plan(data: bytes) -> StepPlan:
    header = PlanHeader.unpack(data)
    if len(data) != header.total_bytes:
        raise ValueError("plan frame length mismatch")
    groups = BuddyGroupRegistry(header.world_size)
    frame = memoryview(data)
    offsets = (*header.rank_offsets, header.schedule_offset)
    ranks = []
    for index, (start, end) in enumerate(zip(offsets, offsets[1:])):
        rank = _read_rank(_Reader(frame[start:end]), groups)
        if rank.rank != index:
            raise ValueError("rank section order mismatch")
        ranks.append(rank)
    inp = _Reader(frame[header.schedule_offset :])
    ops = []
    for _ in range(inp.count()):
        tick, phase, layer, group, ordinal, src = inp.get(_OP)
        ops.append(
            CollectiveOp(
                tick,
                phase,
                layer,
                group,
                ordinal,
                inp.text(),
                None if src == -1 else src,
                inp.vector(),
                inp.text(),
            )
        )
    inp.finish()
    return StepPlan(header.tick, tuple(ranks), CollectiveSchedule(tuple(ops)))
