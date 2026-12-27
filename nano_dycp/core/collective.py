"""Canonical Buddy topology and the total order of collective calls."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass


class BuddyGroupRegistry:
    """Group ids increase first by team width and then by starting rank."""

    def __init__(self, world_size: int):
        if world_size < 1 or world_size & (world_size - 1):
            raise ValueError("world_size must be a positive power of two")
        self.world_size = world_size
        groups: list[tuple[int, ...]] = []
        width = 1
        while width <= world_size:
            groups.extend(
                tuple(range(start, start + width)) for start in range(0, world_size, width)
            )
            width *= 2
        self.groups = tuple(groups)
        self._ids = {team: i for i, team in enumerate(self.groups)}

    def group_id_for_team(self, team: Iterable[int]) -> int:
        members = tuple(sorted(team))
        try:
            return self._ids[members]
        except KeyError:
            raise ValueError(f"invalid Buddy team {members}") from None

    def members(self, group_id: int) -> tuple[int, ...]:
        if not 0 <= group_id < len(self.groups):
            raise ValueError(f"invalid group {group_id}")
        return self.groups[group_id]

    def local_rank(self, group_id: int, global_rank: int) -> int:
        return self.members(group_id).index(global_rank)


@dataclass(frozen=True, slots=True)
class CollectiveOp:
    """Shape and dtype describe the per-rank input. Sources are team-local."""

    tick: int
    phase: int
    layer_id: int
    group_id: int
    ordinal: int
    op_kind: str
    group_src: int | None
    shape: tuple[int, ...]
    dtype: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(self.shape))
        if any(extent < 0 for extent in self.shape):
            raise ValueError("collective input dimensions cannot be negative")

    @property
    def order_key(self) -> tuple[int, int, int, int, int]:
        return self.tick, self.phase, self.layer_id, self.group_id, self.ordinal


@dataclass(frozen=True, slots=True)
class CollectiveSchedule:
    ops: tuple[CollectiveOp, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "ops", tuple(self.ops))
        if any(a.order_key >= b.order_key for a, b in zip(self.ops, self.ops[1:])):
            raise ValueError("collective order must be strictly increasing")

    def signature(self) -> int:
        """Hash relative ticks so the same program can replay on a later tick."""
        origin = self.ops[0].tick if self.ops else 0
        layout = [
            (op.tick - origin, *op.order_key[1:], op.op_kind, op.group_src, op.shape, op.dtype)
            for op in self.ops
        ]
        data = json.dumps(layout, separators=(",", ":")).encode()
        return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")
