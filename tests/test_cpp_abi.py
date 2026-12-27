"""Cross-check the standalone C++ value codec against the Python Plan v1 ABI."""

import random
import struct

import pytest

from nano_dycp import _C
from nano_dycp.core.abi import (
    PlanHeader,
    chain_block_hash,
    pack_step_plan,
    unpack_step_plan,
)
from nano_dycp.core.collective import CollectiveOp, CollectiveSchedule
from nano_dycp.core.types import (
    LogicalQueryPlan,
    PeerCopyCmd,
    Placement,
    RankPlan,
    RequestKey,
    StepPlan,
    TransferGetCmd,
    TransferPutCmd,
)


def test_native_chain_block_hash() -> None:
    rng = random.Random(7693)
    # A parent plus 30 tokens is exactly one BLAKE2b compression block.
    lengths = [1, 2, 3, 4, 29, 30, 31, 61, 62, 63, 126, 128, 1024]
    lengths.extend(rng.randint(1, 512) for _ in range(128))
    for parent in (0, (1 << 64) - 1, rng.getrandbits(64)):
        for size in lengths:
            tokens = [rng.getrandbits(32) for _ in range(size)]
            expected = chain_block_hash(parent, tokens, size)
            assert _C.chain_block_hash(parent, tokens, size) == expected
            parent = expected
    for bad, size in (([], 0), ([42], -1), ([1, 2, 3], 4)):
        with pytest.raises(ValueError):
            _C.chain_block_hash(0, bad, size)


def _rich_plan() -> StepPlan:
    key = RequestKey(1 << 60, 7, 3, 4)
    previous = RequestKey(key.request_id, 7, 2, 3, "draft")
    placement = Placement(3, 3, (2, 3), (0, 1, 2, 3), "home_only")
    query = LogicalQueryPlan(
        key,
        placement,
        (-1, 0, (1 << 31) - 1),
        1 << 63,
        (1 << 64) - 1,
        draft_width=2,
        remaining_tokens=1 << 42,
        eos_token_id=0,
        rng_seed=-(1 << 63),
        remap_key=previous,
        read_only_kv=True,
    )
    commands = (
        PeerCopyCmd(key, 3, 1, 1 << 50, 2, 0, 9, 64),
        TransferGetCmd(key, "缓存/\x00🙂", 2, 0, 3, 1 << 35),
        TransferPutCmd(previous, "cache/" + "a" * 300, 2, 4, 8, 1 << 33),
    )
    ranks = (
        RankPlan(0, 4, (), ()),
        RankPlan(1, 4, (), ()),
        RankPlan(2, 4, (query,), ((0, -1),), ((5, (0, 1, 2)),), commands, 6, 3, False),
        RankPlan(3, 4, (query,), ((1,),), ((5, (0, 1, 2)),), (), 6, 3, False),
    )
    tick = (1 << 64) - 1
    schedule = CollectiveSchedule(
        (
            CollectiveOp(
                tick, -1, -1, 6, 0, "all_gather_into", None, (4, 64), "float32"
            ),
            CollectiveOp(tick, 0, 0, 5, 1, "broadcast_", 1, (0, 3), "int64"),
        )
    )
    return StepPlan(tick, ranks, schedule)


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
def test_native_plan_v1_roundtrip(world_size: int) -> None:
    empty = StepPlan(
        33,
        tuple(RankPlan(r, world_size, (), ()) for r in range(world_size)),
        CollectiveSchedule(),
    )
    frame = pack_step_plan(empty)
    assert _C.roundtrip_plan(frame) == frame


def test_native_plan_v1_sections() -> None:
    plan = _rich_plan()
    frame = pack_step_plan(plan)
    native = _C.roundtrip_plan(frame)
    assert isinstance(native, bytes) and native == frame
    assert unpack_step_plan(native) == plan

    header = PlanHeader.unpack(frame)
    rank = header.rank_offsets[2]
    query = rank + 17
    schedule = header.schedule_offset

    def corrupt(at: int, replacement: bytes) -> bytes:
        return frame[:at] + replacement + frame[at + len(replacement) :]

    for malformed in (
        frame[:20],
        frame[:-1],
        frame + b"x",
        corrupt(0, b"bad!"),
        corrupt(4, b"\x02"),
        corrupt(20, struct.pack("<I", 0x80000000)),
        corrupt(32, struct.pack("<I", rank)),
        corrupt(rank, b"\x03"),
        corrupt(query + 32, b"\x02"),  # key role
        corrupt(query + 53, b"\x02"),  # placement mode
        corrupt(query + 72, b"\x04"),  # unknown query flag
        corrupt(frame.index("缓存".encode()), b"\xff"),
        corrupt(schedule, b"\x00"),  # unconsumed collective records
        corrupt(frame.index(b"all_gather_into") - 4, b"\xff" * 4),
    ):
        with pytest.raises(ValueError):
            _C.roundtrip_plan(malformed)
