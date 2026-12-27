"""Format fixtures usable by the future C++ reference implementation."""

import json

import pytest

from nano_dycp.core.abi import (
    PlanHeader,
    StateSnapshot,
    chain_block_hash,
    committed_prefix_keys,
    pack_completions,
    pack_step_plan,
    prefix_key,
    serialize_snapshot,
    unpack_completions,
    unpack_step_plan,
)
from nano_dycp.core.collective import CollectiveOp, CollectiveSchedule
from nano_dycp.core.types import (
    Completion,
    LogicalQueryPlan,
    PeerCopyCmd,
    Placement,
    RankPlan,
    RequestHandle,
    RequestKey,
    StepPlan,
    TransferGetCmd,
    TransferPutCmd,
)
from nano_dycp.memory.page_manager import DomainPageManager
from nano_dycp.scheduler.interface import CanonicalState


def test_completion_frame_rejects_stale_ticks_wrong_rank_and_truncation() -> None:
    key = RequestKey(1 << 40, 2, 9, 31, "draft")
    events = (Completion(key, 3, 1, (19, 5), (6, 8), 7, "ok", 1 << 34),)
    data = pack_completions(31, events)
    assert unpack_completions(data, 31, 3) == events
    assert unpack_completions(pack_completions(31, ()), 31, 0) == ()
    with pytest.raises(ValueError):
        unpack_completions(data, 31, 2)
    with pytest.raises(ValueError):
        unpack_completions(data, 32, 3)
    with pytest.raises(ValueError):
        unpack_completions(pack_completions(30, events), 30, 3)
    for malformed in (data[:-1], data + b"x", b"STOP"):
        with pytest.raises(ValueError):
            unpack_completions(malformed, 31, 3)


def test_committed_chain_and_key_format() -> None:
    tokens = tuple(range(12))
    keys = committed_prefix_keys("abc", 4, "float32", tokens, 11)
    assert keys == (
        "dycp-v1/abc/b4-pa-float32/target/52263d4e44ff75ff",
        "dycp-v1/abc/b4-pa-float32/target/2b9d7a4fe5662052",
    )
    assert committed_prefix_keys("abc", 4, "float32", tokens, 7) == keys[:1]
    assert committed_prefix_keys("abc", 4, "float32", tokens, 0) == ()
    assert committed_prefix_keys("abc", 4, "float32", (42,) + tokens[1:], 8)[1] != keys[1]
    assert prefix_key("v1", 128, "bf16", 1) == "dycp-v1/v1/b128-pa-bf16/target/0000000000000001"
    with pytest.raises(ValueError):
        chain_block_hash(0, tokens[:3], 4)


def test_empty_plan_golden_bytes_and_bad_frames() -> None:
    plan = StepPlan(33, (RankPlan(0, 1, (), ()),), CollectiveSchedule())
    encoded = pack_step_plan(plan)
    assert encoded == bytes.fromhex(
        "44594350 01000000 45000000 2100000000000000 01000000 20000000 41000000"
        "24000000 00000000 00000000 00000000 01 00000000 00000000 00000000 00000000"
        "00000000"
    )
    assert unpack_step_plan(encoded) == plan
    for bad in (
        encoded[:10],
        encoded[:-1],
        encoded + b"x",
        encoded[:4] + b"\x02" + encoded[5:],  # unsupported version
        encoded[:32] + b"\x23" + encoded[33:],  # overlapping directory
        encoded[:28] + b"\x40" + encoded[29:],  # truncated rank section
    ):
        with pytest.raises(ValueError):
            unpack_step_plan(bad)


def test_rank_sections_with_remap_and_transfers() -> None:
    key = RequestKey(1 << 40, 5, 1, 12, "target")
    previous = RequestKey(key.request_id, 5, 0, 11, "draft")
    query = LogicalQueryPlan(
        key,
        Placement(1, 3, (2, 3), moe_mode="home_only"),
        (3, 5, 8),
        7,
        10,
        draft_width=2,
        remaining_tokens=7,
        eos_token_id=0,
        rng_seed=75,
        remap_key=previous,
    )
    commands = (
        PeerCopyCmd(key, 3, 1, 9, 2, 5, 8, 1024),
        TransferGetCmd(previous, "cache/a", 3, 4, 42, 1 << 33),
        TransferPutCmd(key, "cache/b", 2, 0, 3, 4096),
    )
    ranks = (
        RankPlan(0, 4, (), ()),
        RankPlan(1, 4, (), ()),
        RankPlan(2, 4, (query,), ((0, 5),), ((5, (0, 1, 2)),), commands, 6, 3, False),
        RankPlan(3, 4, (query,), ((12,),), ((5, (0, 1, 2)),), (), 6, 3, False),
    )
    schedule = CollectiveSchedule(
        (
            CollectiveOp(12, 0, 0, 5, 0, "all_gather_into", None, (3, 4, 33), "float32"),
            CollectiveOp(12, 1, 2, 5, 0, "broadcast_", 1, (1, 4), "int64"),
        )
    )
    plan = StepPlan(12, ranks, schedule)
    encoded = pack_step_plan(plan)
    header = PlanHeader.unpack(encoded)
    assert header.total_bytes == len(encoded)
    assert PlanHeader.unpack(header.pack()) == header
    assert unpack_step_plan(encoded) == plan
    assert pack_step_plan(unpack_step_plan(encoded)) == encoded


def test_snapshot_preserves_pending_source_and_single_active_owner() -> None:
    pages = DomainPageManager(4, 4, 4)
    handle = RequestHandle(42, 1)
    pages.reserve_to_frontier(handle, (3,), 10)
    copies = pages.redistribute(handle, (2, 3))
    assert copies == ((3, 0, 2, 0), (3, 2, 2, 1))
    assert pages.resident_mask(handle, 0) == 0b1100
    assert pages.active_owner(handle, 0) == 2
    assert pages.block_table(handle, 3) == (1,)
    state = CanonicalState(1, (), ((42, 1),), (), pages.snapshot())
    data = StateSnapshot(state).to_bytes()
    pages.finish_redistribution(handle)
    assert pages.resident_mask(handle, 0) == 0b0100
    assert serialize_snapshot(state) == data
    assert json.loads(data)["pages"]["leases"][0]["sources"] == [[0, 3, 0], [2, 3, 2]]
    assert serialize_snapshot({"z": 1, "a": 0}) == b'{"a":0,"z":1}'
