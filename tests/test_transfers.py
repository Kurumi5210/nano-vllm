"""Out-of-band transfer contracts independent of admission and migration."""

from dataclasses import replace

import pytest
import torch

from nano_dycp.backends.cpu.kv_pool_shm import LocalShmKVPool
from nano_dycp.backends.cpu.peer_transfer import InProcessPeerTransfer, ShmKVArena, ShmPeerTransfer
from nano_dycp.backends.protocols import KVPoolBackend, PeerTransferBackend
from nano_dycp.core.types import (
    KVRegion,
    KVRegionSpec,
    PeerCopyCmd,
    RequestKey,
    TransferGetCmd,
    TransferPutCmd,
    TransferReceipt,
)
from nano_dycp.memory.page_manager import RankBlockPool
from nano_dycp.memory.prefix_dir import PrefixDirectory
from nano_dycp.memory.transfers import TransferCoordinator

KEY = RequestKey(42, 3, 5, 57)
SIZE = 4 * (8 + 4)
PUT = TransferPutCmd(KEY, "a", 0, 1, 6, SIZE)
GET = TransferGetCmd(KEY, "a", 1, 0, 7, SIZE)
PEER = PeerCopyCmd(KEY, 0, 1, 6, 1, 0, 7, SIZE)


def regions_for(rank: int) -> list[KVRegion]:
    return [
        KVRegion(
            10 * rank + i,
            1,
            "target",
            0,
            name,
            "float32",
            2,
            4 * width,
            64,
            torch.arange(2 * width, dtype=torch.float32).view(2, width) + i + rank,
            rank=rank,
        )
        for i, (name, width) in enumerate((("k_nope", 8), ("k_pe", 4)))
    ]


def test_per_region_registration_and_snapshot() -> None:
    pool = LocalShmKVPool(delay_ticks=1)
    assert isinstance(pool, KVPoolBackend)
    src, dst = regions_for(0), regions_for(1)
    pool.register(src[:1])
    pool.register(src)
    pool.register(dst[::-1])
    assert len(pool.regions) == 4
    with pytest.raises(ValueError, match="conflict"):
        pool.register([replace(src[0], generation=2)])
    with pytest.raises(ValueError, match="conflict"):
        pool.register([replace(src[0], storage=src[0].storage.clone())])
    with pytest.raises(ValueError, match="invalid"):
        pool.register([replace(dst[1], block_stride_bytes=1)])
    put = pool.submit_put(PUT)
    assert pool.lookup(["a"]) == [False] and not pool.poll()
    assert pool.poll() == [TransferReceipt(KEY, put, SIZE, SIZE, "ok", 6, "a")]
    assert pool.lookup(["a", "missing"]) == [True, False]
    expected = [r.storage[1].clone() for r in src]
    for r in src:
        r.storage.zero_()
    get = pool.submit_get(GET)
    pool.drain()
    assert pool.poll() == [TransferReceipt(KEY, get, SIZE, SIZE, "ok", 7, "a")]
    assert pool.bytes_get == pool.bytes_put == SIZE
    for r, data in zip(dst, expected, strict=True):
        assert r.storage[0].equal(data)
    pool.unregister()
    assert not pool.regions
    # The backing store is independent of regional registration lifetime.
    assert pool.lookup(["a"]) == [True]


def test_lru_reordering_and_partial_relay_is_private() -> None:
    pool = LocalShmKVPool(2)
    pool.register(regions_for(0) + regions_for(1))
    for key in ("a", "b"):
        pool.submit_put(replace(PUT, prefix_key=key))
    pool.poll()
    assert pool.lookup(["a"]) == [True]
    pool.inject_fault(op="get", delay_ticks=2)
    pool.submit_get(replace(GET, prefix_key="b"))
    pool.submit_put(replace(PUT, prefix_key="c"))
    pool.submit_put(replace(PUT, prefix_key="migration/tail"))
    assert [r.prefix_key for r in pool.poll()] == ["c", "migration/tail"]
    assert pool.lookup(["a", "b", "c", "migration/tail"]) == [True, False, True, False]
    pool.submit_get(replace(GET, prefix_key="migration/tail"))
    assert [r.status for r in pool.poll()] == ["ok"]
    pool.submit_get(replace(GET, prefix_key="migration/tail"))
    assert [(r.status, r.actual_bytes) for r in pool.poll()] == [("miss", 0)] * 2


def test_peer_layout_and_generation_validation() -> None:
    peer = InProcessPeerTransfer()
    assert isinstance(peer, PeerTransferBackend)
    src, dst = regions_for(0), regions_for(1)
    src[0].storage[1, 0] = float("nan")
    peer.register(src)
    assert not peer.can_direct_transfer(0, 1)
    peer.register(dst)
    assert peer.can_direct_transfer(0, 1)
    before = dst[0].storage.clone()
    peer.submit_peer_copy(replace(PEER, expected_bytes=SIZE - 1))
    peer.submit_peer_copy(replace(PEER, src_block=-1))
    assert [r.status for r in peer.poll()] == ["invalid_layout"] * 2
    assert dst[0].storage.equal(before)
    assert peer.peer_copy_blocks == 0
    ticket = peer.submit_peer_copy(PEER)
    assert peer.poll() == [TransferReceipt(KEY, ticket, SIZE, SIZE, "ok", 7)]
    for first, second in zip(src, dst, strict=True):
        assert first.storage[1].view(torch.uint8).equal(second.storage[0].view(torch.uint8))
    assert (peer.peer_copy_blocks, peer.peer_copy_bytes) == (1, SIZE)
    peer.unregister()
    assert not peer.can_direct_transfer(0, 1)


def test_shared_regions_preserve_draft_and_reject_stale_writes() -> None:
    layouts = [
        KVRegionSpec("target", 0, "k_nope", "float32", (8,)),
        KVRegionSpec("target", 0, "k_pe", "float32", (4,)),
        KVRegionSpec("draft", 0, "k_nope", "float64", (3,)),
    ]
    src, dst = (ShmKVArena(rank, layouts, 2) for rank in (0, 1))
    peer = ShmPeerTransfer()
    assert isinstance(peer, PeerTransferBackend)
    with pytest.raises(ValueError, match="shared"):
        peer.register(regions_for(0))
    peer.register([*src.regions, *dst.regions])
    for i, region in enumerate(src.regions):
        region.storage.fill_(i + 1)
    for region in dst.regions:
        assert region.storage.is_shared() and region.storage.data_ptr() % region.alignment == 0
        region.storage.zero_()

    peer.inject_fault("generation")
    stale = peer.submit_peer_copy(PEER)
    assert peer.poll() == [TransferReceipt(KEY, stale, SIZE, SIZE, "ok", 8)]
    assert all(r.storage.count_nonzero() == 0 for r in dst.regions)
    ticket = peer.submit_peer_copy(PEER)
    assert peer.poll() == [TransferReceipt(KEY, ticket, SIZE, SIZE, "ok", 7)]
    assert peer.copy_prompt(replace(PEER, dst_block=1)) == TransferReceipt(
        KEY, PEER.src_block, SIZE, SIZE, "ok", 7
    )
    for i, region in enumerate(dst.regions[:2]):
        assert torch.all(region.storage == i + 1)
    assert dst.regions[-1].storage.count_nonzero() == 0
    assert (peer.peer_copy_blocks, peer.peer_copy_bytes) == (1, SIZE)
    peer.unregister()
    src.close()
    dst.close()


def test_failure_receipts_cancellation_and_explicit_quiescence() -> None:
    peer = InProcessPeerTransfer()
    peer.register(regions_for(0) + regions_for(1))
    peer.inject_fault("timeout")
    peer.inject_fault("short")
    peer.inject_fault("generation")
    peer.inject_fault()
    expired, short, stale, failed, cancelled = [peer.submit_peer_copy(PEER) for _ in range(5)]
    peer.cancel(cancelled)
    by_ticket = {r.ticket: r for r in peer.poll()}
    assert by_ticket[cancelled].status == "cancelled"
    assert by_ticket[expired].status == "timeout"
    assert by_ticket[short].status == "ok"
    assert by_ticket[short].actual_bytes == SIZE - 1
    assert by_ticket[stale].dst_generation != PEER.dst_generation
    assert by_ticket[failed].status == "error"
    peer.cancel(expired)
    assert not peer.poll() and peer.pending_count == 1
    peer.drain()
    assert peer.poll() == [replace(by_ticket[expired], status="quiesced")]
    assert not peer.poll() and peer.pending_count == 0


def test_race5_shared_put_get_peer_timeout_and_independent_fences() -> None:
    pool = LocalShmKVPool(delay_ticks=2)
    peer = InProcessPeerTransfer()
    buffers = regions_for(0) + regions_for(1)
    pool.register(buffers)
    peer.register(buffers)
    directory = PrefixDirectory()
    first, second = directory.keys(tuple(range(8)), 8)
    io = TransferCoordinator(pool, peer, directory, SIZE)
    local, remote = RankBlockPool(0, 2), RankBlockPool(1, 2)
    src, other, dst, tail = local.allocate(), local.allocate(), remote.allocate(), remote.allocate()
    io.put(KEY, first, src)
    io.drain()
    assert directory.available(first)
    for region in buffers[:2]:
        region.storage[1].copy_(region.storage[0])
    results: list[bool] = []
    src.pin("compute")
    tail.pin("migration")
    io.put(KEY, second, src, results.append)
    io.put(KEY._replace(incarnation=4), second, other, results.append)
    io.get(KEY, first, dst, results.append)
    peer.inject_fault("timeout")
    io.copy(KEY, src, tail, results.append)
    assert directory.entries[second].l2_state == "PUTTING"
    assert src.io_pin_count == 2
    for block in (src, other, dst, tail):
        block.unpin("logical")
    io.poll()
    assert results == [False] and tail.quarantined and not io.stalled
    assert not local.free_count and not remote.free_count
    io.poll()
    io.poll()
    assert io.stalled and directory.available(second)
    assert results == [False, True, True, True]
    assert pool.put_blocks == 2 and pool.get_blocks == 1
    assert other.recyclable and dst.recyclable
    assert src.io_pin_count == tail.io_pin_count == 1
    io.drain()
    assert not io.pending and not tail.quarantined and len(results) == 4
    assert not src.recyclable and not tail.recyclable
    src.unpin("compute")
    tail.unpin("migration")
    assert local.free_count == remote.free_count == 2


def test_stale_receipts_corrupt_success_and_submit_failure() -> None:
    class Pool(LocalShmKVPool):
        def poll(self) -> list[TransferReceipt]:
            stale = replace(receipt, key=KEY._replace(placement_epoch=4))
            return [stale, replace(receipt, prefix_key="bad"), *super().poll()]

        def submit_get(self, cmd: TransferGetCmd) -> int:
            raise OSError("simulated link loss")

    directory = PrefixDirectory()
    (prefix,) = directory.keys(tuple(range(4)), 4)
    pool = Pool(delay_ticks=1)
    pool.register(regions_for(0))
    io = TransferCoordinator(pool, None, directory, SIZE)
    page = RankBlockPool(0, 1).allocate()
    receipt = TransferReceipt(KEY, 1, SIZE, SIZE, "ok", page.generation, prefix)
    results: list[bool] = []
    pool.inject_fault("generation")
    io.put(KEY, prefix, page, results.append)
    io.poll()
    assert io.pending and not results and page.io_pin_count == 1
    io.poll()
    assert results == [False] and not directory.available(prefix)
    io.get(KEY, prefix, page, results.append)
    assert results == [False, False] and not io.pending and page.io_pin_count == 0


def test_draining_a_private_relay_loses_no_receipts_or_staging_buffers() -> None:
    directory = PrefixDirectory()
    pool = LocalShmKVPool(delay_ticks=2)
    pool.register(regions_for(0) + regions_for(1))
    io = TransferCoordinator(pool, None, directory, SIZE)
    src, dst = RankBlockPool(0, 1).allocate(), RankBlockPool(1, 1).allocate()
    results: list[bool] = []

    def relay(ok: bool) -> None:
        assert ok
        io.get(KEY, "migration/tail", dst, results.append)

    pool.inject_fault("short", op="get")
    io.put(KEY, "migration/tail", src, relay, publish=False)
    io.drain()
    assert not io.pending and results == [False] and not directory.entries
    assert src.io_pin_count == dst.io_pin_count == 0
    pool.submit_get(replace(GET, prefix_key="migration/tail"))
    pool.drain()
    assert [r.status for r in pool.poll()] == ["miss"]
