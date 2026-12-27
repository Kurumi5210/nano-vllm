"""One-hop, out-of-band CPU copies between registered rank buffers."""

from math import lcm, prod

import torch

from nano_dycp.core.types import KVRegion, KVRegionSpec, PeerCopyCmd, TransferReceipt

from ._transfer import Command, TransferQueue, copy_block, success_receipt


class ShmKVArena:
    """One shared mapping per rank, with a contiguous view per KV component.

    PyTorch's Linux file_descriptor allocator maps and immediately unlinks
    the POSIX object. During spawn its reducer passes the backing fd via
    DupFd. No Python shared_memory registration or per-tick IPC is involved.
    """

    def __init__(self, rank: int, layouts: list[KVRegionSpec], blocks_per_rank: int):
        if rank < 0 or blocks_per_rank <= 0:
            raise ValueError("invalid KV arena rank or block count")
        size = 0
        spans = []
        for layout in layouts:
            dtype: torch.dtype = getattr(torch, layout.dtype)
            if layout.alignment <= 0 or any(dim <= 0 for dim in layout.block_shape):
                raise ValueError("invalid KV region layout")
            stride = prod(layout.block_shape) * dtype.itemsize
            alignment = lcm(layout.alignment, dtype.itemsize)
            start = size + (-size % alignment)
            size = start + blocks_per_rank * stride
            spans.append((start, size, dtype, stride))

        arena = torch.empty(size, dtype=torch.uint8).share_memory_()
        regions = []
        for index, (layout, span) in enumerate(zip(layouts, spans, strict=True)):
            start, end, dtype, stride = span
            storage = arena[start:end].view(dtype).view(blocks_per_rank, *layout.block_shape)
            if storage.data_ptr() % layout.alignment:
                raise ValueError("KV alignment exceeds shared mapping alignment")
            regions.append(
                KVRegion(
                    region_id=rank * len(layouts) + index,
                    generation=1,
                    model_role=layout.model_role,
                    layer=layout.layer,
                    component=layout.component,
                    dtype=layout.dtype,
                    block_count=blocks_per_rank,
                    block_stride_bytes=stride,
                    alignment=layout.alignment,
                    storage=storage,
                    rank=rank,
                )
            )
        self.regions: tuple[KVRegion, ...] = tuple(regions)

    def close(self) -> None:
        # A mapping lives until the last worker or registered view drops it.
        self.regions = ()


class InProcessPeerTransfer(TransferQueue):
    def __init__(self, *, delay_ticks: int = 0, enabled: bool = True):
        super().__init__(delay_ticks, first_ticket=2)
        self.enabled = enabled
        self.reset_counters()

    def reset_counters(self) -> None:
        self.peer_copy_blocks = self.peer_copy_bytes = 0

    def can_direct_transfer(self, src_rank: int, dst_rank: int) -> bool:
        ranks = {r.rank for r in self.regions.values() if r.model_role == "target"}
        return self.enabled and src_rank != dst_rank and {src_rank, dst_rank} <= ranks

    def submit_peer_copy(self, cmd: PeerCopyCmd) -> int:
        return self._submit("peer_copy", cmd)

    def _copy(self, cmd: PeerCopyCmd) -> bool:
        src = self._block(cmd.src_rank, cmd.src_block, cmd)
        dst = self._block(cmd.dst_rank, cmd.dst_block, cmd)
        return bool(src) and copy_block(src, dst)

    def _execute(self, cmd: Command) -> str:
        assert isinstance(cmd, PeerCopyCmd)
        if not self.can_direct_transfer(cmd.src_rank, cmd.dst_rank):
            return "unreachable"
        if not self._copy(cmd):
            return "invalid_layout"
        self.peer_copy_blocks += 1
        self.peer_copy_bytes += cmd.expected_bytes
        return "ok"


class ShmPeerTransfer(InProcessPeerTransfer):
    """Driver-side transfer queue with direct access to every worker's KV."""

    def register(self, regions: list[KVRegion]) -> None:
        if any(not r.storage.is_shared() for r in regions):
            raise ValueError("ShmPeerTransfer requires shared KV storage")
        super().register(regions)

    def copy_prompt(self, cmd: PeerCopyCmd) -> TransferReceipt:
        """Synchronous DP handoff after the driver checks both page leases.

        The plan identifies handoffs by source block. Keep these separate
        from asynchronous promotion tickets, counters and fault injection.
        """
        if not self._copy(cmd):
            raise ValueError("incomplete prompt transfer")
        return success_receipt(cmd, cmd.src_block)
