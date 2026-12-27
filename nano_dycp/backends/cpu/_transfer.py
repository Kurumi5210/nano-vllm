"""Deterministic, out-of-band queues for the two CPU transfer channels."""

from dataclasses import dataclass, replace
from itertools import count

import torch
from torch import Tensor

from nano_dycp.core.types import (
    KVRegion,
    PeerCopyCmd,
    TransferGetCmd,
    TransferPutCmd,
    TransferReceipt,
)

Command = TransferPutCmd | TransferGetCmd | PeerCopyCmd
Block = dict[tuple[int, str], Tensor]


def success_receipt(cmd: Command, ticket: int) -> TransferReceipt:
    """The only receipt authorizing a write to the command's page lease."""
    generation = cmd.src_generation if isinstance(cmd, TransferPutCmd) else cmd.dst_generation
    prefix = "" if isinstance(cmd, PeerCopyCmd) else cmd.prefix_key
    return TransferReceipt(
        cmd.key, ticket, cmd.expected_bytes, cmd.expected_bytes, "ok", generation, prefix
    )


def copy_block(src: Block, dst: Block) -> bool:
    """Check the complete MLA layout before touching the first component."""
    if src.keys() != dst.keys() or any(
        data.shape != dst[k].shape or data.dtype != dst[k].dtype for k, data in src.items()
    ):
        return False
    for key, data in src.items():
        dst[key].copy_(data)
    return True


@dataclass(frozen=True, slots=True)
class _Fault:
    op: str | None
    prefix_key: str | None
    status: str
    actual_bytes: int | None
    dst_generation: int | None
    delay_ticks: int | None


@dataclass(frozen=True, slots=True)
class _Job:
    ready_at: int
    cmd: Command
    receipt: TransferReceipt


class TransferQueue:
    """One poll advances one tick. Only the scheduler consumes receipts.

    The generation on a region identifies its backing allocation. The generation
    on a command identifies a page lease within that allocation and must be
    checked by the scheduler before it publishes or releases the page.
    """

    def __init__(self, delay_ticks: int, first_ticket: int):
        if delay_ticks < 0:
            raise ValueError("negative delay")
        self.delay_ticks = delay_ticks
        self.regions: dict[int, KVRegion] = {}
        self._clock = 0
        # Disjoint odd/even tickets allow both streams in one EventBatch.
        self._tickets = count(first_ticket, 2)
        self._faults: list[_Fault] = []
        self._jobs: dict[int, _Job] = {}
        self._timeouts: dict[int, TransferReceipt] = {}
        self._ready: list[TransferReceipt] = []

    @property
    def pending_count(self) -> int:
        return len(self._jobs) + len(self._timeouts)

    def register(self, regions: list[KVRegion]) -> None:
        registered = self.regions.copy()
        slots = {(r.rank, r.model_role, r.layer, r.component) for r in registered.values()}
        for r in regions:
            data = r.storage
            if (
                r.rank < 0
                or r.block_count < 0
                or r.block_stride_bytes <= 0
                or r.alignment <= 0
                or data.data_ptr() % r.alignment
                or data.device.type != "cpu"
                or not data.is_contiguous()
                or data.dtype != getattr(torch, r.dtype, None)
                or data.nbytes != r.block_count * r.block_stride_bytes
                or r.block_stride_bytes % data.element_size()
            ):
                raise ValueError(f"invalid CPU KV region {r.region_id}")
            previous = registered.get(r.region_id)
            if previous is not None:
                if (
                    previous.storage.data_ptr() != data.data_ptr()
                    or replace(previous, storage=data) != r
                ):
                    raise ValueError(f"conflicting registration for region {r.region_id}")
                continue
            slot = (r.rank, r.model_role, r.layer, r.component)
            if slot in slots:
                raise ValueError(f"ambiguous KV component {slot}")
            slots.add(slot)
            registered[r.region_id] = r
        self.regions = registered

    def _block(self, rank: int, index: int, cmd: Command) -> Block:
        result: Block = {}
        for r in self.regions.values():
            if r.rank != rank or r.model_role != cmd.key.model_role:
                continue
            if not 0 <= index < r.block_count:
                return {}
            result[r.layer, r.component] = r.storage.view(r.block_count, -1)[index]
        if sum(t.nbytes for t in result.values()) != cmd.expected_bytes:
            return {}
        return result

    def inject_fault(
        self,
        status: str | None = None,
        *,
        op: str | None = None,
        prefix_key: str | None = None,
        actual_bytes: int | None = None,
        dst_generation: int | None = None,
        delay_ticks: int | None = None,
    ) -> None:
        """Override the next matching put, get or peer_copy, once.

        'short' and 'generation' simulate corrupt success receipts. 'timeout'
        leaves DMA outstanding until quiesce() or drain(). Supplying only a
        delay overrides latency without changing the transfer result.
        """
        if delay_ticks is not None and delay_ticks < 0:
            raise ValueError("negative delay")
        if op not in (None, "put", "get", "peer_copy"):
            raise ValueError("unknown transfer operation")
        if status is None:
            status = "error" if actual_bytes is dst_generation is delay_ticks is None else "ok"
        self._faults.append(
            _Fault(op, prefix_key, status, actual_bytes, dst_generation, delay_ticks)
        )

    def _submit(self, op: str, cmd: Command) -> int:
        ticket = next(self._tickets)
        receipt = success_receipt(cmd, ticket)
        delay = self.delay_ticks
        for fault in self._faults:
            if fault.op not in (None, op) or fault.prefix_key not in (None, receipt.prefix_key):
                continue
            self._faults.remove(fault)
            if fault.delay_ticks is not None:
                delay = fault.delay_ticks
            actual, generation = receipt.actual_bytes, receipt.dst_generation
            status = fault.status
            if status == "short":
                status, actual = "ok", actual - 1
            elif status == "generation":
                status, generation = "ok", generation + 1
            elif status != "ok":
                actual = 0
            if fault.actual_bytes is not None:
                actual = fault.actual_bytes
            if fault.dst_generation is not None:
                generation = fault.dst_generation
            receipt = replace(
                receipt, actual_bytes=actual, status=status, dst_generation=generation
            )
            break
        self._jobs[ticket] = _Job(self._clock + delay + 1, cmd, receipt)
        return ticket

    def _execute(self, cmd: Command) -> str:
        raise NotImplementedError

    def _complete(self, ticket: int, *, cancel: bool = False) -> None:
        job = self._jobs.pop(ticket)
        receipt = job.receipt
        if cancel:
            receipt = replace(receipt, status="cancelled", actual_bytes=0)
        elif receipt.status in ("timeout", "unquiesced"):
            self._timeouts[ticket] = receipt
        elif receipt == success_receipt(job.cmd, ticket):
            status = self._execute(job.cmd)
            if status != "ok":
                receipt = replace(receipt, status=status, actual_bytes=0)
        self._ready.append(receipt)

    def cancel(self, ticket: int) -> None:
        # Cancellation cannot prove that a timed-out DMA has stopped.
        if ticket in self._jobs:
            self._complete(ticket, cancel=True)

    def poll(self) -> list[TransferReceipt]:
        self._clock += 1
        for ticket, job in list(self._jobs.items()):
            if job.ready_at <= self._clock:
                self._complete(ticket)
        result, self._ready = self._ready, []
        return result

    def quiesce(self, ticket: int | None = None) -> None:
        """A second receipt explicitly confirms a timed-out DMA has stopped."""
        for t in list(self._timeouts):
            if ticket is None or ticket == t:
                self._ready.append(replace(self._timeouts.pop(t), status="quiesced"))

    def drain(self) -> None:
        """Wait out simulated latency, retaining all receipts for poll()."""
        for ticket, job in sorted(self._jobs.items(), key=lambda item: item[1].ready_at):
            self._clock = job.ready_at
            self._complete(ticket)
        self.quiesce()

    def unregister(self) -> None:
        self.drain()
        self.regions.clear()
