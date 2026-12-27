"""Scheduler-owned transfer leases and receipt dispatch for both channels."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from nano_dycp.backends.protocols import KVPoolBackend, PeerTransferBackend
from nano_dycp.core.types import (
    PeerCopyCmd,
    RequestKey,
    TransferGetCmd,
    TransferPutCmd,
    TransferReceipt,
)

from .page_manager import PhysicalBlock

if TYPE_CHECKING:
    from .prefix_dir import PrefixDirectory

Done = Callable[[bool], None]


@dataclass(slots=True)
class _Transfer:
    key: RequestKey
    prefix: str
    src: PhysicalBlock | None
    dst: PhysicalBlock | None
    generation: int
    done: Done
    timed_out: bool = False

    def pin(self) -> None:
        for block in (self.src, self.dst):
            if block is not None:
                block.pin("io")

    def release(self) -> None:
        for block in (self.src, self.dst):
            if block is not None:
                block.unpin("io")
        if self.timed_out and self.dst is not None:
            self.dst.quarantined = False


class TransferCoordinator:
    """Only the single writer polls completions and invokes continuations."""

    def __init__(
        self,
        pool: KVPoolBackend | None,
        peer: PeerTransferBackend | None,
        directory: PrefixDirectory,
        block_bytes: int,
    ):
        self.pool = pool
        self.peer = peer
        self.directory = directory
        self.block_bytes = block_bytes
        # Tickets are local to a backend. Group duplicate PUTs by canonical key.
        self._pending: dict[tuple[bool, int], _Transfer] = {}
        self._puts: dict[str, tuple[PhysicalBlock, list[Done]]] = {}

    @property
    def pending(self) -> bool:
        return bool(self._pending)

    @property
    def stalled(self) -> bool:
        return self.pending and all(t.timed_out for t in self._pending.values())

    def _submit(
        self, transfer: _Transfer, submit: Callable[[], int], *, peer: bool = False
    ) -> None:
        transfer.pin()
        try:
            ticket = submit()
            if ticket < 0:
                raise ValueError("negative transfer ticket")
        except (ValueError, OSError, RuntimeError):
            transfer.release()
            transfer.done(False)
            return
        self._pending[peer, ticket] = transfer

    def put(
        self,
        key: RequestKey,
        prefix_key: str,
        src: PhysicalBlock,
        done: Done | None = None,
        *,
        publish: bool = True,
    ) -> None:
        pool = self.pool
        if pool is None:
            if done:
                done(False)
            return
        if prefix_key in self._puts:
            source, callbacks = self._puts[prefix_key]
            if source is not src:
                src.pin("io")

            def joined(ok: bool) -> None:
                try:
                    if done:
                        done(ok)
                finally:
                    if source is not src:
                        src.unpin("io")

            callbacks.append(joined)
            return

        if publish:
            self.directory.set_l2(prefix_key, "PUTTING")
        self._puts[prefix_key] = src, [done] if done else []

        def uploaded(ok: bool) -> None:
            _, listeners = self._puts.pop(prefix_key)
            if publish:
                self.directory.set_l2(prefix_key, "AVAILABLE" if ok else "UNKNOWN")
            for listener in listeners:
                listener(ok)

        cmd = TransferPutCmd(
            key, prefix_key, src.rank, src.block_id, src.generation, self.block_bytes
        )
        self._submit(
            _Transfer(key, prefix_key, src, None, src.generation, uploaded),
            lambda: pool.submit_put(cmd),
        )

    def get(self, key: RequestKey, prefix_key: str, dst: PhysicalBlock, done: Done) -> None:
        def fetched(ok: bool) -> None:
            if not ok and not prefix_key.startswith("migration/"):
                self.directory.set_l2(prefix_key, "UNKNOWN")
            done(ok)

        pool = self.pool
        if pool is None:
            fetched(False)
            return
        cmd = TransferGetCmd(
            key, prefix_key, dst.rank, dst.block_id, dst.generation, self.block_bytes
        )
        self._submit(
            _Transfer(key, prefix_key, None, dst, dst.generation, fetched),
            lambda: pool.submit_get(cmd),
        )

    def copy(self, key: RequestKey, src: PhysicalBlock, dst: PhysicalBlock, done: Done) -> None:
        peer = self.peer
        if peer is None:
            done(False)
            return
        cmd = PeerCopyCmd(
            key,
            src.rank,
            src.block_id,
            src.generation,
            dst.rank,
            dst.block_id,
            dst.generation,
            self.block_bytes,
        )
        self._submit(
            _Transfer(key, "", src, dst, dst.generation, done),
            lambda: peer.submit_peer_copy(cmd),
            peer=True,
        )

    def receive(self, peer: bool, receipt: TransferReceipt) -> None:
        ticket = peer, receipt.ticket
        t = self._pending.get(ticket)
        if t is None or t.key != receipt.key or t.prefix != receipt.prefix_key:
            return
        if t.timed_out:
            if receipt.status == "quiesced" and receipt.dst_generation == t.generation:
                self._pending.pop(ticket).release()
            return
        if receipt.status in ("timeout", "unquiesced"):
            # Fail the logical operation once, keeping the actual DMA endpoints
            # leased until a *separate* confirmation of physical quiescence.
            t.timed_out = True
            if t.dst is not None:
                t.dst.quarantined = True
            t.done(False)
            return
        endpoint = t.dst or t.src
        ok = (
            receipt.status == "ok"
            and receipt.actual_bytes == receipt.expected_bytes == self.block_bytes
            and endpoint is not None
            and receipt.dst_generation == t.generation == endpoint.generation
        )
        self._pending.pop(ticket).release()
        t.done(ok)

    def poll(self) -> None:
        for peer, backend in ((False, self.pool), (True, self.peer)):
            if backend is not None:
                for receipt in backend.poll():
                    self.receive(peer, receipt)

    def cancel_staging(self, key: RequestKey) -> None:
        """Cancel private tail traffic, retaining IO pins until receipt."""
        if self.pool is not None:
            for (peer, ticket), transfer in self._pending.items():
                if not peer and transfer.key == key and transfer.prefix.startswith("migration/"):
                    self.pool.cancel(ticket)

    def drain(self) -> None:
        # A PUT completion may launch the relay's GET. Drain each such wave.
        while self.pending:
            wave = tuple(self._pending)
            for backend in (self.pool, self.peer):
                if backend is not None:
                    backend.drain()
            self.poll()
            if any(ticket in self._pending for ticket in wave):
                raise RuntimeError("backend drained without a terminal receipt")
