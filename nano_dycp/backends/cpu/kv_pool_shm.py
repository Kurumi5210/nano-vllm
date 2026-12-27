"""Driver-side L2 KV pool with immutable, independent block snapshots."""

from collections import OrderedDict
from threading import Lock

from nano_dycp.core.types import TransferGetCmd, TransferPutCmd

from ._transfer import Block, Command, TransferQueue, copy_block


class LocalShmKVPool(TransferQueue):
    """Access local or shared worker KV views through their registered regions.

    LRU lookup and transfer completion are distinct operations. An intervening
    eviction is an ordinary miss with a zero-byte receipt. Private migration
    keys stage partial tails for exactly one GET, outside the public LRU.
    """

    def __init__(self, capacity_blocks: int | None = None, *, delay_ticks: int = 0):
        super().__init__(delay_ticks, first_ticket=1)
        if capacity_blocks is not None and capacity_blocks < 0:
            raise ValueError("negative L2 capacity")
        self.capacity_blocks = capacity_blocks
        self._blocks: OrderedDict[str, Block] = OrderedDict()
        self._staging: dict[str, Block] = {}
        self._lock = Lock()
        self.reset_counters()

    def reset_counters(self) -> None:
        self.put_blocks = self.get_blocks = self.bytes_put = self.bytes_get = 0

    def lookup(self, keys: list[str]) -> list[bool]:
        with self._lock:
            hits = [key in self._blocks for key in keys]
            for key, hit in zip(keys, hits, strict=True):
                if hit:
                    self._blocks.move_to_end(key)
            return hits

    def evict(self, prefix_key: str) -> None:
        with self._lock:
            self._blocks.pop(prefix_key, None)
            self._staging.pop(prefix_key, None)

    def submit_get(self, cmd: TransferGetCmd) -> int:
        return self._submit("get", cmd)

    def submit_put(self, cmd: TransferPutCmd) -> int:
        return self._submit("put", cmd)

    def _complete(self, ticket: int, *, cancel: bool = False) -> None:
        job = self._jobs[ticket]
        super()._complete(ticket, cancel=cancel)
        # Private relay objects have one consumer, including failed GETs
        # whose injected receipt bypassed the copy entirely.
        if job.receipt.prefix_key.startswith("migration/") and (
            isinstance(job.cmd, TransferGetCmd)
            or isinstance(job.cmd, TransferPutCmd)
            and job.receipt.dst_generation != job.cmd.src_generation
        ):
            self.evict(job.receipt.prefix_key)

    def _execute(self, cmd: Command) -> str:
        assert isinstance(cmd, (TransferPutCmd, TransferGetCmd))
        key = cmd.prefix_key
        private = key.startswith("migration/")
        if isinstance(cmd, TransferPutCmd):
            block = self._block(cmd.src_rank, cmd.src_block, cmd)
            if not block:
                return "invalid_source"
            snapshot = {k: data.clone() for k, data in block.items()}
            with self._lock:
                if private:
                    self._staging[key] = snapshot
                else:
                    self._blocks[key] = snapshot
                    self._blocks.move_to_end(key)
                    if (
                        self.capacity_blocks is not None
                        and len(self._blocks) > self.capacity_blocks
                    ):
                        self._blocks.popitem(last=False)
            self.put_blocks += 1
            self.bytes_put += cmd.expected_bytes
        else:
            with self._lock:
                source = self._staging.get(key) if private else self._blocks.get(key)
                if source is None:
                    return "miss"
                if not private:
                    self._blocks.move_to_end(key)
            dst = self._block(cmd.dst_rank, cmd.dst_block, cmd)
            if not copy_block(source, dst):
                return "invalid_destination"
            self.get_blocks += 1
            self.bytes_get += cmd.expected_bytes
        return "ok"

    def unregister(self) -> None:
        super().unregister()
        self._staging.clear()
