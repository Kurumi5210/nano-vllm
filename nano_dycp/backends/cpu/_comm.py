"""Contracts shared by the synchronous CPU communication backends."""

from dataclasses import dataclass, field

from torch import Tensor

from nano_dycp.backends.protocols import EventHandle
from nano_dycp.core.collective import CollectiveOp


class CompletedWork:
    def wait(self) -> None:
        pass


@dataclass
class ScratchSession:
    consumers: list[EventHandle] = field(default_factory=list)
    active: bool = True

    def retain_until(self, event: EventHandle) -> None:
        assert self.active, "consumer registered after session closed"
        self.consumers.append(event)

    def reusable(self) -> bool:
        return not self.active and all(e.query() for e in self.consumers)


def check_collective(
    rank: int, op: CollectiveOp, group_id: int, kind: str, inp: Tensor, src: int | None
) -> None:
    actual = (group_id, kind, tuple(inp.shape), str(inp.dtype).removeprefix("torch."), src)
    expected = (op.group_id, op.op_kind, op.shape, op.dtype, op.group_src)
    assert actual == expected, f"rank {rank} at {op.order_key}: {actual} != {expected}"
