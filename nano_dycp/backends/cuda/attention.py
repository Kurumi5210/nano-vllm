"""Group-local P-way merge for the paged MLA worker."""

from dataclasses import replace

import torch
from torch import Tensor

from nano_dycp.backends.cpu.attention import CpuMlaAttentionBackend, LengthMode
from nano_dycp.backends.protocols import CommBackend
from nano_dycp.core.collective import BuddyGroupRegistry
from nano_dycp.core.types import (
    AttentionCapabilities,
    DeviceFeedback,
    ModelSpec,
    PreparedStep,
    RankPlan,
)

from .ops import Kernel, dycp_attention_update, dycp_pack_for_gather


def _rows(indices: tuple[int, ...], device: torch.device) -> Tensor:
    # The same immutable rank plan is reused by every layer. Stage before
    # capture, and keep CPU and multi-GPU copies separate.
    return torch.tensor(indices, dtype=torch.int64).to(device, non_blocking=True)


class CudaDycpAttentionBackend(CpuMlaAttentionBackend):
    """Use the worker's projection order and the reference paged local attention.

    For GPU workers, set device to stage the plan on that GPU in prepare().
    The communication backend owns stream ordering for all_gather_into.
    """

    def __init__(
        self,
        spec: ModelSpec,
        pre_w_uv: bool = True,
        *,
        kernel: Kernel = "auto",
        packed: bool = True,
        device: torch.device | str | None = None,
        length_mode: LengthMode = "HOST_EXACT",
    ) -> None:
        super().__init__(spec, pre_w_uv, length_mode)
        if kernel not in ("auto", "torch", "cuda", "triton"):
            raise ValueError(f"unknown DyCP attention backend {kernel!r}")
        self.kernel = kernel
        self.packed = packed
        self.device = torch.device(device or ("cuda" if kernel in ("triton", "cuda") else "cpu"))

    def capabilities(self) -> AttentionCapabilities:
        return replace(
            super().capabilities(), gather_layout="packed_fp32" if self.packed else "split"
        )

    def prepare(
        self, rank_plan: RankPlan, prev_feedback: DeviceFeedback | None, slot_id: int
    ) -> PreparedStep:
        step = super().prepare(rank_plan, prev_feedback, slot_id)
        lengths = step.local_kv_lens.to(self.device, dtype=torch.int32, non_blocking=True)
        return replace(
            step,
            merge_rows=tuple(
                _rows(indices, lengths.device)
                for _, indices in step.rank_plan.per_group_merge_indices
            ),
            token_ids=step.token_ids.to(self.device, non_blocking=True),
            positions=step.positions.to(self.device, non_blocking=True),
            local_kv_lens=lengths,
            write_slots=step.write_slots.to(self.device, non_blocking=True),
            block_tables=step.block_tables.to(self.device, non_blocking=True),
            is_padding=step.is_padding.to(self.device, non_blocking=True),
            device_mask=None
            if step.device_mask is None
            else step.device_mask.to(self.device, non_blocking=True),
        )

    def merge(
        self,
        prepared: PreparedStep,
        local_out: Tensor,
        local_lse: Tensor,
        comm: CommBackend,
        layer_id: int,
    ) -> Tensor:
        plan = prepared.rank_plan
        dim = self.spec.v_head_dim if self.pre_w_uv else self.spec.kv_lora_rank
        if local_out.shape != (*local_lse.shape, dim):
            raise ValueError("projection width does not match the scheduled MLA mode")
        registry = BuddyGroupRegistry(plan.world_size)
        lengths = prepared.local_kv_lens.to(local_out.device, dtype=torch.int32, non_blocking=True)

        for i, (gid, indices) in enumerate(plan.per_group_merge_indices):
            rows = (
                prepared.merge_rows[i].to(local_out.device, non_blocking=True)
                if prepared.merge_rows
                else _rows(indices, local_out.device)
            )
            count = len(registry.members(gid))
            pack = dycp_pack_for_gather(
                local_out,
                local_lse,
                rows,
                lengths,
                packed=self.packed,
                backend=self.kernel,
            )
            with comm.session(gid, prepared.slot_id):
                parts = (pack,) if isinstance(pack, Tensor) else pack
                gathered = []
                for part in parts:
                    dst = self._gather_buffer(prepared, gid, count, part)
                    comm.all_gather_into(gid, dst.flatten(0, 1), part).wait()
                    gathered.append(dst)
                if self.packed:
                    dycp_attention_update(
                        local_out,
                        rows,
                        gathered_packed=gathered[0],
                        backend=self.kernel,
                    )
                else:
                    dycp_attention_update(
                        local_out,
                        rows,
                        gathered_out=gathered[0],
                        gathered_lse=gathered[1],
                        backend=self.kernel,
                    )
        return local_out
