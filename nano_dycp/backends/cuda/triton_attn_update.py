"""Triton pack and P-way attention merge. Each program owns one token/head."""

import torch
from torch import Tensor

try:
    import triton  # type: ignore[import-not-found,import-untyped]
    import triton.language as tl  # type: ignore[import-not-found,import-untyped]
except (ImportError, OSError):
    triton = None


def has_triton() -> bool:
    return triton is not None


if triton is not None:

    @triton.jit
    def _normalize_lse(x):
        # Both comparisons are ordered, so NaN also becomes -inf.
        return tl.where((x > -float("inf")) & (x < float("inf")), x, -float("inf"))

    @triton.jit
    def _load_lse(ptr, valid):
        return _normalize_lse(tl.load(ptr, mask=valid, other=-float("inf")))

    @triton.jit
    def _pack_row(
        Out, Lse, Indices, Lengths, Dst, DstLse,
        T, stride_t, stride_h, stride_d, stride_lt, stride_lh, stride_i, stride_len,
        H: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        t = pid // H
        h = pid % H
        row = tl.load(Indices + t * stride_i).to(tl.int64)
        valid = (row >= 0) & (row < T)
        if Lengths is not None:
            valid = tl.load(Lengths + row * stride_len, mask=valid, other=0) > 0
        lse = _load_lse(Lse + row * stride_lt + h * stride_lh, valid)
        valid = valid & (lse > -float("inf"))
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < D
        values = tl.load(
            Out + row * stride_t + h * stride_h + offs_d * stride_d,
            mask=d_mask & valid, other=0.0,
        )
        tl.store(Dst + offs_d, values.to(Dst.dtype.element_ty), mask=d_mask)
        tl.store(DstLse, lse)

    @triton.jit
    def _dycp_pack_for_gather_packed_kernel(
        Out, Lse, Indices, Lengths, Packed,
        T, stride_t, stride_h, stride_d, stride_lt, stride_lh, stride_i, stride_len,
        H: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        dst = Packed + tl.program_id(0).to(tl.int64) * (D + 1)
        _pack_row(
            Out, Lse, Indices, Lengths, dst, dst + D,
            T, stride_t, stride_h, stride_d, stride_lt, stride_lh, stride_i, stride_len,
            H, D, BLOCK_D,
        )

    @triton.jit
    def _dycp_pack_for_gather_split_kernel(
        Out, Lse, Indices, Lengths, PackedOut, PackedLse,
        T, stride_t, stride_h, stride_d, stride_lt, stride_lh, stride_i, stride_len,
        H: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        _pack_row(
            Out, Lse, Indices, Lengths, PackedOut + pid * D, PackedLse + pid,
            T, stride_t, stride_h, stride_d, stride_lt, stride_lh, stride_i, stride_len,
            H, D, BLOCK_D,
        )

    @triton.jit
    def _reduce_shards(
        value_ptr, lse_ptr, n_ranks, stride_p, stride_d, stride_lp, offs_d, d_mask, row_valid,
        P: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        maximum = tl.full((), -float("inf"), tl.float32)
        if P > 0:
            for r in tl.static_range(P):
                maximum = tl.maximum(maximum, _load_lse(lse_ptr + r * stride_lp, row_valid))
        else:
            for r in range(n_ranks):
                maximum = tl.maximum(maximum, _load_lse(lse_ptr + r * stride_lp, row_valid))

        # Keep the arithmetic defined even when every shard is empty.
        has_valid = maximum > -float("inf")
        safe_max = tl.where(has_valid, maximum, 0.0)
        denom = tl.full((), 0.0, tl.float32)
        if P > 0:
            for r in tl.static_range(P):
                x = _load_lse(lse_ptr + r * stride_lp, row_valid)
                denom += tl.where(x > -float("inf"), tl.exp(x - safe_max), 0.0)
        else:
            for r in range(n_ranks):
                x = _load_lse(lse_ptr + r * stride_lp, row_valid)
                denom += tl.where(x > -float("inf"), tl.exp(x - safe_max), 0.0)

        # Mask the load itself so empty shards cannot contribute 0 * NaN.
        safe_denom = tl.where(denom > 0.0, denom, 1.0)
        acc = tl.full((BLOCK_D,), 0.0, tl.float32)
        if P > 0:
            for r in tl.static_range(P):
                x = _load_lse(lse_ptr + r * stride_lp, row_valid)
                valid_r = row_valid & (x > -float("inf")) & (denom > 0.0)
                w_r = tl.where(valid_r, tl.exp(x - safe_max) / safe_denom, 0.0)
                ptr = value_ptr + r * stride_p + offs_d * stride_d
                v = tl.load(ptr, mask=d_mask & valid_r, other=0.0).to(tl.float32)
                acc += w_r * v
        else:
            for r in range(n_ranks):
                x = _load_lse(lse_ptr + r * stride_lp, row_valid)
                valid_r = row_valid & (x > -float("inf")) & (denom > 0.0)
                w_r = tl.where(valid_r, tl.exp(x - safe_max) / safe_denom, 0.0)
                ptr = value_ptr + r * stride_p + offs_d * stride_d
                v = tl.load(ptr, mask=d_mask & valid_r, other=0.0).to(tl.float32)
                acc += w_r * v

        merged_lse = tl.where(
            has_valid & (denom > 0.0), maximum + tl.log(safe_denom), -float("inf")
        )
        return acc, merged_lse

    @triton.jit
    def _merge_row(
        Values, Lse, Indices, Output, OutputLse, T, n_ranks,
        stride_p, stride_t, stride_h, stride_d, stride_lp, stride_lt, stride_lh, stride_i,
        stride_ot, stride_oh, stride_od, stride_olt, stride_olh,
        P: tl.constexpr, H: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        t = pid // H
        h = pid % H
        row = tl.load(Indices + t * stride_i).to(tl.int64)
        row_valid = (row >= 0) & (row < T)
        lse_ptr = Lse + t * stride_lt + h * stride_lh
        value_ptr = Values + t * stride_t + h * stride_h
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < D
        acc, merged_lse = _reduce_shards(
            value_ptr, lse_ptr, n_ranks, stride_p, stride_d, stride_lp,
            offs_d, d_mask, row_valid, P, BLOCK_D,
        )
        dst = Output + row * stride_ot + h * stride_oh
        tl.store(dst + offs_d * stride_od, acc.to(Output.dtype.element_ty), mask=d_mask & row_valid)
        if OutputLse is not None:
            tl.store(OutputLse + row * stride_olt + h * stride_olh, merged_lse, mask=row_valid)

    @triton.jit
    def _dycp_attention_update_packed_kernel(
        Packed, Indices, Output, OutputLse, T, n_ranks,
        stride_p, stride_t, stride_h, stride_d, stride_i,
        stride_ot, stride_oh, stride_od, stride_olt, stride_olh,
        P: tl.constexpr, H: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        _merge_row(
            Packed, Packed + D * stride_d, Indices, Output, OutputLse, T, n_ranks,
            stride_p, stride_t, stride_h, stride_d, stride_p, stride_t, stride_h, stride_i,
            stride_ot, stride_oh, stride_od, stride_olt, stride_olh, P, H, D, BLOCK_D,
        )

    @triton.jit
    def _dycp_attention_update_split_kernel(
        Values, Lse, Indices, Output, OutputLse, T, n_ranks,
        stride_p, stride_t, stride_h, stride_d, stride_lp, stride_lt, stride_lh, stride_i,
        stride_ot, stride_oh, stride_od, stride_olt, stride_olh,
        P: tl.constexpr, H: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        _merge_row(
            Values, Lse, Indices, Output, OutputLse, T, n_ranks,
            stride_p, stride_t, stride_h, stride_d, stride_lp, stride_lt, stride_lh, stride_i,
            stride_ot, stride_oh, stride_od, stride_olt, stride_olh, P, H, D, BLOCK_D,
        )


def dycp_pack_for_gather_triton(
    local_out: Tensor,
    local_lse: Tensor,
    merge_indices: Tensor,
    local_kv_lens: Tensor | None = None,
    packed: bool = True,
) -> Tensor | tuple[Tensor, Tensor]:
    """Pack validated inputs into fresh contiguous communication buffers."""
    if triton is None:
        raise RuntimeError("Triton is unavailable")
    t, h, d = local_out.shape
    tg = merge_indices.numel()
    dst: tuple[Tensor, ...]
    if packed:
        kernel = _dycp_pack_for_gather_packed_kernel
        dst = (local_out.new_empty((tg, h, d + 1), dtype=torch.float32),)
    else:
        kernel = _dycp_pack_for_gather_split_kernel
        dst = (local_out.new_empty((tg, h, d)), local_lse.new_empty((tg, h)))
    if tg * h:
        with torch.cuda.device(local_out.device):
            kernel[(tg * h,)](
                local_out, local_lse, merge_indices, local_kv_lens, *dst, t,
                *local_out.stride(), *local_lse.stride(), merge_indices.stride(0),
                local_kv_lens.stride(0) if local_kv_lens is not None else 0,
                H=h, D=d, BLOCK_D=triton.next_power_of_2(d), num_warps=1 if d <= 128 else 4,
            )
    return dst[0] if packed else (dst[0], dst[1])


def dycp_attention_update_triton(
    gathered_out: Tensor,
    gathered_lse: Tensor,
    merge_indices: Tensor,
    output: Tensor,
    output_lse: Tensor | None = None,
    packed: bool = False,
) -> None:
    """Scatter in place. Packed inputs are views of the same D+1 buffer."""
    if triton is None:
        raise RuntimeError("Triton is unavailable")
    p, tg, h, d = gathered_out.shape
    if not tg * h:
        return
    src: tuple[Tensor, ...]
    if packed:
        kernel = _dycp_attention_update_packed_kernel
        src = (gathered_out,)
        strides = gathered_out.stride()
    else:
        kernel = _dycp_attention_update_split_kernel
        src = (gathered_out, gathered_lse)
        strides = (*gathered_out.stride(), *gathered_lse.stride())
    lse_strides = output_lse.stride() if output_lse is not None else (0, 0)
    with torch.cuda.device(output.device):
        kernel[(tg * h,)](
            *src, merge_indices, output, output_lse, output.size(0), p,
            *strides, merge_indices.stride(0), *output.stride(), *lse_strides,
            P=p if p in (2, 4, 8) else 0, H=h, D=d,
            BLOCK_D=triton.next_power_of_2(d), num_warps=1 if d <= 128 else 4,
        )
