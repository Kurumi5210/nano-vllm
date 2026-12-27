"""DyCP gather and scatter primitives. LSE is always in natural-log units.

The row map may contain any permutation of distinct output rows and any
number of -1 padding entries. All tensors in a call must share a device.
Only tensor metadata is inspected by the host on the CUDA paths.
"""

from functools import cache
from importlib import import_module
from types import ModuleType
from typing import Literal, TypeAlias

import torch
from torch import Tensor

from . import triton_attn_update

Kernel: TypeAlias = Literal["auto", "torch", "triton", "cuda"]
Pack: TypeAlias = Tensor | tuple[Tensor, Tensor]
_VALUE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@cache
def _extension() -> ModuleType | None:
    try:
        return import_module("nano_dycp._C_cuda")
    except (ImportError, OSError):
        return None


def has_cuda_ext() -> bool:
    return _extension() is not None


def has_triton() -> bool:
    return triton_attn_update.has_triton()


def available_backends() -> tuple[str, ...]:
    """Runnable implementations in auto-selection order."""
    names = []
    if torch.cuda.is_available():
        if has_cuda_ext():
            names.append("cuda")
        if has_triton():
            names.append("triton")
    return (*names, "torch")


def _resolve(backend: Kernel, tensor: Tensor) -> str:
    if backend == "auto":
        if not tensor.is_cuda:
            return "torch"
        if has_cuda_ext():
            return "cuda"
        return "triton" if has_triton() else "torch"
    if backend not in ("cuda", "triton", "torch"):
        raise ValueError(f"unknown DyCP attention backend {backend!r}")
    if backend != "torch" and not tensor.is_cuda:
        raise ValueError(f"{backend} requires CUDA tensors")
    if backend == "cuda" and not has_cuda_ext():
        raise RuntimeError("build nano_dycp._C_cuda with python csrc/cuda/build_cuda_ext.py")
    if backend == "triton" and not has_triton():
        raise RuntimeError("Triton is unavailable")
    return backend


def _check_rows(values: Tensor, indices: Tensor, *others: Tensor | None) -> None:
    if values.ndim != 3 or values.size(-1) == 0 or values.dtype not in _VALUE_DTYPES:
        raise ValueError("expected [T,H,D] values with D > 0 and fp16, bf16 or fp32 dtype")
    if indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("merge_indices must be a vector of int32 or int64")
    if any(x.device != values.device for x in (indices, *others) if x is not None):
        raise ValueError("all tensors must be on the same device")


def _pack_torch(
    out: Tensor, lse: Tensor, indices: Tensor, lengths: Tensor | None, packed: bool
) -> Pack:
    if out.size(0) == 0:
        values = out.new_zeros((indices.numel(), *out.shape[1:]))
        scores = lse.new_full((indices.numel(), lse.size(1)), -torch.inf)
    else:
        rows = indices.clamp_min(0)
        scores = lse.index_select(0, rows)
        valid = indices >= 0
        if lengths is not None:
            valid = valid & (lengths.index_select(0, rows) > 0)
        keep = valid[:, None] & scores.isfinite()
        scores = scores.masked_fill(~keep, -torch.inf)
        values = out.index_select(0, rows).masked_fill_(~keep[..., None], 0)
    if packed:
        return torch.cat((values.float(), scores[..., None]), dim=-1)
    return values, scores


def dycp_pack_for_gather(
    local_out: Tensor,
    local_lse: Tensor,
    merge_indices: Tensor,
    local_kv_lens: Tensor | None = None,
    *,
    packed: bool = True,
    backend: Kernel = "auto",
) -> Pack:
    """Gather team rows, sanitizing padding, empty KV and non-finite LSE.

    Return one fp32 [T_g,H,D+1] tensor or a pair preserving the value dtype.
    """
    _check_rows(local_out, merge_indices, local_lse, local_kv_lens)
    if local_lse.shape != local_out.shape[:2] or local_lse.dtype != torch.float32:
        raise ValueError("local_lse must be fp32 [T,H]")
    if local_kv_lens is not None and (
        local_kv_lens.shape != local_out.shape[:1] or local_kv_lens.dtype != torch.int32
    ):
        raise ValueError("local_kv_lens must be int32 [T]")
    impl = _resolve(backend, local_out)
    args = local_out, local_lse, merge_indices, local_kv_lens, packed
    if impl == "cuda":
        ext = _extension()
        assert ext is not None
        return ext.dycp_pack_for_gather_cuda(*args)
    if impl == "triton":
        return triton_attn_update.dycp_pack_for_gather_triton(*args)
    return _pack_torch(*args)


def dycp_pack_for_gather_ref(
    local_out: Tensor,
    local_lse: Tensor,
    merge_indices: Tensor,
    local_kv_lens: Tensor | None = None,
    *,
    packed: bool = True,
) -> Pack:
    """Pure PyTorch implementation on CPU or CUDA."""
    return dycp_pack_for_gather(
        local_out,
        local_lse,
        merge_indices,
        local_kv_lens,
        packed=packed,
        backend="torch",
    )


def _update_torch(
    values: Tensor,
    lse: Tensor,
    indices: Tensor,
    output: Tensor,
    output_lse: Tensor | None,
) -> None:
    if output.numel() == 0 or not indices.numel():
        return
    rows = indices.long()
    keep = rows >= 0
    valid = lse.isfinite() & keep[None, :, None]
    scores = lse.masked_fill(~valid, -torch.inf)
    maximum = scores.amax(dim=0)
    # A finite shift also makes the all-empty case exp(-inf) = 0.
    weights = (scores - maximum.masked_fill(maximum.isneginf(), 0)).exp()
    denom = weights.sum(dim=0)
    denom.masked_fill_(denom == 0, 1)
    weights.div_(denom)
    if not output.is_cuda:
        # Index only active shard heads, before loading or converting any values.
        weighted = torch.zeros_like(values, dtype=torch.float32)
        weighted[valid] = values[valid].float() * weights[valid].unsqueeze(-1)
        merged = weighted.sum(dim=0)
        output.index_copy_(0, rows[keep], merged[keep].to(output.dtype))
        if output_lse is not None:
            output_lse.index_copy_(0, rows[keep], (maximum + denom.log())[keep])
        return

    # Boolean indexing would run nonzero and synchronize on CUDA. Select
    # zeros before converting or multiplying any data from empty shards.
    clean = torch.where(valid[..., None], values, 0)
    merged = (clean.float() * weights[..., None]).sum(dim=0).to(output.dtype)
    # Sort into destination order with padding last, then scatter exactly
    # the selected rows. The extra mask entry absorbs every padding index.
    count = output.size(0)
    rows = rows.masked_fill(~keep, count)
    order = rows.argsort()
    mask = rows.new_zeros(count + 1, dtype=torch.bool).index_fill_(0, rows, True)[:count]
    output.masked_scatter_(mask[:, None, None], merged.index_select(0, order))
    if output_lse is not None:
        output_lse.masked_scatter_(mask[:, None], (maximum + denom.log()).index_select(0, order))


def dycp_attention_update(
    output: Tensor,
    merge_indices: Tensor,
    *,
    gathered_packed: Tensor | None = None,
    gathered_out: Tensor | None = None,
    gathered_lse: Tensor | None = None,
    output_lse: Tensor | None = None,
    backend: Kernel = "auto",
) -> Tensor:
    """Merge P shards in fp32 and scatter in place. Return the output alias.

    Pass either gathered_packed [P,T_g,H,D+1] or both gathered_out
    [P,T_g,H,D] and gathered_lse [P,T_g,H]. Padding never selects a row.
    """
    _check_rows(output, merge_indices, gathered_packed, gathered_out, gathered_lse, output_lse)
    packed = gathered_packed is not None
    if gathered_packed is not None:
        if gathered_out is not None or gathered_lse is not None:
            raise ValueError("choose one of packed and split inputs")
        if gathered_packed.ndim != 4 or gathered_packed.dtype != torch.float32:
            raise ValueError("gathered_packed must be fp32 [P,T_g,H,D+1]")
        gathered_out = gathered_packed[..., :-1]
        gathered_lse = gathered_packed[..., -1]
    if gathered_out is None or gathered_lse is None:
        raise ValueError("provide gathered_packed or both gathered_out and gathered_lse")
    if (
        gathered_out.ndim != 4
        or gathered_out.size(0) == 0
        or gathered_out.shape[1:] != (merge_indices.numel(), *output.shape[1:])
        or gathered_out.dtype not in _VALUE_DTYPES
    ):
        raise ValueError("expected gathered values [P,T_g,H,D], P > 0")
    if gathered_lse.shape != gathered_out.shape[:3] or gathered_lse.dtype != torch.float32:
        raise ValueError("gathered_lse must be fp32 [P,T_g,H]")
    if output_lse is not None and (
        output_lse.shape != output.shape[:2] or output_lse.dtype != torch.float32
    ):
        raise ValueError("output_lse must be fp32 [T,H]")
    impl = _resolve(backend, output)
    args = gathered_out, gathered_lse, merge_indices, output, output_lse
    if impl == "cuda":
        ext = _extension()
        assert ext is not None
        ext.dycp_attention_update_cuda(*args)
    elif impl == "triton":
        triton_attn_update.dycp_attention_update_triton(*args, packed=packed)
    else:
        _update_torch(*args)
    return output


def dycp_attention_update_ref(
    output: Tensor,
    merge_indices: Tensor,
    *,
    gathered_packed: Tensor | None = None,
    gathered_out: Tensor | None = None,
    gathered_lse: Tensor | None = None,
    output_lse: Tensor | None = None,
) -> Tensor:
    """Pure PyTorch implementation on CPU or CUDA."""
    return dycp_attention_update(
        output,
        merge_indices,
        gathered_packed=gathered_packed,
        gathered_out=gathered_out,
        gathered_lse=gathered_lse,
        output_lse=output_lse,
        backend="torch",
    )
