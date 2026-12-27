"""Time the merge and scatter of gathered fp16 outputs and fp32 LSEs.

The vllm_2way_loop baseline runs P-1 vLLM merge_attn_states calls when
available, falling back to the local two-shard primitive otherwise.
Setup, packing, communication and correctness checks are outside CUDA events.
Effective GB/s counts each input, index and selected output once, excluding
intermediates so all implementations have the same useful byte count.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from functools import partial
from importlib import import_module
from itertools import product
from pathlib import Path
import sys
from typing import Literal

import torch
from torch import Tensor

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nano_dycp.backends.cuda import dycp_attention_update, has_cuda_ext, has_triton

Kernel = Literal["torch", "triton", "cuda"]


def _has_vllm_merge() -> bool:
    try:
        import_module("vllm._C")
    except (ImportError, OSError):
        return False
    return hasattr(torch.ops._C, "merge_attn_states")


def vllm_2way_loop(
    values: Tensor,
    lse: Tensor,
    rows: Tensor,
    out: Tensor,
    out_lse: Tensor,
    kernel: Kernel | Literal["vllm"],
) -> Callable[[], None]:
    """Fold pairs into scratch and scatter only the final pair."""
    p = values.size(0)
    if kernel == "vllm":
        # vLLM expects contiguous [H,T] LSE, and has no scatter argument.
        x = lse.transpose(1, 2).contiguous()
        v_tmp, x_tmp = torch.empty_like(values), torch.empty_like(x)
        v_tmp[0].copy_(values[0])
        x_tmp[0].copy_(x[0])
        merges = [
            partial(
                torch.ops._C.merge_attn_states,
                v_tmp[i],
                x_tmp[i],
                v_tmp[i - 1],
                x_tmp[i - 1],
                values[i],
                x[i],
            )
            for i in range(1, p)
        ]

        def run_vllm() -> None:
            for merge in merges:
                merge()
            out.index_copy_(0, rows, v_tmp[-1])
            out_lse.index_copy_(0, rows, x_tmp[-1].T)

        return run_vllm

    identity = torch.arange(values.size(1), device=rows.device, dtype=rows.dtype)

    def pairs(x: Tensor) -> Tensor:
        buf = x.new_empty((p - 1, 2, *x.shape[1:]))
        buf[0, 0].copy_(x[0])
        buf[:, 1].copy_(x[1:])
        return buf

    pair_values, pair_lse = pairs(values), pairs(lse)
    calls = []
    for i in range(p - 1):
        last = i == p - 2
        calls.append(
            partial(
                dycp_attention_update,
                out if last else pair_values[i + 1, 0],
                rows if last else identity,
                gathered_out=pair_values[i],
                gathered_lse=pair_lse[i],
                output_lse=out_lse if last else pair_lse[i + 1, 0],
                backend=kernel,
            )
        )

    def run() -> None:
        for call in calls:
            call()

    return run


def latency_us(run: Callable[[], object], warmup: int, iters: int) -> float:
    for _ in range(warmup):
        run()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        run()
    end.record()
    end.synchronize()
    return 1_000 * start.elapsed_time(end) / iters


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cpu-dry-run", action="store_true", help="check all shapes without timing"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()
    if min(args.warmup, args.iters) < 1:
        parser.error("warmup and iters must be positive")
    if not args.cpu_dry_run and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --cpu-dry-run to check the benchmark.")

    torch.manual_seed(17)
    device = "cpu" if args.cpu_dry_run else "cuda"
    if args.cpu_dry_run:
        torch.set_num_threads(1)
    kernels: dict[str, Kernel] = {"torch_eager": "torch"}
    if not args.cpu_dry_run and has_triton():
        kernels["triton_pway"] = "triton"
    else:
        print("Skipping triton_pway (requires CUDA and Triton)")
    if not args.cpu_dry_run and has_cuda_ext():
        kernels["cuda_pway"] = "cuda"
    else:
        print("Skipping cuda_pway (requires CUDA and nano_dycp._C_cuda)")
    binary: Kernel | Literal["vllm"]
    if not args.cpu_dry_run and _has_vllm_merge():
        binary = "vllm"
        print("vllm_2way_loop uses vLLM merge_attn_states and index_copy_")
    else:
        binary = next(reversed(kernels.values()))
        print(f"vllm_2way_loop uses P-1 local binary merges with backend={binary}")
    if not args.cpu_dry_run:
        print(
            f"{'implementation':<16} {'P':>2} {'T_g':>4} {'H':>3} {'D':>4} {'us':>10} {'GB/s':>10}"
        )

    h = 16
    shapes = list(product((2, 4, 8), (1, 4, 16, 64), (128, 512)))
    for p, t, d in shapes:
        values = torch.randn((p, t, h, d), dtype=torch.float16, device=device)
        lse = torch.randn((p, t, h), dtype=torch.float32, device=device)
        rows = torch.randperm(2 * t, device=device)[:t]
        useful_bytes = values.nbytes + lse.nbytes + rows.nbytes + values[0].nbytes + lse[0].nbytes
        out = values.new_zeros((2 * t, h, d))
        out_lse = lse.new_zeros((2 * t, h))
        expected = torch.zeros_like(out)
        expected_lse = torch.zeros_like(out_lse)
        expected[rows] = (values.float() * lse.softmax(0)[..., None]).sum(0).half()
        expected_lse[rows] = lse.logsumexp(0)

        runs: dict[str, Callable[[], object]] = {
            "vllm_2way_loop": vllm_2way_loop(values, lse, rows, out, out_lse, binary)
        }
        for name, kernel in kernels.items():
            runs[name] = partial(
                dycp_attention_update,
                out,
                rows,
                gathered_out=values,
                gathered_lse=lse,
                output_lse=out_lse,
                backend=kernel,
            )
        for name, run in runs.items():
            out.zero_()
            out_lse.zero_()
            run()
            # Binary folds round the intermediate values to fp16 after each pair.
            torch.testing.assert_close(out, expected, atol=0.003, rtol=0.003)
            torch.testing.assert_close(out_lse, expected_lse, atol=2e-6, rtol=2e-6)
            if not args.cpu_dry_run:
                us = latency_us(run, args.warmup, args.iters)
                gb_s = useful_bytes / (us * 1_000)
                print(f"{name:<16} {p:2d} {t:4d} {h:3d} {d:4d} {us:10.3f} {gb_s:10.2f}")
    if args.cpu_dry_run:
        print(f"CPU dry run: {len(shapes)} shapes passed for {', '.join(runs)}")


if __name__ == "__main__":
    main()
