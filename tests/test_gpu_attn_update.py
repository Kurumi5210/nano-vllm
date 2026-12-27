"""Verify packing, one-pass scatter, native math, and the MLA worker contract."""

import ast
from contextlib import closing
from itertools import product
from pathlib import Path
import re
import subprocess
import sys
from typing import Literal

import pytest
import torch
from torch import Tensor

from nano_dycp import DomainEngine, RequestSpec, _C
from nano_dycp.backends.cuda import (
    CudaDycpAttentionBackend,
    available_backends,
    dycp_attention_update,
    dycp_attention_update_ref,
    dycp_pack_for_gather,
    dycp_pack_for_gather_ref,
    has_cuda_ext,
    has_triton,
)
from nano_dycp.backends.cuda.ops import Kernel, Pack
from nano_dycp.backends.protocols import AttentionBackend
from nano_dycp.model.deepseek_mla import TinyDeepSeekAdapter
from nano_dycp.model.dense_oracle import DenseOracle

ROOT = Path(__file__).resolve().parents[1]
DTYPES = (torch.float32, torch.float16, torch.bfloat16)
CASES = list(product((2, 4, 8), (8, 32, 128, 512), DTYPES))
ROWS = [5, -1, 1, 6, 0, -1, 3, 8]
DP = [2, 4, 7, 9]
Impl = Literal["ref", "cpp", "triton", "cuda", "torch"]
requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _case(p: int, d: int, dtype: torch.dtype) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    rng = torch.Generator().manual_seed(100 * p + d)
    values = torch.randn(p, 10, 3, d, generator=rng)
    lse = torch.randn(p, 10, 3, generator=rng)
    lens = torch.full((p, 10), 7, dtype=torch.int32)
    lens[0, 5] = 0
    lens[:, 3] = -1
    lse[0, 5] = 500  # finite poison, only lengths can reject it
    lse[:, 6] = -torch.inf
    lse[0, 0] = torch.tensor([torch.inf, -torch.inf, torch.nan])
    lse[1:, 0, 2] = torch.inf  # one all-empty head on a partially valid row
    lse[:, 8] -= 1_000
    lse[:, 1, 0] = torch.linspace(-1_000, 1_000, p)
    missing = (lens[..., None] <= 0) | ~lse.isfinite()
    values[missing] = torch.nan
    values[..., 1][missing] = 1e30
    values[..., 2][missing] = torch.inf
    rows = torch.tensor(ROWS, dtype=torch.int32 if p == 2 else torch.int64)
    return values.to(dtype), lse, rows, lens


def _oracle(
    local: Tensor, lse: Tensor, rows: Tensor, lens: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Explicitly enumerate the visible shards in double precision."""
    p, _, heads, dim = local.shape
    packed = local.new_zeros((p, rows.numel(), heads, dim))
    scores = lse.new_full(packed.shape[:-1], -torch.inf)
    result = torch.zeros_like(local[0], dtype=torch.double)
    result_lse = torch.full_like(lse[0], -torch.inf, dtype=torch.double)
    for t, row in enumerate(rows.tolist()):
        if row < 0:
            continue
        for h in range(heads):
            active = (lens[:, row] > 0) & lse[:, row, h].isfinite()
            if active.any():
                v = local[active, row, h]
                x = lse[active, row, h]
                packed[active, t, h] = v
                scores[active, t, h] = x
                result[row, h] = x.double().softmax(0) @ v.double()
                result_lse[row, h] = x.double().logsumexp(0)
    return packed, scores, result, result_lse


def _layout(x: Tensor, device: str, strided: bool) -> Tensor:
    if not strided:
        return x.contiguous().to(device)
    # Non-unit final stride, storage offset, and gaps between all rows.
    view = torch.empty((*x.shape, 2), dtype=x.dtype, device=device)[..., 1]
    view.copy_(x)
    return view


def _views(buf: Pack) -> tuple[Tensor, Tensor]:
    if isinstance(buf, Tensor):
        return buf[..., :-1], buf[..., -1]
    return buf


def _check_case(
    p: int,
    d: int,
    dtype: torch.dtype,
    impl: Impl,
    packed: bool,
    *,
    strided: bool = False,
) -> tuple[Tensor, Tensor]:
    device = "cpu" if impl in ("cpp", "ref") else "cuda"
    data = _case(p, d, dtype)
    expected_v, expected_l, expected, expected_lse = _oracle(*data)
    local, lse, rows, lens = (_layout(x, device, strided) for x in data)
    for r in range(p):
        args = local[r], lse[r], rows, lens[r]
        buf: Pack
        if impl == "cpp":
            buf = _C.dycp_pack_for_gather_ref(*args, packed=packed)
        elif impl == "ref":
            buf = dycp_pack_for_gather_ref(*args, packed=packed)
        else:
            buf = dycp_pack_for_gather(*args, packed=packed, backend=impl)
        assert isinstance(buf, Tensor) is packed
        v, x = _views(buf)
        assert v.dtype == (torch.float32 if packed else dtype)
        assert x.dtype == torch.float32
        assert torch.equal(v.cpu(), expected_v[r].to(v.dtype))
        assert torch.equal(x.cpu(), expected_l[r])

    # Bypass pack on purpose. Verify update never relies on clean empty values
    # or pre-normalized LSE. Even padding positions contain real input data.
    raw = data[0][:, ROWS]
    raw_lse = data[1][:, ROWS].masked_fill(data[3][:, ROWS, None] <= 0, -torch.inf)
    gathered: Pack
    if packed:
        gathered = _layout(torch.cat((raw.float(), raw_lse[..., None]), -1), device, strided)
        inputs = {"gathered_packed": gathered}
    else:
        gathered = _layout(raw, device, strided), _layout(raw_lse, device, strided)
        inputs = {"gathered_out": gathered[0], "gathered_lse": gathered[1]}

    # Include NaN and signed zero in DP rows. Numeric equality would miss
    # changes to the bit patterns of both.
    out = _layout(torch.full_like(data[0][0], -37), device, strided)
    out_lse = _layout(torch.full_like(data[1][0], 43), device, strided)
    out[2], out_lse[2] = torch.nan, torch.nan
    out[7], out_lse[7] = -0.0, -0.0
    old, old_lse = out.cpu().clone(), out_lse.cpu().clone()
    if impl == "cpp":
        alias = _C.dycp_attention_update_ref(*_views(gathered), rows, out, out_lse)
    elif impl == "ref":
        alias = dycp_attention_update_ref(out, rows, output_lse=out_lse, **inputs)
    else:
        alias = dycp_attention_update(out, rows, output_lse=out_lse, backend=impl, **inputs)
    assert alias is out
    actual, actual_lse = out.cpu(), out_lse.cpu()
    for new, before in ((actual, old), (actual_lse, old_lse)):
        assert torch.equal(new[DP].view(torch.uint8), before[DP].view(torch.uint8))
    selected = [row for row in ROWS if row >= 0]
    empty = expected_lse[selected].isneginf()
    assert (actual[selected][empty] == 0).all()
    assert actual_lse[selected][empty].isneginf().all()
    tol = {torch.float32: 2e-6, torch.float16: 6e-4, torch.bfloat16: 4e-3}[dtype]
    torch.testing.assert_close(actual[selected].double(), expected[selected], atol=2e-6, rtol=tol)
    torch.testing.assert_close(
        actual_lse[selected].double(), expected_lse[selected], atol=2e-6, rtol=1e-7
    )
    return actual[selected], actual_lse[selected]


@pytest.mark.parametrize("p,d,dtype", CASES)
def test_cpu_and_compiled_reference(p: int, d: int, dtype: torch.dtype) -> None:
    for packed in (False, True):
        _check_case(p, d, dtype, "ref", packed)
        _check_case(p, d, dtype, "cpp", packed)


@pytest.mark.parametrize("packed", [False, True])
def test_generic_p_and_strides(packed: bool) -> None:
    _check_case(3, 13, torch.bfloat16, "ref", packed, strided=True)
    _check_case(3, 13, torch.bfloat16, "cpp", packed, strided=True)


def test_dispatch_optional_arguments_and_empty_inputs() -> None:
    assert "torch" in available_backends()
    if not torch.cuda.is_available():
        assert available_backends() == ("torch",)
    rows = torch.tensor([-1, 1, -1])
    src = torch.tensor([[[1, 2]], [[9, -2]]], dtype=torch.float16)
    lse = torch.tensor([[torch.nan], [5.0]])
    packed = dycp_pack_for_gather(src, lse, rows)
    assert isinstance(packed, Tensor)
    host = _C.dycp_pack_for_gather_ref(src, lse, rows)
    assert isinstance(host, Tensor) and torch.equal(packed, host)
    for dest in DTYPES:
        out = torch.full_like(src, 42, dtype=dest)
        dycp_attention_update(out, rows, gathered_packed=packed.unsqueeze(0))
        assert torch.equal(out[0], torch.full_like(out[0], 42))
        assert torch.equal(out[1], src[1])
        _C.dycp_attention_update_ref(packed[None, ..., :-1], packed[None, ..., -1], rows, out)
        assert torch.equal(out[1], src[1])
    for padding in (rows[:0], rows[:1]):
        empty = dycp_pack_for_gather(src[:0], lse[:0], padding)
        assert isinstance(empty, Tensor) and empty.shape == (len(padding), 1, 3)
        host = _C.dycp_pack_for_gather_ref(src[:0], lse[:0], padding)
        assert isinstance(host, Tensor) and torch.equal(empty, host)
        assert (empty[..., :-1] == 0).all() and empty[..., -1].isneginf().all()
        copy = src.clone()
        dycp_attention_update(copy, padding, gathered_packed=empty[None])
        assert torch.equal(copy, src)


def test_invalid_inputs() -> None:
    src = torch.zeros(5, 1, 8)
    lse = torch.zeros(5, 1)
    rows = torch.tensor([2, 1])
    with pytest.raises(ValueError, match="merge_indices"):
        dycp_pack_for_gather(src, lse, rows.float())
    with pytest.raises(ValueError, match="local_kv_lens"):
        dycp_pack_for_gather(src, lse, rows, torch.zeros(4, dtype=torch.int32))
    with pytest.raises(ValueError, match="local_lse"):
        dycp_pack_for_gather(src, lse.half(), rows)
    with pytest.raises(ValueError, match="requires CUDA"):
        dycp_pack_for_gather(src, lse, rows, backend="cuda")
    with pytest.raises(ValueError, match="both"):
        dycp_attention_update(src, rows, gathered_lse=lse[None])
    with pytest.raises(ValueError, match="one of"):
        dycp_attention_update(src, rows, gathered_packed=src[None], gathered_out=src[None])
    with pytest.raises(ValueError, match="gathered values"):
        dycp_attention_update(src, rows, gathered_packed=src[None])


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("pre_w_uv", [False, True])
def test_domain_engine_dense_oracle(packed: bool, pre_w_uv: bool) -> None:
    seed = 39
    oracle = DenseOracle(seed=seed)
    prompt = (3, 20, 7, 11, 13, 17, 1, 31, 8)
    hidden, logits = oracle.forward(prompt)
    decoded = (*prompt, int(logits[-1].argmax()))
    target, scores = oracle.forward(decoded)
    with closing(
        DomainEngine(
            4,
            seed=seed,
            pre_w_uv=pre_w_uv,
            scheduler_backend="python" if pre_w_uv else "cpp",
        )
    ) as engine:
        for worker in engine.workers:
            assert isinstance(worker.model, TinyDeepSeekAdapter)
            backend = CudaDycpAttentionBackend(
                worker.model.spec(), pre_w_uv=pre_w_uv, kernel="torch", packed=packed
            )
            assert isinstance(backend, AttentionBackend)
            worker.attention = backend
        engine.submit(RequestSpec(0, prompt, 2, home_rank=3, target_team=(0, 1, 2, 3)))
        engine.step()
        home = engine.workers[3]
        torch.testing.assert_close(home.hidden.double(), hidden, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(home.logits.double(), logits, rtol=1e-4, atol=1e-4)
        # Put a short DP request beside the CP decode on rank 3.
        short = (5, 4)
        dp_hidden, dp_scores = oracle.forward(short)
        engine.submit(RequestSpec(1, short, 1, home_rank=3, target_team=(3,)))
        plan = engine.step()
        spec = home.model.spec()
        width = spec.v_head_dim if pre_w_uv else spec.kv_lora_rank
        shapes = [op.shape for op in plan.schedule.ops if op.op_kind == "all_gather_into"]
        expected: list[tuple[int, ...]] = (
            [(1, spec.num_heads, width + 1)]
            if packed
            else [(1, spec.num_heads, width), (1, spec.num_heads)]
        )
        assert shapes == expected * spec.num_layers
        for worker, rank in zip(engine.workers, plan.rank_plans, strict=True):
            start = 0
            for query in rank.queries:
                end = start + query.q_len
                expected_hidden, expected_logits = (
                    (target[-1:], scores[-1:])
                    if query.key.request_id == 0
                    else (dp_hidden, dp_scores)
                )
                torch.testing.assert_close(
                    worker.hidden[start:end].double(),
                    expected_hidden,
                    rtol=1e-4,
                    atol=1e-4,
                )
                torch.testing.assert_close(
                    worker.logits[start:end].double(),
                    expected_logits,
                    rtol=1e-4,
                    atol=1e-4,
                )
                start = end
        assert plan.rank_plans[3].num_tokens == 3


def test_kernel_sources_and_portable_header() -> None:
    tree = ast.parse((ROOT / "nano_dycp/backends/cuda/triton_attn_update.py").read_text())
    kernels = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and any(ast.unparse(dec) == "triton.jit" for dec in node.decorator_list)
    }
    for op, layout in product(("pack_for_gather", "attention_update"), ("packed", "split")):
        assert f"_dycp_{op}_{layout}_kernel" in kernels

    src = ROOT / "csrc/cuda"
    for suffix in ("cu", "cuh"):
        code = (src / f"dycp_attention_update.{suffix}").read_text()
        stripped = re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', "", code, flags=re.S)
        stack = []
        pairs = {"(": ")", "[": "]", "{": "}"}
        for ch in stripped:
            if ch in pairs:
                stack.append(pairs[ch])
            elif ch in pairs.values():
                assert stack and ch == stack.pop()
        assert not stack
        assert "cudaDeviceSynchronize" not in stripped and "cudaStreamSynchronize" not in stripped
    # The main build instantiates the templates via pybind. Also check the
    # standalone header with no torch, pybind11, Python or CUDA include paths.
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-x",
            "c++",
            "-fsyntax-only",
            "-",
        ],
        cwd=src,
        input='#include "dycp_attention_update_core.hpp"\n',
        text=True,
        check=True,
    )


def test_gpu_benchmark_dry_run() -> None:
    result = subprocess.run(
        [sys.executable, "benchmarks/bench_gpu_attn_update.py", "--cpu-dry-run"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=90,
        check=True,
    )
    assert "24 shapes passed" in result.stdout
    for impl in ("vllm_2way_loop", "torch_eager", "triton_pway", "cuda_pway"):
        assert impl in result.stdout


@pytest.fixture(scope="module")
def native_cuda() -> None:
    """Build missing native kernels when this host has a usable toolchain."""
    if not has_cuda_ext():
        import shutil
        from torch.utils.cpp_extension import CUDA_HOME

        if CUDA_HOME is None or not (Path(CUDA_HOME) / "bin/nvcc").is_file():
            pytest.skip("no CUDA extension or nvcc")
        if not shutil.which("ninja"):
            pytest.skip("building the CUDA extension requires ninja")
        subprocess.run([sys.executable, "csrc/cuda/build_cuda_ext.py"], cwd=ROOT, check=True)
        from nano_dycp.backends.cuda.ops import _extension

        _extension.cache_clear()
        assert has_cuda_ext()


@requires_gpu
@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("impl", ["torch", "triton", "cuda"])
def test_cuda_parity(
    impl: Literal["torch", "triton", "cuda"],
    packed: bool,
    request: pytest.FixtureRequest,
) -> None:
    if impl == "cuda":
        request.getfixturevalue("native_cuda")
    if impl == "triton" and not has_triton():
        pytest.skip("Triton unavailable")
    for p, d, dtype in [*CASES, (3, 13, torch.float16), (3, 128, torch.float32)]:
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            continue
        results = _check_case(p, d, dtype, impl, packed, strided=p == 3)
        if impl == "cuda" and has_triton():
            other = _check_case(p, d, dtype, "triton", packed, strided=p == 3)
            tol = {torch.float16: 0.0011, torch.bfloat16: 0.009, torch.float32: 3e-6}[dtype]
            torch.testing.assert_close(results[0], other[0], atol=4e-6, rtol=tol)
            torch.testing.assert_close(results[1], other[1], atol=4e-6, rtol=2e-7)

    # Exercise the no-length and no-output-LSE specializations used by
    # callers that already have exact FA2 masks. Widen the split values.
    local = torch.randn(3, 2, 128, device="cuda", dtype=torch.float16)
    local[1] = torch.nan
    lse = torch.zeros(3, 2, device="cuda")
    lse[1] = torch.inf
    rows = torch.tensor([-1, 2, 1], device="cuda")
    buf = dycp_pack_for_gather(local, lse, rows, packed=packed, backend=impl)
    output = torch.full_like(local, 37, dtype=torch.float32)
    if isinstance(buf, Tensor):
        dycp_attention_update(output, rows, gathered_packed=buf[None], backend=impl)
    else:
        dycp_attention_update(
            output, rows, gathered_out=buf[0][None], gathered_lse=buf[1][None], backend=impl
        )
    assert (output[0] == 37).all() and (output[1] == 0).all()
    assert torch.equal(output[2], local[2].float())


@requires_gpu
@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("impl", ["torch", "triton", "cuda"])
def test_cuda_graph_replay(impl: Kernel, packed: bool, request: pytest.FixtureRequest) -> None:
    if impl == "cuda":
        request.getfixturevalue("native_cuda")
    if impl == "triton" and not has_triton():
        pytest.skip("Triton unavailable")
    # Capture pack and merge together. Replay with different source data,
    # padding, shard visibility and scatter destinations at the same addresses.
    p = 4
    src = torch.randn(6, 3, 128, device="cuda", dtype=torch.float16)
    lse = torch.randn(6, 3, device="cuda")
    lengths = torch.ones(6, dtype=torch.int32, device="cuda")
    rows = torch.tensor([3, -1, 0, 5], device="cuda")
    out = torch.empty_like(src)
    scores = torch.empty_like(lse)

    def run() -> None:
        pack = dycp_pack_for_gather(src, lse, rows, lengths, backend=impl, packed=packed)
        if isinstance(pack, Tensor):
            dycp_attention_update(
                out,
                rows,
                gathered_packed=pack.expand(p, -1, -1, -1),
                output_lse=scores,
                backend=impl,
            )
        else:
            v, x = pack
            dycp_attention_update(
                out,
                rows,
                gathered_out=v.expand(p, -1, -1, -1),
                gathered_lse=x.expand(p, -1, -1),
                output_lse=scores,
                backend=impl,
            )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()
    for indices in ([1, -1, 4, 2], [-1, -1, -1, -1], [0, 2, -1, 5]):
        rows.copy_(torch.tensor(indices, device="cuda"))
        src.add_(2)
        lengths[2] = 0
        src[2] = torch.nan
        lse[4, 0] = torch.inf
        src[4, 0] = torch.nan
        scores.fill_(89)
        out.fill_(-37)
        graph.replay()
        expected = torch.full_like(src.cpu(), -37)
        expected_lse = torch.full_like(lse.cpu(), 89)
        v, x = _views(dycp_pack_for_gather_ref(src.cpu(), lse.cpu(), rows.cpu(), lengths.cpu()))
        dycp_attention_update_ref(
            expected,
            rows.cpu(),
            gathered_out=v.expand(p, -1, -1, -1),
            gathered_lse=x.expand(p, -1, -1),
            output_lse=expected_lse,
        )
        assert torch.equal(out.cpu(), expected)
        torch.testing.assert_close(scores.cpu(), expected_lse, atol=2e-6, rtol=2e-6)
