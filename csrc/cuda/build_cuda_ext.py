"""Build nano_dycp._C_cuda using the active CUDA-enabled PyTorch installation."""

import os
from pathlib import Path
import shutil
import sysconfig
from tempfile import TemporaryDirectory


def main() -> None:
    src = Path(__file__).resolve().parent
    root = src.parents[1]
    target = root / "nano_dycp" / ("_C_cuda" + sysconfig.get_config_var("EXT_SUFFIX"))
    # Keep the ninja build, compiler temporaries and JIT cache local. Publish
    # atomically so an interrupted build cannot damage an existing extension.
    with TemporaryDirectory(prefix=".build-cuda-", dir=src.parent) as tmp:
        os.environ.update(TMPDIR=tmp, TORCH_EXTENSIONS_DIR=tmp, CUDA_CACHE_PATH=tmp)
        import torch
        from torch.utils.cpp_extension import CUDA_HOME, load

        if not torch.version.cuda or CUDA_HOME is None:
            raise SystemExit("Requires CUDA-enabled PyTorch and a CUDA toolkit with nvcc.")
        nvcc = Path(CUDA_HOME) / "bin" / "nvcc"
        if not os.access(nvcc, os.X_OK):
            raise SystemExit(f"Cannot execute {nvcc}. Set CUDA_HOME to the CUDA toolkit.")
        if not shutil.which("ninja"):
            raise SystemExit("PyTorch extension builds require ninja on PATH.")
        if not torch.cuda.is_available() and not os.environ.get("TORCH_CUDA_ARCH_LIST"):
            raise SystemExit("Set TORCH_CUDA_ARCH_LIST when building without a visible GPU.")

        module = load(
            name="_C_cuda",
            sources=[str(src / "dycp_attention_update.cu")],
            build_directory=tmp,
            extra_cflags=["-O3", "-std=c++17", "-fno-fast-math"],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++17",
                "-Xcompiler=-fno-fast-math",
                "--ftz=false",
                "--prec-div=true",
                "--prec-sqrt=true",
            ],
            with_cuda=True,
            verbose=True,
        )
        Path(module.__file__).replace(target)
    print(f"Built {target.relative_to(root)}")


if __name__ == "__main__":
    main()
