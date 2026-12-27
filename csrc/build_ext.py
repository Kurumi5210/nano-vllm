"""Build the standalone CPU extension with the active interpreter and torch headers."""

from importlib.util import find_spec
from pathlib import Path
import os
import subprocess
import sysconfig
from tempfile import TemporaryDirectory


def main() -> None:
    src = Path(__file__).resolve().parent
    torch = find_spec("torch")
    if torch is None or not torch.origin:
        raise RuntimeError("torch with bundled pybind11 headers is required")
    headers = Path(torch.origin).parent / "include"
    if not (headers / "pybind11/pybind11.h").is_file():
        raise FileNotFoundError(f"missing pybind11 headers under {headers}")

    target = src.parent / "nano_dycp" / ("_C" + sysconfig.get_config_var("EXT_SUFFIX"))
    # Compile into a private directory. An interrupted or concurrent build must
    # never truncate an extension already mapped into a running interpreter.
    with TemporaryDirectory(dir=src, prefix=".build-") as tmp:
        output = Path(tmp) / target.name
        command = [
            "g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-fvisibility=hidden",
            "-Wall", "-Wextra", "-I" + sysconfig.get_path("include"), "-I" + str(headers),
            "pybind_module.cpp", "shm_broadcast.cpp", "-lrt", "-lpthread", "-o", str(output),
        ]
        subprocess.run(command, cwd=src, env={**os.environ, "TMPDIR": tmp}, check=True)
        output.replace(target)
    print(f"Built {target.relative_to(src.parent)}")


if __name__ == "__main__":
    main()
