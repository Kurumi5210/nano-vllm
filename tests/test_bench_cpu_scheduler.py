"""Smoke test the public benchmark CLI, including its spawned worker lifecycle."""

import json
import math
from pathlib import Path
import subprocess
import sys


def test_quick_cpu_scheduler_benchmark() -> None:
    run = subprocess.run(
        [sys.executable, "benchmarks/bench_cpu_scheduler.py", "--quick", "--json"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    report = json.loads(run.stdout)
    sizes = report["batch_sizes"]
    rows = {(r["stage"], r["mode"], r["batch_size"]): r for r in report["results"]}
    modes = {
        "scheduler_core": ["Python", "C++"],
        "binding": ["Python", "C++"],
        "transport": ["Plan v1 + ShmBroadcast"],
        "end_to_end": [
            "Python Sync",
            "Python ZOS",
            "C++ Sync",
            "C++ ZOS + ShmBroadcast",
        ],
    }
    assert report["world_size"] >= 2 and report["warmup"] > 0 and report["samples"] > 1
    assert 1 in sizes and max(sizes) >= 8
    assert set(rows) == {
        (stage, mode, size)
        for stage, variants in modes.items()
        for mode in variants
        for size in sizes
    }
    for row in rows.values():
        assert 0 < row["p50_us"] <= row["p95_us"] <= row["p99_us"] < math.inf
    cpp = rows["scheduler_core", "C++", max(sizes)]
    python = rows["scheduler_core", "Python", max(sizes)]
    assert cpp["p50_us"] < python["p50_us"]
