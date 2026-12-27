"""CPU tick latency, in microseconds. Each boundary is timed independently.

Python Sync records the actual TinyDeepSeek plans and completions. Replay the
same trace for core transitions, binding through the owned Plan v1 frame, and
encode/send/receive/decode/ack without model execution. All four end-to-end
runs use spawned Gloo ranks and ShmBroadcast so the transport is held fixed.
Exclude startup, submission, warmup (including prefill) and the final flush.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nano_dycp._C import ShmBroadcast
from nano_dycp.backends.cpu.comm_gloo import MultiProcessDomainEngine
from nano_dycp.core.abi import pack_step_plan, unpack_step_plan
from nano_dycp.core.types import ModelSpec, RequestHandle, StepPlan
from nano_dycp.scheduler.cpp_scheduler import CppSchedulerCore
from nano_dycp.scheduler.interface import EventBatch, RequestSpec
from nano_dycp.scheduler.py_scheduler import PythonSchedulerCore


@dataclass(frozen=True)
class Config:
    world_size: int
    batch_sizes: tuple[int, ...]
    warmup: int
    samples: int

    @property
    def steps(self) -> int:
        return self.warmup + self.samples

    @property
    def budget(self) -> int:
        # Every three-token prompt fits in the same prefill tick.
        return 3 * math.ceil(max(self.batch_sizes) / self.world_size)

    @property
    def blocks(self) -> int:
        pages = math.ceil((3 + self.steps) / ModelSpec().block_size)
        return pages * math.ceil(max(self.batch_sizes) / self.world_size)


@dataclass
class Trace:
    requests: tuple[RequestSpec, ...]
    plans: list[StepPlan] = field(default_factory=list)
    events: list[EventBatch] = field(default_factory=list)


@dataclass(frozen=True)
class Result:
    stage: str
    mode: str
    batch_size: int
    p50_us: float
    p95_us: float
    p99_us: float


def summarize(cfg: Config, stage: str, mode: str, trace: Trace, times: list[int]) -> Result:
    samples = sorted(times[cfg.warmup :])
    if len(samples) != cfg.samples:
        raise RuntimeError("incomplete timing window")

    def percentile(p: int) -> float:
        return samples[math.ceil(p * len(samples) / 100) - 1] / 1_000

    return Result(stage, mode, len(trace.requests), percentile(50), percentile(95), percentile(99))


def end_to_end(cfg: Config, traces: list[Trace]) -> list[Result]:
    results = []
    reference = None
    modes: tuple[tuple[Literal["python", "cpp"], bool, str], ...] = (
        ("python", False, "Python Sync"),
        ("python", True, "Python ZOS"),
        ("cpp", False, "C++ Sync"),
        ("cpp", True, "C++ ZOS + ShmBroadcast"),
    )
    for backend, zos, label in modes:
        with MultiProcessDomainEngine(
            cfg.world_size,
            scheduler_backend=backend,
            zos_enabled=zos,
            blocks_per_rank=cfg.blocks,
            max_tokens_per_rank=cfg.budget,
        ) as engine:
            outputs: dict[RequestHandle, tuple[int, ...]] = {}
            for trace in traces:
                handles = [engine.submit(req) for req in trace.requests]
                times = []
                for _ in range(cfg.steps):
                    start = time.perf_counter_ns()
                    plan = engine.step()
                    times.append(time.perf_counter_ns() - start)
                    if sum(len(r.queries) for r in plan.rank_plans) != len(handles):
                        raise RuntimeError("tick did not execute the full DP batch")
                    if reference is None:
                        trace.plans.append(plan)
                        trace.events.append(engine.last_events)
                    del plan
                finished = engine.run()
                outputs.update((h, finished[h]) for h in handles)
                results.append(summarize(cfg, "end_to_end", label, trace, times))
            if reference is None:
                reference = outputs
            elif outputs != reference:
                raise RuntimeError(f"{label} diverged from the Python Sync trace")
    return results


def advance_ns(
    core: PythonSchedulerCore | CppSchedulerCore,
    events: EventBatch,
    binding: bool,
    expected: StepPlan,
) -> int:
    if not binding:
        if isinstance(core, CppSchedulerCore):
            # Native steady_clock isolates the transition under a released GIL.
            return core._native._measure_advance_ns(events)
        start = time.perf_counter_ns()
        plan = core.advance(events)
        elapsed = time.perf_counter_ns() - start
        if plan != expected:
            raise RuntimeError("scheduler replay diverged")
    else:
        if isinstance(core, CppSchedulerCore):
            start = time.perf_counter_ns()
            frame = core.advance_bytes(events)
        else:
            start = time.perf_counter_ns()
            frame = pack_step_plan(core.advance(events))
        elapsed = time.perf_counter_ns() - start
        if frame != pack_step_plan(expected):
            raise RuntimeError("Plan v1 replay diverged")
    return elapsed


def scheduling(cfg: Config, traces: list[Trace]) -> list[Result]:
    results = []
    for stage in ("scheduler_core", "binding"):
        for cls, label in ((PythonSchedulerCore, "Python"), (CppSchedulerCore, "C++")):
            with closing(
                cls(
                    cfg.world_size,
                    blocks_per_rank=cfg.blocks,
                    max_tokens_per_rank=cfg.budget,
                )
            ) as core:
                for trace in traces:
                    for req in trace.requests:
                        core.submit(req)
                    events = EventBatch()
                    times = []
                    for plan, current in zip(trace.plans, trace.events, strict=True):
                        times.append(advance_ns(core, events, stage == "binding", plan))
                        events = current
                    core.retire(events)
                    if core.has_pending:
                        raise RuntimeError("incomplete scheduler replay")
                    results.append(summarize(cfg, stage, label, trace, times))
    return results


def receive(name: str, rank: int) -> None:
    torch.set_num_threads(1)
    with closing(ShmBroadcast.attach(name, rank)) as reader:
        while frame := reader.recv(timeout_ms=30_000):
            plan = unpack_step_plan(frame)
            reader.ack(plan.tick)


def transport(cfg: Config, traces: list[Trace]) -> list[Result]:
    results = []
    ctx = mp.get_context("spawn")
    with closing(ShmBroadcast.create(cfg.world_size)) as writer:
        children = []
        try:
            for rank in range(cfg.world_size):
                proc = ctx.Process(target=receive, args=(writer.name, rank))
                proc.start()
                children.append(proc)
            writer.unlink_name(timeout_ms=30_000)
            for trace in traces:
                times = []
                for plan in trace.plans:
                    start = time.perf_counter_ns()
                    writer.send(pack_step_plan(plan))
                    # The ring cursor only proves receipt. Wait for every
                    # consumer to finish decoding and explicitly ack this tick.
                    for rank, proc in enumerate(children):
                        while writer.completion(rank) < plan.tick:
                            if proc.exitcode is not None or time.perf_counter_ns() - start > 10**10:
                                raise RuntimeError(f"rank {rank} failed to ack tick {plan.tick}")
                            time.sleep(0)
                    times.append(time.perf_counter_ns() - start)
                results.append(summarize(cfg, "transport", "Plan v1 + ShmBroadcast", trace, times))
            writer.send(b"")
            for proc in children:
                proc.join(timeout=10)
                if proc.exitcode != 0:
                    raise RuntimeError("transport reader failed to shut down")
        finally:
            writer.abort()
            for proc in children:
                if proc.is_alive():
                    proc.kill()
                proc.join(timeout=5)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="small CI trace and short warmup")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--world-size", type=int)
    parser.add_argument("--batch-sizes", type=int, nargs="+")
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--samples", type=int)
    args = parser.parse_args()
    defaults = Config(2, (1, 8), 3, 8) if args.quick else Config(4, (1, 8, 32, 128, 512), 5, 100)
    cfg = Config(
        defaults.world_size if args.world_size is None else args.world_size,
        tuple(args.batch_sizes or defaults.batch_sizes),
        defaults.warmup if args.warmup is None else args.warmup,
        defaults.samples if args.samples is None else args.samples,
    )
    if cfg.world_size < 1 or cfg.world_size & (cfg.world_size - 1):
        parser.error("world size must be a positive power of two")
    if min(*cfg.batch_sizes, cfg.samples, cfg.warmup) < 1:
        parser.error("batch sizes, samples and warmup must be positive")

    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    traces = [
        Trace(
            tuple(
                RequestSpec(i, (1, i % 127, 3), cfg.steps, home_rank=i % cfg.world_size)
                for i in range(size)
            )
        )
        for size in cfg.batch_sizes
    ]
    full = end_to_end(cfg, traces)
    rows = scheduling(cfg, traces) + transport(cfg, traces) + full
    if args.json:
        print(json.dumps({**asdict(cfg), "results": [asdict(row) for row in rows]}))
        return
    print(f"W={cfg.world_size}, warmup={cfg.warmup}, samples={cfg.samples}, latency in us")
    print(f"{'stage':<16} {'mode':<24} {'batch':>5} {'p50':>11} {'p95':>11} {'p99':>11}")
    for row in rows:
        print(
            f"{row.stage:<16} {row.mode:<24} {row.batch_size:5d} "
            f"{row.p50_us:11.2f} {row.p95_us:11.2f} {row.p99_us:11.2f}"
        )


if __name__ == "__main__":
    main()
