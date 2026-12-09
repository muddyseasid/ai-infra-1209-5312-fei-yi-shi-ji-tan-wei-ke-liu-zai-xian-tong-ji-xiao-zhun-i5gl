"""Memory-bounded benchmark for the 10k-record replay path.

The headline gate from the task: *the newly added peak memory of a 10k replay
must not exceed 64 MiB*.  We measure Python-level traced allocations with
``tracemalloc`` started immediately around the replay (so import/startup
allocations are excluded — this is the "newly added" peak), and additionally
report the process RSS high-water mark from ``resource`` for context.
"""

from __future__ import annotations

import resource
import tracemalloc
from pathlib import Path
from typing import Any, Callable

from .contracts import ReplayConfig
from .flow_data import generate_flow_dataset
from .service import FlowReplayService


def measure_traced_peak(fn: Callable[[], Any]) -> tuple[Any, int]:
    """Run ``fn`` with tracemalloc and return ``(result, peak_bytes)``."""
    tracemalloc.start(25)
    try:
        result = fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, int(peak)


def process_max_rss_mib() -> float:
    """Return the process resident-set high-water mark in MiB (Linux KiB)."""
    rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(float(rss_kib) / 1024.0, 3)


def run_replay_benchmark(
    workdir: str | Path,
    *,
    n_records: int = 10_000,
    seed: int = 20261209,
    chunk_size: int = 100,
    source_path: str | Path | None = None,
    memory_limit_mib: float = 64.0,
    policy_mode: str = "adaptive",
    checkpoint_every: int = 500,
    keep_dataset: bool = True,
) -> dict[str, Any]:
    """Generate (if needed) and replay the 10k fixture under memory tracing."""
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    if source_path is None:
        dataset = generate_flow_dataset(
            work / f"flow_records_{n_records}.jsonl",
            n_records=n_records,
            seed=seed,
            chunk_size=chunk_size,
        )
        source = dataset.jsonl_path
    else:
        source = Path(source_path)
        dataset = None

    config = ReplayConfig(
        run_id=f"BENCH-{n_records}",
        source_id="NIGHT-FAIR-FLOW",
        chunk_size=chunk_size,
        checkpoint_every_records=checkpoint_every,
        snapshot_every_records=1000,
        memory_limit_mib=memory_limit_mib,
        expected_records=n_records,
        policy_mode=policy_mode,
    )

    def _run() -> Any:
        svc = FlowReplayService(workdir=work / "bench_db", config=config)
        try:
            return svc.replay_file(source)
        finally:
            svc.close()

    report, peak_bytes = measure_traced_peak(_run)
    peak_mib = round(peak_bytes / (1024 * 1024), 4)
    memory_ok = peak_mib <= float(memory_limit_mib)
    payload = report.to_dict()
    payload.update(
        {
            "benchmark": True,
            "n_records": n_records,
            "seed": seed,
            "source_path": str(source),
            "tracemalloc_peak_mib": peak_mib,
            "peak_memory_mib": peak_mib,
            "tracemalloc_peak_bytes": peak_bytes,
            "memory_limit_mib": memory_limit_mib,
            "memory_ok": memory_ok,
            "process_max_rss_mib": process_max_rss_mib(),
            "throughput_records_per_s": round(
                n_records / max(report.elapsed_ms / 1000.0, 1e-9), 1
            ),
            "elapsed_ms": report.elapsed_ms,
        }
    )
    if not keep_dataset and dataset is not None:
        try:
            dataset.jsonl_path.unlink(missing_ok=True)
            dataset.schedule_path.unlink(missing_ok=True)
        except OSError:
            pass
    return payload
