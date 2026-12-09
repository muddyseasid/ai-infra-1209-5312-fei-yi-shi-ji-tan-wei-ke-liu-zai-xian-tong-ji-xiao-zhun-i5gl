"""Checkpoint-frequency tradeoff policy.

The operational tension from the night scenario:

* checkpointing too often serializes state and fsyncs WAL transactions on the
  live guide path, slowing the on-site tour;
* checkpointing too rarely means an interruption reprocesses a long tail of
  records (rework), delaying recovery.

The planner turns that tradeoff into an explicit, logged decision.  For every
candidate interval (aligned to chunk boundaries) it estimates

    overhead_ms(I) = expected_records / I * checkpoint_cost_ema_ms
    rework_ms(I)   = rework_weight * (I / 2) * process_ms_per_record_ema

where ``I/2`` is the expected un-checkpointed tail when a crash strikes at a
uniform position inside a checkpoint window.  It picks the interval minimizing
the sum, subject to hard bounds (``[min_interval, max_rework]`` and the chunk
alignment).  Every decision — candidates, scores, EMAs, and the rationale —
is returned as a :class:`PolicyDecision` and persisted to the market journal.

Wall-clock EMAs only tune *when* to checkpoint; they never touch replay
state, so crash/resume equivalence stays exact.
"""

from __future__ import annotations

from typing import Any

from .contracts import PolicyDecision, ReplayConfig


class CheckpointPlanner:
    """Stateful adaptive checkpoint interval planner."""

    def __init__(self, config: ReplayConfig) -> None:
        self.config = config
        self.mode = str(config.policy_mode or "adaptive").lower()
        self.interval = config.aligned_interval(config.checkpoint_every_records)
        self.checkpoint_cost_ema_ms: float | None = None
        self.process_ms_per_record_ema: float | None = None
        self._decisions = 0

    # ------------------------------------------------------------- telemetry
    def observe_checkpoint_cost(self, cost_ms: float) -> None:
        value = max(0.0, float(cost_ms))
        if self.checkpoint_cost_ema_ms is None:
            self.checkpoint_cost_ema_ms = value
        else:
            self.checkpoint_cost_ema_ms = 0.7 * self.checkpoint_cost_ema_ms + 0.3 * value

    def observe_processing(self, elapsed_ms: float, records: int) -> None:
        if records <= 0:
            return
        per_record = max(0.0, float(elapsed_ms)) / int(records)
        if self.process_ms_per_record_ema is None:
            self.process_ms_per_record_ema = per_record
        else:
            self.process_ms_per_record_ema = 0.7 * self.process_ms_per_record_ema + 0.3 * per_record

    # -------------------------------------------------------------- planning
    def candidates(self) -> list[int]:
        """Chunk-aligned candidate intervals within the hard rework budget."""
        cfg = self.config
        step = max(1, int(cfg.chunk_size))
        lower = cfg.aligned_interval(cfg.min_interval_records)
        upper = cfg.aligned_interval(min(cfg.max_interval_records, cfg.max_rework_records))
        if upper < lower:
            upper = lower
        raw = {lower, self.interval, cfg.aligned_interval(cfg.checkpoint_every_records), upper}
        # Dense-ish grid around powers of two plus the bounds.
        value = lower
        while value <= upper:
            raw.add(value)
            value += step * max(1, value // (step * 4) or 1)
        intervals = sorted(i for i in raw if lower <= i <= upper and i % step == 0)
        return intervals or [lower]

    def decide(self, seq: int, *, expected_records: int | None = None) -> PolicyDecision:
        """Evaluate the tradeoff grid and return the next interval decision."""
        cfg = self.config
        total = int(expected_records or cfg.expected_records or seq or 1)
        ckpt_cost = self.checkpoint_cost_ema_ms
        if ckpt_cost is None:
            ckpt_cost = float(cfg.checkpoint_cost_fallback_ms)
        proc_per_record = self.process_ms_per_record_ema
        if proc_per_record is None:
            # Conservative first-window estimate: JSONL fold is sub-millisecond
            # per record; use 0.05 ms/record until measured.
            proc_per_record = 0.05

        used_interval = self.interval
        if self.mode == "fixed":
            chosen = cfg.aligned_interval(cfg.checkpoint_every_records)
            candidate_scores = self._score_candidates(
                [chosen], total, ckpt_cost, proc_per_record
            )
            rationale = (
                f"FIXED interval={chosen} records (chunk-aligned); policy configured "
                "for deterministic fault drills; tradeoff estimates retained for audit."
            )
        else:
            intervals = self.candidates()
            scored = self._score_candidates(intervals, total, ckpt_cost, proc_per_record)
            best = min(scored, key=lambda c: (round(c["total_ms"], 9), -int(c["interval_records"])))
            chosen = int(best["interval_records"])
            candidate_scores = tuple(scored)  # type: ignore[assignment]
            overhead = float(best["checkpoint_overhead_ms"])
            rework = float(best["rework_cost_ms"])
            rationale = (
                f"ADAPTIVE chose interval={chosen} records: estimated checkpoint "
                f"overhead {overhead:.2f}ms over ~{total} records vs expected rework "
                f"cost {rework:.2f}ms (~{chosen // 2} records average tail, hard cap "
                f"{cfg.max_rework_records}); min total estimated latency wins; ties favor "
                "fewer checkpoints to protect live guide throughput."
            )
            self.interval = chosen

        decision = PolicyDecision(
            seq=int(seq),
            mode=self.mode,
            interval_records=chosen,
            used_interval_records=used_interval,
            checkpoint_cost_ema_ms=ckpt_cost,
            process_ms_per_record_ema=proc_per_record,
            candidate_scores=tuple(candidate_scores),
            estimated_checkpoint_overhead_ms=float(
                min(
                    (c["checkpoint_overhead_ms"] for c in candidate_scores
                     if c["interval_records"] == chosen),
                    default=(total / chosen) * ckpt_cost,
                )
            ),
            estimated_rework_cost_ms=float(
                min(
                    (c["rework_cost_ms"] for c in candidate_scores
                     if c["interval_records"] == chosen),
                    default=cfg.rework_weight * (chosen / 2) * proc_per_record,
                )
            ),
            estimated_rework_records=int(chosen),
            rationale=rationale,
        )
        self._decisions += 1
        return decision

    def _score_candidates(
        self,
        intervals: list[int],
        total: int,
        ckpt_cost_ms: float,
        proc_ms_per_record: float,
    ) -> list[dict[str, Any]]:
        cfg = self.config
        scored: list[dict[str, Any]] = []
        for interval in intervals:
            checkpoints = max(1, math_ceil(total / interval))
            overhead = checkpoints * ckpt_cost_ms
            avg_rework_records = interval / 2.0
            rework_cost = cfg.rework_weight * avg_rework_records * proc_ms_per_record
            scored.append(
                {
                    "interval_records": int(interval),
                    "checkpoint_count": checkpoints,
                    "checkpoint_overhead_ms": round(overhead, 4),
                    "avg_rework_records": round(avg_rework_records, 1),
                    "rework_cost_ms": round(rework_cost, 4),
                    "total_ms": round(overhead + rework_cost, 4),
                }
            )
        return scored


def math_ceil(value: float) -> int:
    """Small ceil wrapper avoiding a math import cycle at module top."""
    import math

    return math.ceil(value)
