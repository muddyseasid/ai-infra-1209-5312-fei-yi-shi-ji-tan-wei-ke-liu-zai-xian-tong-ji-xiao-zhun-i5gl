"""Contracts for the night-market crowd-flow replay subsystem.

The replay pipeline turns handheld-collected flow records into deterministic
near-closing countdowns and a streaming crowd calibration score.  It is built
around five reliability guarantees from the night-tour scenario:

1. Streaming replay of ~10k records with durable checkpoints so an
   interruption only reworks the un-checkpointed tail.
2. Bounded newly-allocated peak memory (<= 64 MiB for a 10k replay) thanks to
   line-at-a-time JSONL parsing and fixed-size accumulator state.
3. Resume equivalence: the countdown vector and calibration score after a
   crash+resume are byte-for-byte equal to one uninterrupted full run.
4. Chunk idempotency: a handheld resend of the same chunk is deduplicated by
   ``(source_id, chunk_id, digest)`` and the market journal records the chunk
   exactly once.
5. Late withdrawal (撤展) events mutate subsequent closing judgments and
   guide snapshots, while already-published snapshots are immutable artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Reason / event codes (kept aligned with the repo-wide Chinese reason code
# convention in docs/SPEC.md).
# ---------------------------------------------------------------------------

EVENT_FLOW = "FLOW"
EVENT_WITHDRAW = "WITHDRAW"
EVENT_REOPEN = "REOPEN"

BOOTH_OPEN = "OPEN"
BOOTH_WITHDRAWN = "WITHDRAWN"
BOOTH_CLOSED = "CLOSED"

REASON_OK = "OK"
REASON_BOOTH_WITHDRAWN = "BOOTH_WITHDRAWN_EARLY"
REASON_BOOTH_CLOSED = "BOOTH_CLOSED_OR_SOLDOUT"

JOURNAL_CHUNK_RECORDED = "CHUNK_RECORDED"
JOURNAL_CHECKPOINT_COMMITTED = "CHECKPOINT_COMMITTED"
JOURNAL_CHECKPOINT_POLICY = "CHECKPOINT_POLICY"
JOURNAL_SNAPSHOT_PUBLISHED = "SNAPSHOT_PUBLISHED"
JOURNAL_WITHDRAW_APPLIED = "WITHDRAW_APPLIED"
JOURNAL_REPLAY_COMPLETED = "REPLAY_COMPLETED"

CHUNK_DUPLICATE = "CHUNK_DUPLICATE_RESEND"
CHUNK_CONTENT_MISMATCH = "CHUNK_CONTENT_MISMATCH"
REPLAY_INTERRUPTED = "REPLAY_INTERRUPTED"
MEMORY_LIMIT_EXCEEDED = "FLOW_REPLAY_MEMORY_LIMIT_EXCEEDED"

DEFAULT_SOURCE_ID = "NIGHT-FAIR-FLOW"
DEFAULT_RUN_ID = "flow-replay"
MARKET_TZ_OFFSET_HOURS = 8  # 夜场数据一律按东八区解释 naive 时间戳，保证跨机器确定性


@dataclass(frozen=True)
class FlowRecord:
    """One crowd-flow observation / booth lifecycle event from a handheld."""

    record_id: str
    seq: int
    chunk_id: str
    ts: float
    booth_id: str
    event_type: str = EVENT_FLOW
    flow_delta: int = 1
    logits: tuple[float, ...] = ()
    label: int = -1
    visitor_id: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, fallback_chunk: str = "") -> "FlowRecord":
        """Parse a raw JSON record.

        ``seq`` is the global processing order (arrival sequence); ``ts`` is
        event time in epoch seconds.  Missing ``seq`` is filled by the caller
        when an ingest assigns ordering.
        """
        logits_raw = raw.get("logits") or ()
        return cls(
            record_id=str(raw.get("record_id", "")),
            seq=int(raw.get("seq", 0) or 0),
            chunk_id=str(raw.get("chunk_id", fallback_chunk) or fallback_chunk),
            ts=parse_event_ts(raw.get("ts", raw.get("event_ts", 0.0))),
            booth_id=str(raw.get("booth_id", "")),
            event_type=str(raw.get("event_type", EVENT_FLOW)).upper(),
            flow_delta=int(raw.get("flow_delta", raw.get("count", 1)) or 0),
            logits=tuple(float(x) for x in logits_raw),
            label=int(raw.get("label", -1) if raw.get("label", -1) is not None else -1),
            visitor_id=str(raw.get("visitor_id", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "seq": self.seq,
            "chunk_id": self.chunk_id,
            "ts": self.ts,
            "booth_id": self.booth_id,
            "event_type": self.event_type,
            "flow_delta": self.flow_delta,
            "logits": list(self.logits),
            "label": self.label,
            "visitor_id": self.visitor_id,
        }


def parse_event_ts(value: Any) -> float:
    """Parse epoch seconds / milliseconds or ISO-8601 text to epoch seconds.

    Naive ISO timestamps are interpreted as UTC+8 (the night market local
    timezone) so replay results never depend on the host timezone.
    """
    from datetime import datetime, timedelta, timezone

    if isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        number = float(value)
        if number > 1e12:  # milliseconds since epoch
            number /= 1000.0
        return number
    text = str(value).strip()
    if not text:
        return 0.0
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone(timedelta(hours=MARKET_TZ_OFFSET_HOURS)))
    return dt.timestamp()


def format_event_ts(epoch_seconds: float) -> str:
    """Format an epoch timestamp as deterministic UTC+8 ISO-8601 text."""
    from datetime import datetime, timedelta, timezone

    tz = timezone(timedelta(hours=MARKET_TZ_OFFSET_HOURS))
    return datetime.fromtimestamp(float(epoch_seconds), tz=tz).isoformat(timespec="seconds")


@dataclass
class ReplayConfig:
    """Tunable replay, checkpoint-policy, and memory-budget configuration."""

    run_id: str = DEFAULT_RUN_ID
    source_id: str = DEFAULT_SOURCE_ID
    fair_close_ts: float = 0.0
    temperature: float = 1.25
    ece_bins: int = 10
    chunk_size: int = 100
    checkpoint_every_records: int = 500
    snapshot_every_records: int = 1000
    top_k: int = 8
    memory_limit_mib: float = 64.0
    expected_records: int = 10_000
    policy_mode: str = "adaptive"  # "adaptive" | "fixed"
    min_interval_records: int = 100
    max_interval_records: int = 2000
    max_rework_records: int = 1000
    rework_weight: float = 1.0
    checkpoint_cost_fallback_ms: float = 1.0
    booth_closing_ts: dict[str, float] = field(default_factory=dict)
    booth_meta: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_schedule(
        cls,
        schedule: dict[str, Any] | None,
        **overrides: Any,
    ) -> "ReplayConfig":
        """Build config from a generated ``flow_schedule`` sidecar payload."""
        schedule = schedule or {}
        booth_closing: dict[str, float] = {}
        booth_meta: dict[str, dict[str, Any]] = {}
        fair_close = float(schedule.get("fair_close_ts", 0.0) or 0.0)
        for booth in schedule.get("booths", ()):  # type: ignore[union-attr]
            bid = str(booth["booth_id"])
            closing_ts = float(booth.get("closing_ts", fair_close) or fair_close)
            booth_closing[bid] = closing_ts
            booth_meta[bid] = {
                "booth_name": booth.get("booth_name", ""),
                "craft_category": booth.get("craft_category", "unknown"),
                "zone_code": booth.get("zone_code", ""),
                "walk_minutes": float(booth.get("walk_minutes", 5.0)),
                "heritage_tier": booth.get("heritage_tier", "municipal"),
                "indoor_shelter": bool(booth.get("indoor_shelter", False)),
            }
        merged: dict[str, Any] = {
            "fair_close_ts": fair_close,
            "booth_closing_ts": booth_closing,
            "booth_meta": booth_meta,
            "expected_records": int(schedule.get("n_records", 10_000) or 10_000),
            "chunk_size": int(schedule.get("chunk_size", 100) or 100),
        }
        merged.update(overrides)
        return cls(**merged)

    def aligned_interval(self, interval: int) -> int:
        """Round an interval up to a chunk boundary so checkpoints are atomic."""
        size = max(1, int(self.chunk_size))
        value = max(size, int(interval))
        return ((value + size - 1) // size) * size


@dataclass(frozen=True)
class CountdownEntry:
    """Per-booth near-closing countdown at a replay position."""

    booth_id: str
    status: str
    closing_in_min: float | None
    urgency: float
    reason_code: str
    closing_ts: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "booth_id": self.booth_id,
            "status": self.status,
            "closing_in_min": self.closing_in_min,
            "urgency": self.urgency,
            "reason_code": self.reason_code,
            "closing_ts": self.closing_ts,
        }


@dataclass(frozen=True)
class CalibrationScore:
    """Streaming multiclass ECE calibration score for crowd-flow records."""

    score: float
    score_100: float
    ece: float
    samples: int
    temperature: float
    n_bins: int
    bins: tuple[dict[str, float | int], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibration_score": self.score,
            "calibration_score_100": self.score_100,
            "ece": self.ece,
            "samples": self.samples,
            "temperature": self.temperature,
            "n_bins": self.n_bins,
            "bins": [dict(b) for b in self.bins],
        }


@dataclass(frozen=True)
class GuideSnapshot:
    """Immutable published guide snapshot (one version of the tour guide)."""

    snapshot_id: str
    run_id: str
    version: int
    published_seq: int
    reason: str
    as_of_ts: float
    state_digest: str
    countdowns: dict[str, dict[str, Any]]
    calibration: dict[str, Any]
    guide_order: tuple[str, ...]
    guide_scores: dict[str, float]
    withdrawn_ids: tuple[str, ...]
    snapshot_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "run_id": self.run_id,
            "version": self.version,
            "published_seq": self.published_seq,
            "reason": self.reason,
            "as_of_ts": self.as_of_ts,
            "as_of_iso": format_event_ts(self.as_of_ts) if self.as_of_ts else None,
            "state_digest": self.state_digest,
            "countdowns": dict(self.countdowns),
            "calibration": dict(self.calibration),
            "guide_order": list(self.guide_order),
            "guide_scores": dict(self.guide_scores),
            "withdrawn_ids": list(self.withdrawn_ids),
            "snapshot_digest": self.snapshot_digest,
        }


@dataclass(frozen=True)
class ChunkReceipt:
    """Result of a handheld chunk ingestion (idempotent on resend)."""

    chunk_key: str
    source_id: str
    chunk_id: str
    chunk_digest: str
    record_count: int
    first_seq: int
    last_seq: int
    duplicate: bool
    resend_count: int
    state_digest: str
    journal_event_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_key": self.chunk_key,
            "source_id": self.source_id,
            "chunk_id": self.chunk_id,
            "chunk_digest": self.chunk_digest,
            "record_count": self.record_count,
            "first_seq": self.first_seq,
            "last_seq": self.last_seq,
            "duplicate": self.duplicate,
            "resend_count": self.resend_count,
            "state_digest": self.state_digest,
            "journal_event_id": self.journal_event_id,
        }


@dataclass(frozen=True)
class PolicyDecision:
    """One checkpoint-frequency tradeoff decision and its logged rationale."""

    seq: int
    mode: str
    interval_records: int
    used_interval_records: int
    checkpoint_cost_ema_ms: float
    process_ms_per_record_ema: float
    candidate_scores: tuple[dict[str, Any], ...]
    estimated_checkpoint_overhead_ms: float
    estimated_rework_cost_ms: float
    estimated_rework_records: int
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "mode": self.mode,
            "interval_records": self.interval_records,
            "used_interval_records": self.used_interval_records,
            "checkpoint_cost_ema_ms": round(self.checkpoint_cost_ema_ms, 4),
            "process_ms_per_record_ema": round(self.process_ms_per_record_ema, 6),
            "candidate_scores": [dict(c) for c in self.candidate_scores],
            "estimated_checkpoint_overhead_ms": round(self.estimated_checkpoint_overhead_ms, 3),
            "estimated_rework_cost_ms": round(self.estimated_rework_cost_ms, 3),
            "estimated_rework_records": self.estimated_rework_records,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class ReplayReport:
    """Final outcome of a (possibly resumed) replay run."""

    run_id: str
    source_id: str
    source_path: str | None
    completed: bool
    interrupted: bool
    total_records: int
    processed_seq: int
    record_count: int
    chunks_seen: int
    chunks_committed: int
    duplicate_chunks_ignored: int
    checkpoints: int
    snapshots_published: int
    withdrawals_applied: int
    watermark_ts: float
    final_state_digest: str
    countdowns: dict[str, dict[str, Any]]
    calibration: dict[str, Any]
    snapshots: tuple[dict[str, Any], ...]
    policy_decisions: tuple[dict[str, Any], ...]
    elapsed_ms: float
    peak_tracemalloc_mib: float | None = None
    memory_limit_mib: float | None = None
    memory_ok: bool | None = None
    fault_seq: int | None = None
    checkpoint_seq_at_interrupt: int | None = None
    rework_records: int | None = None
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.completed and not self.errors,
            "run_id": self.run_id,
            "source_id": self.source_id,
            "source_path": self.source_path,
            "completed": self.completed,
            "interrupted": self.interrupted,
            "total_records": self.total_records,
            "processed_seq": self.processed_seq,
            "record_count": self.record_count,
            "chunks_seen": self.chunks_seen,
            "chunks_committed": self.chunks_committed,
            "duplicate_chunks_ignored": self.duplicate_chunks_ignored,
            "checkpoints": self.checkpoints,
            "snapshots_published": self.snapshots_published,
            "withdrawals_applied": self.withdrawals_applied,
            "watermark_ts": self.watermark_ts,
            "watermark_iso": format_event_ts(self.watermark_ts) if self.watermark_ts else None,
            "final_state_digest": self.final_state_digest,
            "countdowns": dict(self.countdowns),
            "calibration": dict(self.calibration),
            "snapshots": [dict(s) for s in self.snapshots],
            "policy_decisions": [dict(d) for d in self.policy_decisions],
            "elapsed_ms": round(self.elapsed_ms, 3),
            "peak_tracemalloc_mib": self.peak_tracemalloc_mib,
            "memory_limit_mib": self.memory_limit_mib,
            "memory_ok": self.memory_ok,
            "fault_seq": self.fault_seq,
            "checkpoint_seq_at_interrupt": self.checkpoint_seq_at_interrupt,
            "rework_records": self.rework_records,
            "errors": list(self.errors),
        }


class ReplayInterrupted(RuntimeError):
    """Raised by fault injection to simulate a crash mid-window."""

    def __init__(self, fault_seq: int, checkpoint_seq: int) -> None:
        self.fault_seq = int(fault_seq)
        self.checkpoint_seq = int(checkpoint_seq)
        super().__init__(
            f"{REPLAY_INTERRUPTED}: fault_at_seq={self.fault_seq} "
            f"last_checkpoint_seq={self.checkpoint_seq}"
        )


class ChunkConflictError(RuntimeError):
    """Raised when the same chunk_id is resent with different content."""

    def __init__(self, chunk_key: str, expected_digest: str, actual_digest: str) -> None:
        self.chunk_key = chunk_key
        self.expected_digest = expected_digest
        self.actual_digest = actual_digest
        super().__init__(
            f"{CHUNK_CONTENT_MISMATCH}: chunk_key={chunk_key} "
            f"expected={expected_digest[:16]} actual={actual_digest[:16]}"
        )


def chunk_key(source_id: str, chunk_id: str) -> str:
    """Stable global idempotency key for a handheld chunk."""
    return f"{source_id}::{chunk_id}"


def canonical_json_digest(obj: Any) -> str:
    """Canonical SHA-256 digest reused from the core store conventions."""
    from ..core.fair_state_store import json_sha256

    return json_sha256(obj)
