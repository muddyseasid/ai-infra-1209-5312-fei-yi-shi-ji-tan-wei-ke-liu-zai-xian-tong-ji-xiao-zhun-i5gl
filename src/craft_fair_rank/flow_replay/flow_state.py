"""Deterministic streaming fold state for crowd-flow replay.

The state is the *only* thing a checkpoint needs: every accumulator that
affects countdowns, calibration, booth lifecycle, or guide ordering lives here
as JSON-serializable primitives.  Replaying the same record prefix in the same
order reproduces the state bit-for-bit (floats round-trip through canonical
JSON via Python's shortest repr).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from ..closing_window_boost.urgency_curve import sigmoid_urgency
from ..visit_score_calib.logit_calibrator import softmax_shifted
from .contracts import (
    BOOTH_CLOSED,
    BOOTH_OPEN,
    BOOTH_WITHDRAWN,
    EVENT_REOPEN,
    EVENT_WITHDRAW,
    REASON_BOOTH_CLOSED,
    REASON_BOOTH_WITHDRAWN,
    REASON_OK,
    CalibrationScore,
    CountdownEntry,
    FlowRecord,
    ReplayConfig,
    canonical_json_digest,
    format_event_ts,
)

URGENCY_MIDPOINT_MIN = 45.0
URGENCY_STEEPNESS = 0.10
GUIDE_URGENCY_WEIGHT = 0.60
GUIDE_POPULARITY_WEIGHT = 0.40


# Type alias for checkpoint bin arrays.
SequenceLike = list[float] | tuple[float, ...]


@dataclass
class CalibrationBin:
    """Fixed-width ECE bin sufficient statistics (order-independent sums)."""

    count: int = 0
    sum_conf: float = 0.0
    sum_acc: float = 0.0

    def to_list(self) -> list[float]:
        return [self.count, self.sum_conf, self.sum_acc]

    @classmethod
    def from_list(cls, value: SequenceLike) -> "CalibrationBin":
        return cls(count=int(value[0]), sum_conf=float(value[1]), sum_acc=float(value[2]))


@dataclass
class ReplayState:
    """Mutable fold state; serializable to a checkpoint JSON document."""

    run_id: str
    source_id: str
    fair_close_ts: float
    temperature: float
    ece_bins: int = 10
    processed_seq: int = 0
    record_count: int = 0
    checkpoint_seq: int = 0
    checkpoint_no: int = 0
    last_record_id: str = ""
    last_chunk_key: str = ""
    watermark_ts: float = 0.0
    total_flow: int = 0
    calib_samples: int = 0
    calib_true_prob_sum: float = 0.0
    calib_bins: list[CalibrationBin] = field(default_factory=list)
    booth_status: dict[str, str] = field(default_factory=dict)
    booth_withdraw_seq: dict[str, int] = field(default_factory=dict)
    booth_reopen_seq: dict[str, int] = field(default_factory=dict)
    booth_flow: dict[str, int] = field(default_factory=dict)
    booth_scans: dict[str, int] = field(default_factory=dict)
    booth_last_ts: dict[str, float] = field(default_factory=dict)
    withdrawal_count: int = 0
    snapshot_version: int = 0
    last_snapshot_seq: int = 0

    def __post_init__(self) -> None:
        if not self.calib_bins:
            self.calib_bins = [CalibrationBin() for _ in range(max(1, int(self.ece_bins)))]

    # ------------------------------------------------------------------ fold
    def apply(self, record: FlowRecord, booth_closing_ts: dict[str, float]) -> list[str]:
        """Fold one record; return lifecycle markers raised by this record."""
        markers: list[str] = []
        bid = record.booth_id or "UNKNOWN"

        # Ordering / watermark: seq is the arrival order; event ts drives clocks.
        if record.seq > self.processed_seq:
            self.processed_seq = record.seq
        self.record_count += 1
        self.last_record_id = record.record_id
        if record.chunk_id:
            self.last_chunk_key = record.chunk_id
        if record.ts > self.watermark_ts:
            self.watermark_ts = record.ts

        # Ensure the booth exists in the lifecycle registry (schedule sidecar
        # booths are pre-seeded by the service; unknown booths still tracked).
        self.booth_status.setdefault(bid, BOOTH_OPEN)
        self.booth_flow.setdefault(bid, 0)
        self.booth_scans.setdefault(bid, 0)
        self.booth_last_ts.setdefault(bid, 0.0)

        etype = record.event_type
        if etype == EVENT_WITHDRAW:
            self.booth_status[bid] = BOOTH_WITHDRAWN
            self.booth_withdraw_seq[bid] = record.seq
            self.withdrawal_count += 1
            markers.append(EVENT_WITHDRAW)
        elif etype == EVENT_REOPEN:
            self.booth_status[bid] = BOOTH_OPEN
            self.booth_reopen_seq[bid] = record.seq
            markers.append(EVENT_REOPEN)
        else:
            # Ordinary flow observation.
            self.total_flow += max(0, record.flow_delta)
            self.booth_flow[bid] += max(0, record.flow_delta)
            self.booth_scans[bid] += 1
            if record.ts >= self.booth_last_ts[bid]:
                self.booth_last_ts[bid] = record.ts
            self._accumulate_calibration(record)

        # A withdrawn booth stays withdrawn until an explicit REOPEN even if
        # later FLOW records arrive (late flow must not resurrect a撤展 booth).
        return markers

    def seed_booths(self, booth_closing_ts: dict[str, float]) -> None:
        for bid in booth_closing_ts:
            self.booth_status.setdefault(bid, BOOTH_OPEN)
            self.booth_flow.setdefault(bid, 0)
            self.booth_scans.setdefault(bid, 0)
            self.booth_last_ts.setdefault(bid, 0.0)

    def _accumulate_calibration(self, record: FlowRecord) -> None:
        if not record.logits or record.label < 0:
            return
        probs = softmax_shifted(record.logits, temperature=self.temperature)
        if not probs:
            return
        confidence = max(probs)
        pred = max(range(len(probs)), key=lambda i: probs[i])
        correct = 1.0 if pred == int(record.label) else 0.0
        label = int(record.label)
        true_p = probs[label] if 0 <= label < len(probs) else 0.0
        self.calib_true_prob_sum += true_p
        self.calib_samples += 1
        bins_n = len(self.calib_bins)
        idx = min(bins_n - 1, max(0, int(math.floor(confidence * bins_n))))
        bin_obj = self.calib_bins[idx]
        bin_obj.count += 1
        bin_obj.sum_conf += confidence
        bin_obj.sum_acc += correct

    # ------------------------------------------------------------- views
    def calibration_score(self) -> CalibrationScore:
        n = self.calib_samples
        ece = 0.0
        bin_dicts: list[dict[str, float | int]] = []
        for i, bin_obj in enumerate(self.calib_bins):
            lo = i / len(self.calib_bins)
            hi = (i + 1) / len(self.calib_bins)
            if bin_obj.count:
                avg_conf = bin_obj.sum_conf / bin_obj.count
                avg_acc = bin_obj.sum_acc / bin_obj.count
                ece += (bin_obj.count / n) * abs(avg_conf - avg_acc) if n else 0.0
                bin_dicts.append(
                    {
                        "bin": i,
                        "lo": round(lo, 4),
                        "hi": round(hi, 4),
                        "count": bin_obj.count,
                        "avg_confidence": round(avg_conf, 8),
                        "avg_accuracy": round(avg_acc, 8),
                    }
                )
            else:
                bin_dicts.append(
                    {
                        "bin": i,
                        "lo": round(lo, 4),
                        "hi": round(hi, 4),
                        "count": 0,
                        "avg_confidence": 0.0,
                        "avg_accuracy": 0.0,
                    }
                )
        ece = round(ece, 8)
        score = round(max(0.0, min(1.0, 1.0 - ece)), 6)
        return CalibrationScore(
            score=score,
            score_100=round(score * 100.0, 4),
            ece=ece,
            samples=n,
            temperature=self.temperature,
            n_bins=len(self.calib_bins),
            bins=tuple(bin_dicts),
        )

    def countdowns(self, booth_closing_ts: dict[str, float]) -> dict[str, CountdownEntry]:
        """Compute the deterministic countdown vector at the current watermark."""
        entries: dict[str, CountdownEntry] = {}
        all_booths = sorted(set(self.booth_status) | set(booth_closing_ts))
        for bid in all_booths:
            status = self.booth_status.get(bid, BOOTH_OPEN)
            closing_ts = booth_closing_ts.get(bid, self.fair_close_ts)
            if status == BOOTH_WITHDRAWN:
                entries[bid] = CountdownEntry(
                    booth_id=bid,
                    status=BOOTH_WITHDRAWN,
                    closing_in_min=None,
                    urgency=0.0,
                    reason_code=REASON_BOOTH_WITHDRAWN,
                    closing_ts=round(closing_ts, 3) if closing_ts else None,
                )
                continue
            remaining_min = (closing_ts - self.watermark_ts) / 60.0 if closing_ts else 0.0
            urgency = sigmoid_urgency(
                remaining_min, midpoint_min=URGENCY_MIDPOINT_MIN, steepness=URGENCY_STEEPNESS
            )
            if remaining_min <= 0.0:
                entries[bid] = CountdownEntry(
                    booth_id=bid,
                    status=BOOTH_CLOSED,
                    closing_in_min=round(remaining_min, 6),
                    urgency=0.0,
                    reason_code=REASON_BOOTH_CLOSED,
                    closing_ts=round(closing_ts, 3) if closing_ts else None,
                )
            else:
                entries[bid] = CountdownEntry(
                    booth_id=bid,
                    status=BOOTH_OPEN,
                    closing_in_min=round(remaining_min, 6),
                    urgency=round(urgency, 6),
                    reason_code=REASON_OK,
                    closing_ts=round(closing_ts, 3) if closing_ts else None,
                )
        return entries

    def guide_order(
        self,
        countdowns: dict[str, CountdownEntry],
        top_k: int,
    ) -> tuple[tuple[str, ...], dict[str, float]]:
        """Deterministic guide ordering: urgency + accumulated popularity."""
        max_flow = max((v for v in self.booth_flow.values()), default=0)
        scores: dict[str, float] = {}
        for bid, entry in countdowns.items():
            if entry.status != BOOTH_OPEN or entry.closing_in_min is None or entry.closing_in_min <= 0:
                scores[bid] = 0.0
                continue
            pop_norm = (self.booth_flow.get(bid, 0) / max_flow) if max_flow > 0 else 0.0
            score = GUIDE_URGENCY_WEIGHT * float(entry.urgency) + GUIDE_POPULARITY_WEIGHT * pop_norm
            scores[bid] = round(score, 8)
        eligible = [bid for bid, sc in scores.items() if sc > 0.0]
        eligible.sort(key=lambda bid: (-scores[bid], bid))
        return tuple(eligible[: max(1, int(top_k))]), scores

    def withdrawn_ids(self) -> tuple[str, ...]:
        return tuple(sorted(bid for bid, st in self.booth_status.items() if st == BOOTH_WITHDRAWN))

    # ------------------------------------------------------- serialization
    def to_json(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "source_id": self.source_id,
            "fair_close_ts": self.fair_close_ts,
            "temperature": self.temperature,
            "ece_bins": self.ece_bins,
            "processed_seq": self.processed_seq,
            "record_count": self.record_count,
            "checkpoint_seq": self.checkpoint_seq,
            "checkpoint_no": self.checkpoint_no,
            "last_record_id": self.last_record_id,
            "last_chunk_key": self.last_chunk_key,
            "watermark_ts": self.watermark_ts,
            "total_flow": self.total_flow,
            "calib_samples": self.calib_samples,
            "calib_true_prob_sum": self.calib_true_prob_sum,
            "calib_bins": [b.to_list() for b in self.calib_bins],
            "booth_status": dict(sorted(self.booth_status.items())),
            "booth_withdraw_seq": dict(sorted(self.booth_withdraw_seq.items())),
            "booth_reopen_seq": dict(sorted(self.booth_reopen_seq.items())),
            "booth_flow": dict(sorted(self.booth_flow.items())),
            "booth_scans": dict(sorted(self.booth_scans.items())),
            "booth_last_ts": {k: round(v, 6) for k, v in sorted(self.booth_last_ts.items())},
            "withdrawal_count": self.withdrawal_count,
            "snapshot_version": self.snapshot_version,
            "last_snapshot_seq": self.last_snapshot_seq,
        }

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "ReplayState":
        state = cls(
            run_id=str(payload.get("run_id", "")),
            source_id=str(payload.get("source_id", "")),
            fair_close_ts=float(payload.get("fair_close_ts", 0.0) or 0.0),
            temperature=float(payload.get("temperature", 1.25)),
            ece_bins=int(payload.get("ece_bins", 10)),
        )
        state.processed_seq = int(payload.get("processed_seq", 0))
        state.record_count = int(payload.get("record_count", 0))
        state.checkpoint_seq = int(payload.get("checkpoint_seq", 0))
        state.checkpoint_no = int(payload.get("checkpoint_no", 0))
        state.last_record_id = str(payload.get("last_record_id", ""))
        state.last_chunk_key = str(payload.get("last_chunk_key", ""))
        state.watermark_ts = float(payload.get("watermark_ts", 0.0) or 0.0)
        state.total_flow = int(payload.get("total_flow", 0))
        state.calib_samples = int(payload.get("calib_samples", 0))
        state.calib_true_prob_sum = float(payload.get("calib_true_prob_sum", 0.0))
        bins = payload.get("calib_bins")
        if isinstance(bins, list) and bins:
            state.calib_bins = [CalibrationBin.from_list(b) for b in bins]
        state.booth_status = dict(payload.get("booth_status", {}))
        state.booth_withdraw_seq = dict(payload.get("booth_withdraw_seq", {}))
        state.booth_reopen_seq = dict(payload.get("booth_reopen_seq", {}))
        state.booth_flow = dict(payload.get("booth_flow", {}))
        state.booth_scans = dict(payload.get("booth_scans", {}))
        state.booth_last_ts = dict(payload.get("booth_last_ts", {}))
        state.withdrawal_count = int(payload.get("withdrawal_count", 0))
        state.snapshot_version = int(payload.get("snapshot_version", 0))
        state.last_snapshot_seq = int(payload.get("last_snapshot_seq", 0))
        return state

    def digest(self) -> str:
        """Canonical digest of every checkpointed field (incl. ops counters)."""
        return canonical_json_digest(self.to_json())

    def business_payload(self) -> dict[str, Any]:
        """Only the fold outputs that define countdowns / calibration / guide.

        Operational counters (``checkpoint_no``, snapshot version bookkeeping)
        and the service ``run_id`` depend on scheduling/deployment identity and
        must not participate in the resume-equivalence contract: a crash-resume
        may take a different number of policy windows (or a different run name
        in a reference harness) while producing identical business results.
        """
        return {
            "processed_seq": self.processed_seq,
            "record_count": self.record_count,
            "last_record_id": self.last_record_id,
            "watermark_ts": self.watermark_ts,
            "total_flow": self.total_flow,
            "calib_samples": self.calib_samples,
            "calib_true_prob_sum": self.calib_true_prob_sum,
            "calib_bins": [b.to_list() for b in self.calib_bins],
            "booth_status": dict(sorted(self.booth_status.items())),
            "booth_withdraw_seq": dict(sorted(self.booth_withdraw_seq.items())),
            "booth_reopen_seq": dict(sorted(self.booth_reopen_seq.items())),
            "booth_flow": dict(sorted(self.booth_flow.items())),
            "booth_scans": dict(sorted(self.booth_scans.items())),
            "booth_last_ts": {k: round(v, 6) for k, v in sorted(self.booth_last_ts.items())},
            "withdrawal_count": self.withdrawal_count,
        }

    def business_digest(self) -> str:
        """Digest of the business fold state that must match across resume."""
        return canonical_json_digest(self.business_payload())

    def clock_label(self) -> str:
        return format_event_ts(self.watermark_ts) if self.watermark_ts else ""


def build_config_state(config: ReplayConfig) -> ReplayState:
    """Create a fresh state seeded with the configured booth schedule."""
    state = ReplayState(
        run_id=config.run_id,
        source_id=config.source_id,
        fair_close_ts=config.fair_close_ts,
        temperature=config.temperature,
        ece_bins=config.ece_bins,
    )
    state.seed_booths(config.booth_closing_ts)
    return state
