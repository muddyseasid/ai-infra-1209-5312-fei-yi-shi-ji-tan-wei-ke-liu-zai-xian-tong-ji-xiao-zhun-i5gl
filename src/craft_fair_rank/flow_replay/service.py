"""FlowReplayService — streaming replay, idempotent chunk ingest, resume.

The service owns one :class:`FlowReplayStore` (SQLite WAL) and one deterministic
:class:`ReplayState`.  Bulk file replay folds JSONL records through chunk
windows and commits each checkpoint window atomically; handheld chunk ingestion
commits one chunk immediately (the acknowledgment boundary).  Crash injection
is supported via ``fault_after_seq`` for fault-replay verification.
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Sequence

from .checkpoint_policy import CheckpointPlanner
from .contracts import (
    EVENT_REOPEN,
    EVENT_WITHDRAW,
    JOURNAL_CHECKPOINT_COMMITTED,
    JOURNAL_CHECKPOINT_POLICY,
    JOURNAL_CHUNK_RECORDED,
    JOURNAL_REPLAY_COMPLETED,
    JOURNAL_SNAPSHOT_PUBLISHED,
    JOURNAL_WITHDRAW_APPLIED,
    ChunkConflictError,
    ChunkReceipt,
    FlowRecord,
    ReplayConfig,
    ReplayInterrupted,
    ReplayReport,
    canonical_json_digest,
    chunk_key,
)
from .flow_data import group_records_into_chunks, load_schedule_for_source
from .flow_state import ReplayState, build_config_state
from .flow_store import FlowReplayStore, commit_progress


class FlowReplayService:
    """Public facade for the crowd-flow replay subsystem."""

    def __init__(
        self,
        workdir: str | Path | None = None,
        db_path: str | Path | None = None,
        config: ReplayConfig | None = None,
        store: FlowReplayStore | None = None,
    ) -> None:
        self.config = config or ReplayConfig()
        self.run_id = self.config.run_id
        self.source_id = self.config.source_id
        self._lock = threading.RLock()
        if store is not None:
            self.store = store
        else:
            if db_path is None:
                if workdir is None:
                    workdir = Path.cwd() / "flow_replay_work"
                db_path = Path(workdir) / "flow_replay.db"
            self.store = FlowReplayStore(db_path)
        self.planner = CheckpointPlanner(self.config)
        self.decision_log: list[Any] = []
        self.state = self._load_state()
        self._restore_planner()

    def _restore_planner(self) -> None:
        """Continue the adaptive tradeoff trajectory after a process restart.

        The latest logged policy decision carries the chosen interval and the
        cost/processing EMAs; restoring them means the resumed run picks up the
        same checkpoint cadence the crashed run had converged to.
        """
        if self.planner.mode != "adaptive":
            return
        event = self.store.latest_journal_event(self.run_id, JOURNAL_CHECKPOINT_POLICY)
        if event is None:
            return
        payload = event.get("payload") or {}
        interval = payload.get("interval_records")
        if interval:
            self.planner.interval = self.config.aligned_interval(int(interval))
        ckpt_ema = payload.get("checkpoint_cost_ema_ms")
        if ckpt_ema is not None:
            self.planner.checkpoint_cost_ema_ms = float(ckpt_ema)
        proc_ema = payload.get("process_ms_per_record_ema")
        if proc_ema is not None:
            self.planner.process_ms_per_record_ema = float(proc_ema)

    # ------------------------------------------------------------- lifecycle
    def _load_state(self) -> ReplayState:
        checkpoint = self.store.load_checkpoint(self.run_id)
        if checkpoint is None:
            return build_config_state(self.config)
        state = ReplayState.from_json(checkpoint["state"])
        # Config may carry a richer schedule than the checkpoint state; merge.
        state.fair_close_ts = self.config.fair_close_ts or state.fair_close_ts
        state.temperature = self.config.temperature
        state.ece_bins = self.config.ece_bins
        state.seed_booths(self.config.booth_closing_ts)
        return state

    def apply_schedule(self, schedule: dict[str, Any] | None) -> None:
        """Merge a generated schedule sidecar into config and seed booths."""
        if not schedule:
            return
        if not self.config.fair_close_ts:
            self.config.fair_close_ts = float(schedule.get("fair_close_ts", 0.0) or 0.0)
        for booth in schedule.get("booths", ()):
            bid = str(booth["booth_id"])
            self.config.booth_closing_ts.setdefault(
                bid, float(booth.get("closing_ts", self.config.fair_close_ts) or self.config.fair_close_ts)
            )
            self.config.booth_meta.setdefault(
                bid,
                {
                    "booth_name": booth.get("booth_name", ""),
                    "craft_category": booth.get("craft_category", "unknown"),
                    "zone_code": booth.get("zone_code", ""),
                    "walk_minutes": float(booth.get("walk_minutes", 5.0)),
                    "heritage_tier": booth.get("heritage_tier", "municipal"),
                    "indoor_shelter": bool(booth.get("indoor_shelter", False)),
                },
            )
        if schedule.get("n_records"):
            self.config.expected_records = int(schedule["n_records"])
        if schedule.get("chunk_size"):
            self.config.chunk_size = int(schedule["chunk_size"])
        self.state.seed_booths(self.config.booth_closing_ts)

    def close(self) -> None:
        self.store.close()

    # --------------------------------------------------------------- views
    def countdowns(self) -> dict[str, dict[str, Any]]:
        return {
            bid: entry.to_dict()
            for bid, entry in self.state.countdowns(self.config.booth_closing_ts).items()
        }

    def calibration(self) -> dict[str, Any]:
        return self.state.calibration_score().to_dict()

    def state_digest(self) -> str:
        return self.state.digest()

    def snapshot_list(self) -> list[dict[str, Any]]:
        return [row["snapshot"] for row in self.store.list_snapshots(self.run_id)]

    def journal_entries(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.store.list_journal(run_id=self.run_id, limit=limit)

    def diagnostics(self) -> dict[str, Any]:
        return self.store.diagnostics()

    # -------------------------------------------------------- journal helpers
    def _event(
        self,
        event_type: str,
        seq: int,
        payload: dict[str, Any],
        chunk_key_value: str | None = None,
    ) -> dict[str, Any]:
        payload_digest = canonical_json_digest(payload)
        seed = f"{self.run_id}|{event_type}|{int(seq)}|{chunk_key_value or ''}|{payload_digest}"
        journal_id = "FJ-" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16].upper()
        return {
            "journal_id": journal_id,
            "event_type": event_type,
            "seq": int(seq),
            "chunk_key": chunk_key_value,
            "payload": payload,
            "payload_digest": payload_digest,
        }

    def _capture_snapshot(self, reason: str) -> dict[str, Any]:
        """Build an immutable snapshot artifact from the current state."""
        state = self.state
        countdown_entries = state.countdowns(self.config.booth_closing_ts)
        calib = state.calibration_score()
        order, scores = state.guide_order(countdown_entries, self.config.top_k)
        content: dict[str, Any] = {
            "run_id": self.run_id,
            "version": state.snapshot_version + 1,
            "published_seq": state.processed_seq,
            "reason": reason,
            "as_of_ts": round(state.watermark_ts, 3),
            "state_digest": state.business_digest(),
            "countdowns": {bid: entry.to_dict() for bid, entry in countdown_entries.items()},
            "calibration": calib.to_dict(),
            "guide_order": list(order),
            "guide_scores": {bid: scores[bid] for bid in sorted(scores)},
            "withdrawn_ids": list(state.withdrawn_ids()),
        }
        digest = canonical_json_digest(content)
        snapshot_id = f"SNAP-{self.run_id}-V{content['version']:04d}"
        full = dict(content)
        full["snapshot_id"] = snapshot_id
        full["snapshot_digest"] = digest
        state.snapshot_version += 1
        state.last_snapshot_seq = state.processed_seq
        return {
            "snapshot_id": snapshot_id,
            "version": int(content["version"]),
            "published_seq": int(content["published_seq"]),
            "reason": reason,
            "as_of_ts": float(content["as_of_ts"]),
            "state_digest": str(content["state_digest"]),
            "snapshot": full,
            "snapshot_digest": digest,
        }

    # ------------------------------------------------------------ commit core
    def _commit_window(
        self,
        *,
        reason: str,
        chunk_metas: list[dict[str, Any]],
        events: list[dict[str, Any]],
        snapshots: list[dict[str, Any]],
        fold_ms: float,
        records_folded: int,
        include_completion: bool = False,
    ) -> Any:
        self.planner.observe_processing(fold_ms, records_folded)
        decision = self.planner.decide(
            self.state.processed_seq, expected_records=self.config.expected_records
        )
        self.decision_log.append(decision)
        events.append(
            self._event(
                JOURNAL_CHECKPOINT_POLICY,
                self.state.processed_seq,
                payload=decision.to_dict(),
            )
        )
        events.append(
            self._event(
                JOURNAL_CHECKPOINT_COMMITTED,
                self.state.processed_seq,
                payload={
                    "checkpoint_no": self.state.checkpoint_no + 1,
                    "reason": reason,
                    "window_chunks": len(chunk_metas),
                    "window_records": records_folded,
                    "snapshots_in_window": len(snapshots),
                    "interval_records": decision.interval_records,
                },
            )
        )
        if include_completion:
            events.append(
                self._event(
                    JOURNAL_REPLAY_COMPLETED,
                    self.state.processed_seq,
                    payload={
                        "total_records": self.state.record_count,
                        "final_state_digest": self.state.digest(),
                        "checkpoints": self.state.checkpoint_no + 1,
                        "snapshots": self.state.snapshot_version,
                    },
                )
            )
        self.state.checkpoint_seq = self.state.processed_seq
        self.state.checkpoint_no += 1
        state_json = self.state.to_json()
        t0 = time.perf_counter()
        commit_progress(
            self.store,
            run_id=self.run_id,
            source_id=self.source_id,
            state_json=state_json,
            state_digest=self.state.digest(),
            checkpoint_no=self.state.checkpoint_no,
            reason=reason,
            chunk_metas=chunk_metas,
            journal_events=events,
            snapshots=snapshots,
        )
        commit_cost_ms = (time.perf_counter() - t0) * 1000.0
        self.planner.observe_checkpoint_cost(commit_cost_ms)
        return decision

    def _append_completion_event(self) -> None:
        event = self._event(
            JOURNAL_REPLAY_COMPLETED,
            self.state.processed_seq,
            payload={
                "total_records": self.state.record_count,
                "final_state_digest": self.state.digest(),
                "checkpoints": self.state.checkpoint_no,
                "snapshots": self.state.snapshot_version,
            },
        )
        commit_progress(
            self.store,
            run_id=self.run_id,
            source_id=self.source_id,
            state_json=self.state.to_json(),
            state_digest=self.state.digest(),
            checkpoint_no=self.state.checkpoint_no,
            reason="COMPLETED",
            chunk_metas=[],
            journal_events=[event],
            snapshots=[],
        )

    # ----------------------------------------------------------- chunk ingest
    def ingest_chunk(
        self,
        records: Sequence[dict[str, Any]],
        *,
        chunk_id: str,
        source_id: str | None = None,
        chunk_digest: str | None = None,
    ) -> ChunkReceipt:
        """Ingest one handheld chunk idempotently.

        A resend with the same ``(source_id, chunk_id)`` and digest returns the
        original receipt with ``duplicate=True`` and only bumps the resend
        telemetry counter; the market journal keeps exactly one
        ``CHUNK_RECORDED`` row for the chunk.
        """
        with self._lock:
            source_id = source_id or self.source_id
            key = chunk_key(source_id, chunk_id)
            digest = chunk_digest or canonical_json_digest(list(records))
            existing = self.store.find_chunk(key)
            if existing is not None:
                if str(existing["chunk_digest"]) != digest:
                    raise ChunkConflictError(
                        key, str(existing["chunk_digest"]), digest
                    )
                resend_count = self.store.record_resend(key)
                return ChunkReceipt(
                    chunk_key=key,
                    source_id=source_id,
                    chunk_id=chunk_id,
                    chunk_digest=digest,
                    record_count=int(existing["record_count"]),
                    first_seq=int(existing["first_seq"]),
                    last_seq=int(existing["last_seq"]),
                    duplicate=True,
                    resend_count=resend_count,
                    state_digest=self.state.digest(),
                    journal_event_id=None,
                )

            parsed: list[FlowRecord] = []
            for i, raw in enumerate(records):
                rec = FlowRecord.from_dict(raw, fallback_chunk=chunk_id)
                if rec.seq <= 0:
                    rec = replace(rec, seq=self.state.processed_seq + i + 1)
                if not rec.chunk_id:
                    rec = replace(rec, chunk_id=chunk_id)
                parsed.append(rec)
            parsed.sort(key=lambda r: (r.seq, r.record_id))

            events: list[dict[str, Any]] = []
            snaps: list[dict[str, Any]] = []
            t0 = time.perf_counter()
            self._fold_records(parsed, chunk_id=chunk_id, events=events, snaps=snaps)
            fold_ms = (time.perf_counter() - t0) * 1000.0

            first_seq = parsed[0].seq if parsed else self.state.processed_seq
            last_seq = parsed[-1].seq if parsed else self.state.processed_seq
            meta = {
                "chunk_key": key,
                "chunk_id": chunk_id,
                "chunk_digest": digest,
                "record_count": len(parsed),
                "first_seq": int(first_seq),
                "last_seq": int(last_seq),
            }
            chunk_event = self._event(
                JOURNAL_CHUNK_RECORDED,
                int(last_seq),
                payload={
                    "source_id": source_id,
                    "chunk_id": chunk_id,
                    "record_count": len(parsed),
                    "first_seq": int(first_seq),
                    "last_seq": int(last_seq),
                    "chunk_digest": digest,
                    "ingest_path": "HANDHELD",
                },
                chunk_key_value=key,
            )
            events.insert(0, chunk_event)
            self._commit_window(
                reason="CHUNK_INGEST",
                chunk_metas=[meta],
                events=events,
                snapshots=snaps,
                fold_ms=fold_ms,
                records_folded=len(parsed),
            )
            return ChunkReceipt(
                chunk_key=key,
                source_id=source_id,
                chunk_id=chunk_id,
                chunk_digest=digest,
                record_count=len(parsed),
                first_seq=int(first_seq),
                last_seq=int(last_seq),
                duplicate=False,
                resend_count=0,
                state_digest=self.state.digest(),
                journal_event_id=chunk_event["journal_id"],
            )

    # ------------------------------------------------------------- bulk replay
    def replay(
        self,
        source: "str | Path | Iterable[dict[str, Any]]",
        *,
        fault_after_seq: int | None = None,
        **kwargs: Any,
    ) -> ReplayReport:
        """Unified replay entry: a JSONL path or an iterable of raw records."""
        if isinstance(source, (str, Path)):
            return self.replay_file(source, fault_after_seq=fault_after_seq)
        return self.replay_records(
            source, fault_after_seq=fault_after_seq, **kwargs
        )

    def replay_file(
        self,
        source_path: str | Path,
        *,
        fault_after_seq: int | None = None,
    ) -> ReplayReport:
        """Stream a JSONL file through the replay engine (resume-aware)."""
        path = Path(source_path)
        schedule = load_schedule_for_source(path)
        self.apply_schedule(schedule)
        from .flow_data import iter_jsonl_records

        return self.replay_records(
            iter_jsonl_records(path),
            source_id=self.source_id,
            source_path=str(path),
            fault_after_seq=fault_after_seq,
        )

    def replay_records(
        self,
        records: Iterable[dict[str, Any]],
        *,
        source_id: str | None = None,
        source_path: str | None = None,
        fault_after_seq: int | None = None,
    ) -> ReplayReport:
        """Core streaming driver over an in-memory/iterable raw record stream."""
        with self._lock:
            source_id = source_id or self.source_id
            started = time.perf_counter()
            chunks = group_records_into_chunks(
                records, chunk_size=self.config.chunk_size
            )

            chunks_seen = 0
            chunks_committed = 0
            seen_records = 0
            pending_metas: list[dict[str, Any]] = []
            pending_events: list[dict[str, Any]] = []
            pending_snaps: list[dict[str, Any]] = []
            window_fold_ms = 0.0
            window_records = 0
            fault_info: dict[str, int] | None = None
            interrupted = False

            def flush_window(reason: str, *, completion: bool = False) -> None:
                nonlocal pending_metas, pending_events, pending_snaps
                nonlocal window_fold_ms, window_records, chunks_committed
                if not pending_metas and not pending_events and not pending_snaps:
                    return
                self._commit_window(
                    reason=reason,
                    chunk_metas=list(pending_metas),
                    events=list(pending_events),
                    snapshots=list(pending_snaps),
                    fold_ms=window_fold_ms,
                    records_folded=window_records,
                    include_completion=completion,
                )
                chunks_committed += len(pending_metas)
                pending_metas = []
                pending_events = []
                pending_snaps = []
                window_fold_ms = 0.0
                window_records = 0

            try:
                for chunk in chunks:
                    chunks_seen += 1
                    seen_records += len(chunk.records)
                    # Resume: a durable checkpoint is always chunk-aligned, so
                    # skip whole committed chunks without folding them.
                    if chunk.last_seq <= self.state.checkpoint_seq:
                        continue
                    key = chunk_key(source_id, chunk.chunk_id)
                    digest = canonical_json_digest(chunk.records)
                    parsed = [
                        FlowRecord.from_dict(raw, fallback_chunk=chunk.chunk_id)
                        for raw in chunk.records
                    ]
                    t0 = time.perf_counter()
                    lifecycle_events: list[dict[str, Any]] = []
                    self._fold_records(
                        parsed,
                        chunk_id=chunk.chunk_id,
                        events=lifecycle_events,
                        snaps=pending_snaps,
                        fault_after_seq=fault_after_seq,
                        fault_sink=lambda seq: self._fault_sink(seq),
                    )
                    window_fold_ms += (time.perf_counter() - t0) * 1000.0
                    window_records += len(parsed)

                    meta = {
                        "chunk_key": key,
                        "chunk_id": chunk.chunk_id,
                        "chunk_digest": digest,
                        "record_count": len(parsed),
                        "first_seq": int(chunk.first_seq),
                        "last_seq": int(chunk.last_seq),
                    }
                    chunk_event = self._event(
                        JOURNAL_CHUNK_RECORDED,
                        int(chunk.last_seq),
                        payload={
                            "source_id": source_id,
                            "chunk_id": chunk.chunk_id,
                            "record_count": len(parsed),
                            "first_seq": int(chunk.first_seq),
                            "last_seq": int(chunk.last_seq),
                            "chunk_digest": digest,
                            "ingest_path": "FILE_STREAM",
                        },
                        chunk_key_value=key,
                    )
                    pending_events.extend(lifecycle_events)
                    pending_events.append(chunk_event)
                    pending_metas.append(meta)

                    # Checkpoint policy boundary (interval is chunk-aligned).
                    gap = self.state.processed_seq - self.state.checkpoint_seq
                    if gap >= self.planner.interval:
                        flush_window("PERIODIC")
            except ReplayInterrupted as exc:
                interrupted = True
                fault_info = {
                    "fault_seq": exc.fault_seq,
                    "checkpoint_seq_at_interrupt": exc.checkpoint_seq,
                }
                # Simulated crash: discard the dirty window.  The service is
                # expected to be closed/discarded by the caller and resumed from
                # the durable checkpoint in the store.
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                report = self._build_report(
                    source_id=source_id,
                    source_path=source_path,
                    started_elapsed_ms=elapsed_ms,
                    total_records=seen_records,
                    chunks_seen=chunks_seen,
                    chunks_committed=chunks_committed,
                    interrupted=True,
                    fault_info=fault_info,
                    errors=(str(exc),),
                )
                return report

            # End of stream: commit the residual window / completion marker.
            completion_event = self._event(
                JOURNAL_REPLAY_COMPLETED,
                self.state.processed_seq,
                payload={
                    "total_records": self.state.record_count,
                    "final_state_digest": self.state.digest(),
                    "checkpoints": self.state.checkpoint_no,
                    "snapshots": self.state.snapshot_version,
                },
            )
            if pending_metas or pending_snaps:
                pending_events.append(completion_event)
                flush_window("COMPLETED", completion=False)
            else:
                # All windows were already committed at policy boundaries.
                self._append_completion_event()

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return self._build_report(
                source_id=source_id,
                source_path=source_path,
                started_elapsed_ms=elapsed_ms,
                total_records=seen_records,
                chunks_seen=chunks_seen,
                chunks_committed=chunks_committed,
                interrupted=False,
                fault_info=None,
                errors=(),
            )

    def _fault_sink(self, seq: int) -> None:
        raise ReplayInterrupted(seq, self.state.checkpoint_seq)

    def _fold_records(
        self,
        parsed: Sequence[FlowRecord],
        *,
        chunk_id: str,
        events: list[dict[str, Any]],
        snaps: list[dict[str, Any]],
        fault_after_seq: int | None = None,
        fault_sink: Any = None,
    ) -> None:
        """Fold records in order, emitting lifecycle journal + snapshots."""
        snap_every = max(1, int(self.config.snapshot_every_records))
        for record in parsed:
            if record.seq and record.seq <= self.state.checkpoint_seq:
                continue
            markers = self.state.apply(record, self.config.booth_closing_ts)
            for marker in markers:
                if marker == EVENT_WITHDRAW:
                    events.append(
                        self._event(
                            JOURNAL_WITHDRAW_APPLIED,
                            record.seq,
                            payload={
                                "booth_id": record.booth_id,
                                "withdraw_seq": record.seq,
                                "event_ts": round(record.ts, 3),
                                "chunk_id": record.chunk_id or chunk_id,
                                "reason_code": "BOOTH_WITHDRAWN_EARLY",
                            },
                        )
                    )
                    snap = self._capture_snapshot("WITHDRAWAL")
                    snaps.append(snap)
                    events.append(
                        self._event(
                            JOURNAL_SNAPSHOT_PUBLISHED,
                            record.seq,
                            payload={
                                "snapshot_id": snap["snapshot_id"],
                                "version": snap["version"],
                                "reason": "WITHDRAWAL",
                                "booth_id": record.booth_id,
                            },
                        )
                    )
                elif marker == EVENT_REOPEN:
                    events.append(
                        self._event(
                            JOURNAL_WITHDRAW_APPLIED,
                            record.seq,
                            payload={
                                "booth_id": record.booth_id,
                                "reopen_seq": record.seq,
                                "event_ts": round(record.ts, 3),
                                "chunk_id": record.chunk_id or chunk_id,
                                "reason_code": "BOOTH_REOPENED",
                            },
                        )
                    )
                    snap = self._capture_snapshot("REOPEN")
                    snaps.append(snap)
                    events.append(
                        self._event(
                            JOURNAL_SNAPSHOT_PUBLISHED,
                            record.seq,
                            payload={
                                "snapshot_id": snap["snapshot_id"],
                                "version": snap["version"],
                                "reason": "REOPEN",
                                "booth_id": record.booth_id,
                            },
                        )
                    )
            if (
                self.state.processed_seq % snap_every == 0
                and self.state.processed_seq > self.state.last_snapshot_seq
            ):
                snap = self._capture_snapshot("PERIODIC")
                snaps.append(snap)
                events.append(
                    self._event(
                        JOURNAL_SNAPSHOT_PUBLISHED,
                        self.state.processed_seq,
                        payload={
                            "snapshot_id": snap["snapshot_id"],
                            "version": snap["version"],
                            "reason": "PERIODIC",
                        },
                    )
                )
            if fault_after_seq is not None and record.seq >= fault_after_seq:
                if fault_sink is not None:
                    fault_sink(record.seq)
                else:
                    raise ReplayInterrupted(record.seq, self.state.checkpoint_seq)

    def _build_report(
        self,
        *,
        source_id: str,
        source_path: str | None,
        started_elapsed_ms: float,
        total_records: int,
        chunks_seen: int,
        chunks_committed: int,
        interrupted: bool,
        fault_info: dict[str, int] | None,
        errors: tuple[str, ...],
    ) -> ReplayReport:
        snapshots = self.store.list_snapshots(self.run_id)
        return ReplayReport(
            run_id=self.run_id,
            source_id=source_id,
            source_path=source_path,
            completed=not interrupted and not errors,
            interrupted=interrupted,
            total_records=int(total_records),
            processed_seq=self.state.processed_seq,
            record_count=self.state.record_count,
            chunks_seen=chunks_seen,
            chunks_committed=chunks_committed,
            duplicate_chunks_ignored=0,
            checkpoints=self.state.checkpoint_no,
            snapshots_published=len(snapshots),
            withdrawals_applied=self.state.withdrawal_count,
            watermark_ts=self.state.watermark_ts,
            final_state_digest=self.state.digest(),
            countdowns=self.countdowns(),
            calibration=self.calibration(),
            snapshots=tuple(row["snapshot"] for row in snapshots),
            policy_decisions=tuple(d.to_dict() for d in self.decision_log),
            elapsed_ms=started_elapsed_ms,
            fault_seq=(fault_info or {}).get("fault_seq"),
            checkpoint_seq_at_interrupt=(fault_info or {}).get("checkpoint_seq_at_interrupt"),
            rework_records=(
                int(fault_info["fault_seq"]) - int(fault_info["checkpoint_seq_at_interrupt"])
                if fault_info
                else None
            ),
            errors=errors,
        )
