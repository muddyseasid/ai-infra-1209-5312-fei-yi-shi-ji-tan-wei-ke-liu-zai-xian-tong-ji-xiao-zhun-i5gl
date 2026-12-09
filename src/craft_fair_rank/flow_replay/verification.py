"""End-to-end verification of the six replay reliability guarantees.

``run_fault_replay_scenario`` runs the deterministic 10k night-market fixture
three ways — clean full run, crash at a configured sequence, then resume from
the durable checkpoint — and asserts:

* resume equivalence of the final state digest, the full countdown vector, and
  the streaming calibration score (exact canonical equality);
* identical immutable snapshot fingerprints between full and resumed runs;
* chunk resend idempotency (market journal row exactly once);
* late withdrawal flips subsequent countdown/guide snapshots while the
  earlier published snapshot stays frozen (SQL trigger enforces it);
* the adaptive/fixed checkpoint tradeoff decision is persisted to the journal.

``run_fuzz_trials`` randomises size/chunk/interval/mode/fault/withdrawal points
and repeats the equivalence + dedup + snapshot checks to shake out edge cases.
"""

from __future__ import annotations

import random
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from .contracts import (
    JOURNAL_CHECKPOINT_POLICY,
    canonical_json_digest,
    ReplayConfig,
)
from .flow_data import generate_flow_dataset, read_chunk_records
from .service import FlowReplayService


def _fingerprints(store: Any, run_id: str) -> list[tuple[Any, ...]]:
    return [
        (row["version"], row["published_seq"], row["reason"], row["snapshot_digest"])
        for row in store.list_snapshots(run_id)
    ]


def _snapshot_by_seq(snapshots: list[dict[str, Any]], seq: int) -> dict[str, Any] | None:
    for snap in snapshots:
        if int(snap["published_seq"]) == int(seq):
            return snap
    return None


def _equivalence_checks(
    full_svc: FlowReplayService,
    resume_svc: FlowReplayService,
    run_id: str,
) -> dict[str, Any]:
    full_countdown = full_svc.countdowns()
    resume_countdown = resume_svc.countdowns()
    full_cal = full_svc.calibration()
    resume_cal = resume_svc.calibration()

    countdown_match = canonical_json_digest(full_countdown) == canonical_json_digest(
        resume_countdown
    )
    calibration_match = canonical_json_digest(full_cal) == canonical_json_digest(resume_cal)
    # Business fold digest excludes checkpoint counters whose scheduling may
    # legitimately differ between a clean run and a crash/resume chain.
    state_match = full_svc.state.business_digest() == resume_svc.state.business_digest()
    full_business_digest = full_svc.state.business_digest()
    resume_business_digest = resume_svc.state.business_digest()
    snapshots_match = _fingerprints(full_svc.store, run_id) == _fingerprints(
        resume_svc.store, run_id
    )

    max_countdown_delta = 0.0
    for bid, full_entry in full_countdown.items():
        resume_entry = resume_countdown.get(bid) or {}
        a = full_entry.get("closing_in_min")
        b = resume_entry.get("closing_in_min")
        if a is not None and b is not None:
            max_countdown_delta = max(max_countdown_delta, abs(float(a) - float(b)))
        if full_entry.get("status") != resume_entry.get("status"):
            countdown_match = False
    cal_score_delta = abs(float(full_cal["calibration_score"]) - float(resume_cal["calibration_score"]))

    return {
        "countdown_exact_match": countdown_match,
        "calibration_exact_match": calibration_match,
        "state_digest_match": state_match,
        "snapshot_fingerprints_match": snapshots_match,
        "max_countdown_abs_delta": max_countdown_delta,
        "calibration_score_abs_delta": cal_score_delta,
        "full_state_digest": full_business_digest,
        "resume_state_digest": resume_business_digest,
        "full_calibration": full_cal,
        "resume_calibration": resume_cal,
        "full_countdown": full_countdown,
        "resume_countdown": resume_countdown,
        "full_snapshot_fingerprints": _fingerprints(full_svc.store, run_id),
        "resume_snapshot_fingerprints": _fingerprints(resume_svc.store, run_id),
    }


def _duplicate_resend_check(
    svc: FlowReplayService,
    dataset_jsonl: Path,
    chunk_id: str,
    run_id: str,
    source_id: str,
) -> dict[str, Any]:
    records = read_chunk_records(dataset_jsonl, chunk_id)
    if not records:
        return {"ok": False, "reason": f"chunk {chunk_id} not found in dataset"}
    key = f"{source_id}::{chunk_id}"
    digest_before = svc.state_digest()
    receipt1 = svc.ingest_chunk(records, chunk_id=chunk_id, source_id=source_id)
    receipt2 = svc.ingest_chunk(records, chunk_id=chunk_id, source_id=source_id)
    journal_rows = svc.store.count_chunk_journal_rows(run_id, key)
    digest_after = svc.state_digest()
    return {
        "ok": (
            receipt1.duplicate is True
            and receipt2.duplicate is True
            and receipt2.resend_count == 2
            and journal_rows == 1
            and digest_before == digest_after
        ),
        "chunk_id": chunk_id,
        "chunk_key": key,
        "record_count": len(records),
        "first_resend_duplicate": receipt1.duplicate,
        "second_resend_duplicate": receipt2.duplicate,
        "resend_count": receipt2.resend_count,
        "journal_rows_for_chunk": journal_rows,
        "state_digest_unchanged": digest_before == digest_after,
    }


def _withdrawal_snapshot_check(
    svc: FlowReplayService,
    withdrawal_seq: int,
    withdrawal_booth: str,
) -> dict[str, Any]:
    snapshots = svc.snapshot_list()
    pre_candidates = [s for s in snapshots if int(s["published_seq"]) < withdrawal_seq]
    pre = max(pre_candidates, key=lambda s: int(s["published_seq"]), default=None)
    post = _snapshot_by_seq(snapshots, withdrawal_seq)
    if post is None:
        post = next(
            (s for s in snapshots if withdrawal_booth in s.get("withdrawn_ids", [])),
            None,
        )

    checks: dict[str, Any] = {"ok": False}
    if pre is None or post is None:
        checks["reason"] = "missing pre/post withdrawal snapshots"
        checks["pre_seq"] = pre["published_seq"] if pre else None
        checks["post_seq"] = post["published_seq"] if post else None
        return checks

    pre_entry = pre["countdowns"].get(withdrawal_booth, {})
    post_entry = post["countdowns"].get(withdrawal_booth, {})

    # Immutability: attempt to mutate the already-published pre snapshot.
    immutable_error = ""
    try:
        with svc.store.transaction() as conn:
            conn.execute(
                "UPDATE flow_snapshots SET reason = 'TAMPERED' WHERE snapshot_id = ?",
                (pre["snapshot_id"],),
            )
    except sqlite3.IntegrityError as exc:
        immutable_error = str(exc)
    except sqlite3.DatabaseError as exc:  # pragma: no cover - defensive
        immutable_error = str(exc)
    after_row = svc.store.get_snapshot(pre["snapshot_id"])
    unchanged = after_row is not None and after_row["snapshot_digest"] == pre["snapshot_digest"]
    delete_blocked = False
    try:
        with svc.store.transaction() as conn:
            conn.execute(
                "DELETE FROM flow_snapshots WHERE snapshot_id = ?",
                (pre["snapshot_id"],),
            )
    except sqlite3.IntegrityError:
        delete_blocked = True
    except sqlite3.DatabaseError:
        delete_blocked = True

    checks.update(
        {
            "ok": (
                pre_entry.get("status") == "OPEN"
                and post_entry.get("status") == "WITHDRAWN"
                and post_entry.get("closing_in_min") is None
                and withdrawal_booth in post.get("withdrawn_ids", [])
                and withdrawal_booth not in post.get("guide_order", [])
                and immutable_error.startswith("FLOW_SNAPSHOT_IMMUTABLE")
                and unchanged
                and delete_blocked
            ),
            "pre_snapshot_seq": pre["published_seq"],
            "pre_snapshot_id": pre["snapshot_id"],
            "pre_status": pre_entry.get("status"),
            "pre_reason_code": pre_entry.get("reason_code"),
            "post_snapshot_seq": post["published_seq"],
            "post_snapshot_id": post["snapshot_id"],
            "post_reason": post.get("reason"),
            "post_status": post_entry.get("status"),
            "post_reason_code": post_entry.get("reason_code"),
            "post_guide_order": post.get("guide_order"),
            "update_blocked": bool(immutable_error),
            "delete_blocked": delete_blocked,
            "old_snapshot_digest_unchanged": unchanged,
        }
    )
    return checks


def _policy_log_check(svc: FlowReplayService, run_id: str, *, expect_adaptive: bool) -> dict[str, Any]:
    events = [
        e for e in svc.journal_entries(limit=2000) if e["event_type"] == JOURNAL_CHECKPOINT_POLICY
    ]
    decisions = [e["payload"] for e in events]
    valid = all(
        d.get("rationale")
        and d.get("candidate_scores")
        and int(d.get("interval_records", 0)) > 0
        for d in decisions
    )
    modes = {str(d.get("mode")) for d in decisions}
    adaptive_seen = "adaptive" in modes
    intervals = [int(d["interval_records"]) for d in decisions]
    return {
        "ok": len(decisions) >= 1 and valid and (not expect_adaptive or adaptive_seen),
        "policy_decision_count": len(decisions),
        "modes": sorted(modes),
        "intervals": intervals,
        "latest_rationale": decisions[-1]["rationale"] if decisions else "",
        "logged_event_ids": [e["journal_id"] for e in events[:3]],
    }


def _run_one_phase(
    root: Path,
    dataset_jsonl: Path,
    schedule: dict[str, Any],
    *,
    phase: str,
    n_records: int,
    chunk_size: int,
    policy_mode: str,
    checkpoint_every: int,
    fault_seq: int | None,
    withdrawal_seq: int,
    withdrawal_booth: str,
    source_id: str,
    run_id: str,
) -> dict[str, Any]:
    """Run clean-full vs fault+resume for one policy phase and assert."""
    full_dir = root / f"{phase}_full"
    fault_dir = root / f"{phase}_fault"
    full_dir.mkdir(parents=True, exist_ok=True)
    fault_dir.mkdir(parents=True, exist_ok=True)

    def make_config() -> ReplayConfig:
        return ReplayConfig.from_schedule(
            schedule,
            run_id=run_id,
            source_id=source_id,
            policy_mode=policy_mode,
            checkpoint_every_records=checkpoint_every,
            # ~10 periodic versions across the run so a withdrawal always has
            # an earlier published snapshot to compare against.
            snapshot_every_records=max(1, n_records // 10),
            memory_limit_mib=64.0,
        )

    # ---- clean full run (reference) ----
    svc_full = FlowReplayService(workdir=full_dir, config=make_config())
    rep_full = svc_full.replay_file(dataset_jsonl)

    # ---- crash at fault_seq (driver returns an interrupted report) ----
    svc_crash = FlowReplayService(workdir=fault_dir, config=make_config())
    rep_crash = svc_crash.replay_file(dataset_jsonl, fault_after_seq=fault_seq)
    crash_info = {
        "interrupted": rep_crash.interrupted,
        "fault_seq": rep_crash.fault_seq,
        "checkpoint_seq_at_interrupt": rep_crash.checkpoint_seq_at_interrupt,
        "rework_records": rep_crash.rework_records,
    }
    svc_crash.close()

    # ---- resume in a brand-new service over the same durable workdir ----
    svc_resume = FlowReplayService(workdir=fault_dir, config=make_config())
    rep_resume = svc_resume.replay_file(dataset_jsonl)

    equivalence = _equivalence_checks(svc_full, svc_resume, run_id)
    chunk_id = f"CHK-{37 % max(1, n_records // chunk_size):04d}"
    # Pick a chunk that exists for small datasets too.
    available_chunks = max(1, (n_records + chunk_size - 1) // chunk_size)
    chunk_index = min(37, available_chunks - 1)
    chunk_id = f"CHK-{chunk_index:04d}"
    dedup = _duplicate_resend_check(svc_resume, dataset_jsonl, chunk_id, run_id, source_id)
    withdrawal = _withdrawal_snapshot_check(svc_full, withdrawal_seq, withdrawal_booth)
    policy = _policy_log_check(svc_resume, run_id, expect_adaptive=(policy_mode == "adaptive"))

    phase_ok = (
        rep_full.completed
        and rep_resume.completed
        and equivalence["countdown_exact_match"]
        and equivalence["calibration_exact_match"]
        and equivalence["state_digest_match"]
        and equivalence["snapshot_fingerprints_match"]
        and dedup["ok"]
        and withdrawal["ok"]
        and policy["ok"]
        and (fault_seq is None or crash_info["interrupted"])
    )

    svc_full.close()
    svc_resume.close()

    return {
        "phase": phase,
        "ok": phase_ok,
        "policy_mode": policy_mode,
        "fault_seq": fault_seq,
        "crash": crash_info,
        "resume_completed": rep_resume.completed,
        "full_records": rep_full.record_count,
        "resume_records": rep_resume.record_count,
        "equivalence": {
            k: v for k, v in equivalence.items()
            if k not in ("full_countdown", "resume_countdown",
                         "full_snapshot_fingerprints", "resume_snapshot_fingerprints")
        },
        "duplicate_resend": dedup,
        "withdrawal_snapshot": withdrawal,
        "policy_log": policy,
    }


def run_fault_replay_scenario(
    workdir: str | Path | None = None,
    *,
    n_records: int = 10_000,
    seed: int = 20261209,
    chunk_size: int = 100,
    fault_seq: int | None = None,
    checkpoint_every: int = 500,
    withdrawal_seq: int | None = None,
    withdrawal_booth: str = "BTH-CUT-05",
    source_id: str = "NIGHT-FAIR-FLOW",
    run_id: str = "FLOW-SCENARIO",
    work_root: Path | None = None,
) -> dict[str, Any]:
    """Run the full fault/resume/dedup/withdrawal/policy verification scenario."""
    root = Path(workdir) if workdir is not None else Path(
        tempfile.mkdtemp(prefix="craft-fault-replay-")
    )
    root.mkdir(parents=True, exist_ok=True)
    if fault_seq is None:
        fault_seq = min(4523, max(chunk_size + 1, int(n_records * 0.45)))
    if withdrawal_seq is None:
        withdrawal_seq = min(6201, max(chunk_size * 2, int(n_records * 0.62)))

    dataset = generate_flow_dataset(
        root / f"flow_records_{n_records}.jsonl",
        n_records=n_records,
        seed=seed,
        chunk_size=chunk_size,
        withdrawal_seq=withdrawal_seq,
        withdrawal_booth=withdrawal_booth,
    )
    schedule = dataset.schedule()

    fixed_phase = _run_one_phase(
        root, dataset.jsonl_path, schedule,
        phase="fixed-drill",
        n_records=n_records, chunk_size=chunk_size,
        policy_mode="fixed", checkpoint_every=checkpoint_every,
        fault_seq=fault_seq,
        withdrawal_seq=dataset.withdrawal_seq, withdrawal_booth=dataset.withdrawal_booth,
        source_id=source_id, run_id=run_id,
    )
    adaptive_fault = min(7331, max(chunk_size + 1, int(n_records * 0.73)))
    adaptive_phase = _run_one_phase(
        root, dataset.jsonl_path, schedule,
        phase="adaptive-drill",
        n_records=n_records, chunk_size=chunk_size,
        policy_mode="adaptive", checkpoint_every=checkpoint_every,
        fault_seq=adaptive_fault,
        withdrawal_seq=dataset.withdrawal_seq, withdrawal_booth=dataset.withdrawal_booth,
        source_id=source_id, run_id=run_id + "-ADAPT",
    )

    checks = {
        "fixed_phase_ok": fixed_phase["ok"],
        "adaptive_phase_ok": adaptive_phase["ok"],
        "countdown_resume_equivalent": (
            fixed_phase["equivalence"]["countdown_exact_match"]
            and adaptive_phase["equivalence"]["countdown_exact_match"]
        ),
        "calibration_resume_equivalent": (
            fixed_phase["equivalence"]["calibration_exact_match"]
            and adaptive_phase["equivalence"]["calibration_exact_match"]
        ),
        "state_digest_resume_equivalent": (
            fixed_phase["equivalence"]["state_digest_match"]
            and adaptive_phase["equivalence"]["state_digest_match"]
        ),
        "snapshots_resume_equivalent": (
            fixed_phase["equivalence"]["snapshot_fingerprints_match"]
            and adaptive_phase["equivalence"]["snapshot_fingerprints_match"]
        ),
        "chunk_resend_logged_once": (
            fixed_phase["duplicate_resend"]["ok"]
            and adaptive_phase["duplicate_resend"]["ok"]
        ),
        "late_withdrawal_changes_guide_and_freezes_old": (
            fixed_phase["withdrawal_snapshot"]["ok"]
            and adaptive_phase["withdrawal_snapshot"]["ok"]
        ),
        "checkpoint_tradeoff_logged": (
            fixed_phase["policy_log"]["ok"] and adaptive_phase["policy_log"]["ok"]
        ),
        # Fixed intervals are rounded up to chunk boundaries by the planner,
        # so the rework tail is bounded by that aligned interval.
        "fixed_drill_rework_bounded": (
            fixed_phase["crash"]["rework_records"] is not None
            and 0 < int(fixed_phase["crash"]["rework_records"])
            <= ((checkpoint_every + chunk_size - 1) // chunk_size) * chunk_size
        ),
    }
    ok = all(checks.values())
    return {
        "mode": "fault-replay",
        "ok": ok,
        "checks": checks,
        "dataset": {
            "path": str(dataset.jsonl_path),
            "n_records": dataset.n_records,
            "chunk_size": dataset.chunk_size,
            "seed": dataset.seed,
            "withdrawal_seq": dataset.withdrawal_seq,
            "withdrawal_booth": dataset.withdrawal_booth,
        },
        "phases": [fixed_phase, adaptive_phase],
        "workdir": str(root),
    }


def run_fuzz_trials(
    trials: int = 24,
    *,
    base_seed: int = 20261209,
    workdir: str | Path | None = None,
) -> dict[str, Any]:
    """Randomised crash/dedup/withdrawal equivalence trials."""
    root = Path(workdir) if workdir is not None else Path(
        tempfile.mkdtemp(prefix="craft-fuzz-replay-")
    )
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(base_seed)
    results: list[dict[str, Any]] = []

    for trial in range(max(1, int(trials))):
        seed = rng.randrange(1, 10**9)
        n_records = rng.choice([500, 800, 1200, 2000, 3000])
        chunk_size = rng.choice([50, 100, 200])
        interval = rng.choice([100, 200, 400, 500])
        policy_mode = rng.choice(["fixed", "adaptive"])
        fault_seq = rng.randint(chunk_size + 1, max(chunk_size + 2, n_records - 1))
        # Keep the late withdrawal inside the window where the target booth is
        # still nominally open (BTH-CUT-05 closes ~0.883 of the evening): the
        # check then observes a genuine OPEN -> WITHDRAWN transition rather than
        # a normal scheduled close.
        w_low = max(chunk_size * 2, int(n_records * 0.30))
        w_high = max(w_low + 1, int(n_records * 0.80))
        withdrawal_seq = rng.randint(w_low, min(w_high, n_records - 2))
        trial_dir = root / f"trial-{trial:03d}"
        try:
            scenario = run_fault_replay_scenario(
                workdir=trial_dir,
                n_records=n_records,
                seed=seed,
                chunk_size=chunk_size,
                checkpoint_every=interval,
                fault_seq=fault_seq,
                withdrawal_seq=withdrawal_seq,
                run_id=f"FUZZ-{trial:03d}",
            )
            results.append(
                {
                    "trial": trial,
                    "ok": bool(scenario["ok"]),
                    "seed": seed,
                    "n_records": n_records,
                    "chunk_size": chunk_size,
                    "interval": interval,
                    "policy_mode": policy_mode,
                    "fault_seq": fault_seq,
                    "withdrawal_seq": withdrawal_seq,
                    "checks": scenario["checks"],
                }
            )
        except Exception as exc:  # noqa: BLE001 - fuzz must report and continue
            results.append(
                {
                    "trial": trial,
                    "ok": False,
                    "seed": seed,
                    "n_records": n_records,
                    "chunk_size": chunk_size,
                    "interval": interval,
                    "policy_mode": policy_mode,
                    "fault_seq": fault_seq,
                    "withdrawal_seq": withdrawal_seq,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    passed = sum(1 for r in results if r["ok"])
    return {
        "mode": "fuzz",
        "trials": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "ok": passed == len(results),
        "base_seed": base_seed,
        "workdir": str(root),
        "results": results,
    }
