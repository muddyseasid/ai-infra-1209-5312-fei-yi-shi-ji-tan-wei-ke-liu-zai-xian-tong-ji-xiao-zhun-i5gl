"""Structured JSON CLI for craft_fair_rank."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .core.fair_state_store import QuotaVersionConflict, load_fair_policy
from .fair_quota_registry.quota_allocator import hamilton_apportion
from .flow_replay import (
    ChunkConflictError,
    FlowReplayService,
    ReplayConfig,
    generate_flow_dataset,
    run_fault_replay_scenario,
    run_fuzz_trials,
    run_replay_benchmark,
)
from .market_rank_journal.service import MarketRankJournalService
from .visit_score_calib.logit_calibrator import logsumexp_shifted, softmax_shifted


def _sample_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "sample_data"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _default_flow_source() -> Path:
    """Prefer the committed 10k fixture; otherwise generate one in temp."""
    committed = _sample_dir() / "flow_records_10k.jsonl"
    if committed.is_file():
        return committed
    generated = Path(tempfile.gettempdir()) / "craft_fair_flow_records_10k.jsonl"
    if not generated.is_file():
        generate_flow_dataset(generated, n_records=10_000)
    return generated


def run_demo(db_path: str | None = None) -> dict[str, Any]:
    sdir = _sample_dir()
    booths_data = _read_json(sdir / "craft_fair_booths.json")
    sched_data = _read_json(sdir / "craft_quota_schedule.json")
    policy = load_fair_policy()

    with tempfile.TemporaryDirectory() as tmpdir:
        target = db_path or str(Path(tmpdir) / "fair_demo.db")
        svc = MarketRankJournalService(db_path=target, policy=policy)
        try:
            seeded = svc.seed_quota_editions(sched_data["quota_editions"])
            fit_rep = svc.calibrator.fit_temperature(sched_data["calibration_samples"])
            res_single = svc.rank_itinerary(
                booth_rows=booths_data["booths"],
                context_payload=booths_data["visitor_context"],
                exposure_rows=booths_data["exposure_history"],
                temperature_override=fit_rep.best_temperature,
            )
            res_padded = svc.rank_itinerary(
                booth_rows=booths_data["booths"],
                context_payload=booths_data["visitor_context"],
                exposure_rows=booths_data["exposure_history"],
                pad_to_batch=16,
                temperature_override=fit_rep.best_temperature,
            )
            return {
                "mode": "demo",
                "seeded_editions": [e["edition_id"] for e in seeded],
                "calibration_fit": {
                    "best_temperature": fit_rep.best_temperature,
                    "uncalibrated_ece": fit_rep.uncalibrated_ece,
                    "calibrated_ece": fit_rep.calibrated_ece,
                },
                "itinerary": res_single.to_dict(),
                "padded_batch_order_match": [i["booth_id"] for i in res_single.ranked_items]
                == [i["booth_id"] for i in res_padded.ranked_items],
                "store_diagnostics": svc.store.diagnostics(),
            }
        finally:
            svc.close()


def run_degraded(db_path: str | None = None) -> dict[str, Any]:
    sdir = _sample_dir()
    booths_data = _read_json(sdir / "craft_fair_booths.json")
    sched_data = _read_json(sdir / "craft_quota_schedule.json")
    deg_data = _read_json(sdir / "degraded_fair_cases.json")["degraded_cases"]
    policy = load_fair_policy()

    with tempfile.TemporaryDirectory() as tmpdir:
        target = db_path or str(Path(tmpdir) / "fair_degraded.db")
        svc = MarketRankJournalService(db_path=target, policy=policy)
        try:
            svc.seed_quota_editions(sched_data["quota_editions"])
            cas_error = ""
            try:
                svc.quota_registry.promote_edition("FAIR-QUOTA-EVE-V2", "ACTIVE", expected_version=88)
            except QuotaVersionConflict as exc:
                cas_error = str(exc)

            logits = deg_data["extreme_logits"]
            lse = logsumexp_shifted(logits)
            probs = softmax_shifted(logits)
            alloc = hamilton_apportion(deg_data["hamilton_weights"], deg_data["hamilton_total_slots"])

            booths_with_ood = list(booths_data["booths"]) + [deg_data["ood_booth"]]
            ctx_empty_rel = dict(booths_data["visitor_context"])
            ctx_empty_rel["relevant_booth_ids"] = []
            res = svc.rank_itinerary(
                booth_rows=booths_with_ood,
                context_payload=ctx_empty_rel,
                exposure_rows=[],
                pad_to_batch=12,
            )
            return {
                "mode": "degraded",
                "stale_cas_error": cas_error,
                "extreme_logsumexp": lse,
                "extreme_softmax_sum": sum(probs),
                "hamilton_allocation": alloc.to_dict(),
                "ood_rejected_ids": list(res.ood_rejected_ids),
                "empty_relevant_metrics": res.metrics.to_dict(),
                "batch_invariant": res.batch_invariant,
            }
        finally:
            svc.close()


def run_rank_command(top_k: int, raining: bool, pad_to: int | None) -> dict[str, Any]:
    sdir = _sample_dir()
    booths_data = _read_json(sdir / "craft_fair_booths.json")
    sched_data = _read_json(sdir / "craft_quota_schedule.json")
    with tempfile.TemporaryDirectory() as tmpdir:
        svc = MarketRankJournalService(db_path=str(Path(tmpdir) / "rank_cli.db"))
        try:
            svc.seed_quota_editions(sched_data["quota_editions"])
            ctx = dict(booths_data["visitor_context"])
            ctx["top_k"] = top_k
            ctx["raining"] = raining
            return svc.rank_itinerary(
                booth_rows=booths_data["booths"],
                context_payload=ctx,
                exposure_rows=booths_data["exposure_history"],
                pad_to_batch=pad_to,
            ).to_dict()
        finally:
            svc.close()


def run_quota_alloc(total_slots: int) -> dict[str, Any]:
    sdir = _sample_dir()
    sched_data = _read_json(sdir / "craft_quota_schedule.json")
    weights = sched_data["quota_editions"][0]["category_weights"]
    return hamilton_apportion(weights, total_slots).to_dict()


# ---------------------------------------------------------------------------
# Night-market crowd-flow replay commands
# ---------------------------------------------------------------------------

def run_flow_gen(out: str | None, records: int, seed: int, chunk_size: int) -> dict[str, Any]:
    target = Path(out) if out else _sample_dir() / "flow_records_10k.jsonl"
    dataset = generate_flow_dataset(
        target, n_records=records, seed=seed, chunk_size=chunk_size
    )
    return {
        "mode": "flow-gen",
        "jsonl_path": str(dataset.jsonl_path),
        "schedule_path": str(dataset.schedule_path),
        "n_records": dataset.n_records,
        "chunk_size": dataset.chunk_size,
        "seed": dataset.seed,
        "withdrawal_seq": dataset.withdrawal_seq,
        "withdrawal_booth": dataset.withdrawal_booth,
        "bytes": dataset.jsonl_path.stat().st_size,
    }


def _build_flow_config(
    source: Path,
    *,
    run_id: str,
    policy_mode: str,
    checkpoint_every: int,
    snapshot_every: int | None,
    memory_limit_mib: float,
) -> ReplayConfig:
    from .flow_replay.flow_data import load_schedule_for_source

    schedule = load_schedule_for_source(source)
    overrides: dict[str, Any] = {
        "run_id": run_id,
        "policy_mode": policy_mode,
        "checkpoint_every_records": checkpoint_every,
        "memory_limit_mib": memory_limit_mib,
    }
    if snapshot_every is not None:
        overrides["snapshot_every_records"] = snapshot_every
    if schedule:
        return ReplayConfig.from_schedule(schedule, **overrides)
    return ReplayConfig(**overrides)


def run_replay_command(
    source: str | None,
    workdir: str | None,
    run_id: str,
    policy_mode: str,
    checkpoint_every: int,
    snapshot_every: int | None,
    memory_limit_mib: float,
    fault_after_seq: int | None,
    json_out: str | None,
) -> tuple[dict[str, Any], int]:
    source_path = Path(source) if source else _default_flow_source()
    work = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="craft-flow-replay-"))
    config = _build_flow_config(
        source_path,
        run_id=run_id,
        policy_mode=policy_mode,
        checkpoint_every=checkpoint_every,
        snapshot_every=snapshot_every,
        memory_limit_mib=memory_limit_mib,
    )
    svc = FlowReplayService(workdir=work, config=config)
    try:
        report = svc.replay_file(source_path, fault_after_seq=fault_after_seq)
        payload = report.to_dict()
        payload["workdir"] = str(work)
        payload["store_diagnostics"] = svc.diagnostics()
        if json_out:
            Path(json_out).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
                encoding="utf-8",
            )
        exit_code = 0 if report.completed else 3
        return payload, exit_code
    finally:
        svc.close()


def run_bench_command(
    records: int,
    seed: int,
    source: str | None,
    workdir: str | None,
    memory_limit_mib: float,
    policy_mode: str,
    checkpoint_every: int,
) -> tuple[dict[str, Any], int]:
    work = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="craft-flow-bench-"))
    payload = run_replay_benchmark(
        work,
        n_records=records,
        seed=seed,
        source_path=source,
        memory_limit_mib=memory_limit_mib,
        policy_mode=policy_mode,
        checkpoint_every=checkpoint_every,
    )
    return payload, 0 if payload.get("memory_ok") else 1


def run_fault_replay_command(
    workdir: str | None,
    records: int,
    seed: int,
    fault_seq: int | None,
    checkpoint_every: int,
) -> tuple[dict[str, Any], int]:
    root = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="craft-fault-replay-"))
    payload = run_fault_replay_scenario(
        root,
        n_records=records,
        seed=seed,
        fault_seq=fault_seq,
        checkpoint_every=checkpoint_every,
    )
    return payload, 0 if payload.get("ok") else 1


def run_fuzz_command(trials: int, seed: int, workdir: str | None) -> tuple[dict[str, Any], int]:
    root = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="craft-fuzz-"))
    payload = run_fuzz_trials(trials=trials, base_seed=seed, workdir=root)
    # Keep CLI output compact: full per-trial detail is still emitted.
    return payload, 0 if payload.get("ok") else 1


def run_flow_ingest_command(
    workdir: str,
    chunk_id: str,
    records_json: str | None,
    records_file: str | None,
    source_id: str,
    run_id: str,
) -> tuple[dict[str, Any], int]:
    if records_file:
        records = _read_json(Path(records_file))
        if isinstance(records, dict):
            records = records.get("records", [])
    elif records_json:
        records = json.loads(records_json)
    else:
        raise SystemExit("flow-ingest requires --records-json or --records-file")
    config = ReplayConfig(run_id=run_id, source_id=source_id)
    svc = FlowReplayService(workdir=workdir, config=config)
    try:
        try:
            receipt = svc.ingest_chunk(records, chunk_id=chunk_id, source_id=source_id)
        except ChunkConflictError as exc:
            return {
                "mode": "flow-ingest",
                "ok": False,
                "error": "CHUNK_CONTENT_MISMATCH",
                "detail": str(exc),
            }, 2
        payload = {
            "mode": "flow-ingest",
            "ok": True,
            "receipt": receipt.to_dict(),
            "journal": svc.journal_entries(limit=20),
            "diagnostics": svc.diagnostics(),
        }
        return payload, 0
    finally:
        svc.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="craft_fair_rank", description="Intangible heritage craft fair reranker CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run standard craft fair ranking and calibration workflow")
    sub.add_parser("degraded", help="Run degraded OOD, CAS conflict, and Hamilton conservation tests")

    p_rank = sub.add_parser("rank", help="Execute craft fair booth reranking")
    p_rank.add_argument("--top-k", type=int, default=6)
    p_rank.add_argument("--raining", action="store_true")
    p_rank.add_argument("--pad-to", type=int, default=None)

    p_quota = sub.add_parser("quota-alloc", help="Run Hamilton largest-remainder slot allocation")
    p_quota.add_argument("--total-slots", type=int, default=7)

    # ---- crowd-flow replay ----
    p_gen = sub.add_parser("flow-gen", help="Generate a deterministic JSONL crowd-flow fixture")
    p_gen.add_argument("--out", default=None, help="Output JSONL path (default: sample_data/flow_records_10k.jsonl)")
    p_gen.add_argument("--records", type=int, default=10_000)
    p_gen.add_argument("--seed", type=int, default=20261209)
    p_gen.add_argument("--chunk-size", type=int, default=100)

    def _add_replay_args(p: argparse.ArgumentParser, *, default_source: bool) -> None:
        if default_source:
            p.add_argument("--source", default=None, help="Flow JSONL path (default: committed 10k fixture)")
        else:
            p.add_argument("--source", required=True, help="Flow JSONL path")
        p.add_argument("--workdir", default=None, help="Durable work directory for SQLite checkpoint DB")
        p.add_argument("--run-id", default="flow-replay")
        p.add_argument("--policy", choices=("adaptive", "fixed"), default="adaptive",
                       help="Checkpoint frequency policy (default: adaptive cost/rework tradeoff)")
        p.add_argument("--checkpoint-every", type=int, default=500,
                       help="Initial/fixed checkpoint interval in records (chunk-aligned)")
        p.add_argument("--snapshot-every", type=int, default=None,
                       help="Periodic guide snapshot cadence in records (default: config 1000)")
        p.add_argument("--memory-limit-mib", type=float, default=64.0)

    p_replay = sub.add_parser("replay", aliases=["run"],
                              help="Stream-replay crowd flow with checkpoint/resume and idempotent chunks")
    _add_replay_args(p_replay, default_source=True)
    p_replay.add_argument("--fault-after-seq", type=int, default=None,
                          help="Simulate a crash after folding this record (before checkpoint commit)")
    p_replay.add_argument("--json-out", default=None, help="Write full JSON report to this path")

    p_bench = sub.add_parser("bench", help="Benchmark 10k replay throughput and newly-added peak memory")
    p_bench.add_argument("--records", type=int, default=10_000)
    p_bench.add_argument("--seed", type=int, default=20261209)
    p_bench.add_argument("--source", default=None)
    p_bench.add_argument("--workdir", default=None)
    p_bench.add_argument("--memory-limit-mib", type=float, default=64.0)
    p_bench.add_argument("--policy", choices=("adaptive", "fixed"), default="adaptive")
    p_bench.add_argument("--checkpoint-every", type=int, default=500)

    p_fault = sub.add_parser("fault-replay", help="Crash/resume equivalence + dedup + late-withdrawal verification")
    p_fault.add_argument("--workdir", default=None)
    p_fault.add_argument("--records", type=int, default=10_000)
    p_fault.add_argument("--seed", type=int, default=20261209)
    p_fault.add_argument("--fault-seq", type=int, default=None)
    p_fault.add_argument("--checkpoint-every", type=int, default=500)

    p_fuzz = sub.add_parser("fuzz", help="Randomized fault/dedup/withdrawal equivalence trials")
    p_fuzz.add_argument("--trials", type=int, default=24)
    p_fuzz.add_argument("--seed", type=int, default=20261209)
    p_fuzz.add_argument("--workdir", default=None)

    p_ingest = sub.add_parser("flow-ingest", help="Ingest one handheld chunk (idempotent resend demo)")
    p_ingest.add_argument("--workdir", required=True)
    p_ingest.add_argument("--chunk-id", required=True)
    p_ingest.add_argument("--records-json", default=None, help="Inline JSON array of records")
    p_ingest.add_argument("--records-file", default=None, help="JSON file with a records array")
    p_ingest.add_argument("--source-id", default="NIGHT-FAIR-FLOW")
    p_ingest.add_argument("--run-id", default="flow-replay")

    args = parser.parse_args(argv)
    db_override = os.environ.get("CRAFT_FAIR_DB_PATH")
    exit_code = 0
    if args.command == "demo":
        payload = run_demo(db_override)
    elif args.command == "degraded":
        payload = run_degraded(db_override)
    elif args.command == "rank":
        payload = run_rank_command(args.top_k, args.raining, args.pad_to)
    elif args.command == "quota-alloc":
        payload = run_quota_alloc(args.total_slots)
    elif args.command == "flow-gen":
        payload = run_flow_gen(args.out, args.records, args.seed, args.chunk_size)
    elif args.command in ("replay", "run"):
        payload, exit_code = run_replay_command(
            args.source, args.workdir, args.run_id, args.policy,
            args.checkpoint_every, args.snapshot_every, args.memory_limit_mib,
            args.fault_after_seq, args.json_out,
        )
    elif args.command == "bench":
        payload, exit_code = run_bench_command(
            args.records, args.seed, args.source, args.workdir,
            args.memory_limit_mib, args.policy, args.checkpoint_every,
        )
    elif args.command == "fault-replay":
        payload, exit_code = run_fault_replay_command(
            args.workdir, args.records, args.seed, args.fault_seq, args.checkpoint_every
        )
    elif args.command == "fuzz":
        payload, exit_code = run_fuzz_command(args.trials, args.seed, args.workdir)
    elif args.command == "flow-ingest":
        payload, exit_code = run_flow_ingest_command(
            args.workdir, args.chunk_id, args.records_json, args.records_file,
            args.source_id, args.run_id,
        )
    else:
        parser.error(f"Unknown command: {args.command}")
        return 2
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
