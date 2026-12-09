"""Tests for the night-market crowd-flow replay subsystem.

Covers the six scenario guarantees:
  1. streaming 10k replay with checkpoint/resume (no full restart);
  2. newly-added peak memory <= 64 MiB;
  3. resume reproduces the full-run countdown vector and calibration score;
  4. handheld chunk resend is idempotent (market journal records once);
  5. late withdrawal changes subsequent judgment/guide while published
     snapshots stay immutable;
  6. adaptive checkpoint tradeoff is chosen and logged.
Plus CLI and HTTP facade smoke/contract tests.
"""

from __future__ import annotations

import contextlib
import io
import json
import sqlite3
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from craft_fair_rank.cli import main as cli_main
from craft_fair_rank.flow_replay import (
    ChunkConflictError,
    FlowReplayService,
    ReplayConfig,
    chunk_key,
    generate_flow_dataset,
    read_chunk_records,
    run_fault_replay_scenario,
    run_replay_benchmark,
)
from craft_fair_rank.flow_replay.contracts import canonical_json_digest
from craft_fair_rank.server import create_http_server

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"
FIXTURE_10K = SAMPLE_DIR / "flow_records_10k.jsonl"


class FlowReplayUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.dataset = generate_flow_dataset(
            self.root / "flow_small.jsonl",
            n_records=400,
            seed=20261209,
            chunk_size=50,
            withdrawal_seq=220,
            withdrawal_booth="BTH-CUT-05",
        )
        self.schedule = self.dataset.schedule()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _config(self, run_id: str, **overrides) -> ReplayConfig:
        params = dict(
            run_id=run_id,
            policy_mode="fixed",
            checkpoint_every_records=100,
            snapshot_every_records=100,
        )
        params.update(overrides)
        return ReplayConfig.from_schedule(self.schedule, **params)

    def test_generator_is_deterministic_with_expected_shape(self) -> None:
        other = self.root / "flow_again.jsonl"
        ds2 = generate_flow_dataset(
            other, n_records=400, seed=20261209, chunk_size=50, withdrawal_seq=220
        )
        self.assertEqual(
            Path(self.dataset.jsonl_path).read_bytes(), other.read_bytes()
        )
        lines = Path(self.dataset.jsonl_path).read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 400)
        records = [json.loads(line) for line in lines]
        self.assertEqual(records[0]["seq"], 1)
        self.assertEqual(records[-1]["seq"], 400)
        self.assertEqual(len({r["chunk_id"] for r in records}), 8)
        wd = [r for r in records if r["event_type"] == "WITHDRAW"]
        self.assertEqual(len(wd), 1)
        self.assertEqual(wd[0]["seq"], 220)
        self.assertEqual(wd[0]["booth_id"], "BTH-CUT-05")
        schedule = self.dataset.schedule()
        self.assertEqual(len(schedule["booths"]), 12)
        self.assertIn("fair_close_ts", schedule)
        # The committed 10k fixture ships with the repository.
        self.assertTrue(FIXTURE_10K.is_file())
        with FIXTURE_10K.open(encoding="utf-8") as fh:
            self.assertEqual(sum(1 for _ in fh), 10_000)

    def test_full_run_is_deterministic_across_independent_databases(self) -> None:
        svc_a = FlowReplayService(workdir=self.root / "full_a", config=self._config("RUN-A"))
        rep_a = svc_a.replay_file(self.dataset.jsonl_path)
        svc_b = FlowReplayService(workdir=self.root / "full_b", config=self._config("RUN-B"))
        rep_b = svc_b.replay_file(self.dataset.jsonl_path)
        try:
            self.assertTrue(rep_a.completed)
            self.assertEqual(rep_a.record_count, 400)
            self.assertEqual(rep_a.chunks_committed, 8)
            self.assertEqual(
                canonical_json_digest(rep_a.countdowns),
                canonical_json_digest(rep_b.countdowns),
            )
            self.assertEqual(
                canonical_json_digest(rep_a.calibration),
                canonical_json_digest(rep_b.calibration),
            )
            self.assertEqual(svc_a.state.business_digest(), svc_b.state.business_digest())
            cal = rep_a.calibration
            self.assertGreaterEqual(cal["calibration_score"], 0.0)
            self.assertLessEqual(cal["calibration_score"], 1.0)
            # Exactly one non-calibration record: the withdrawal event.
            self.assertEqual(cal["samples"], 399)
            self.assertEqual(len(rep_a.countdowns), 12)
            self.assertEqual(
                rep_a.countdowns["BTH-CUT-05"]["status"], "WITHDRAWN"
            )
            self.assertIsNone(rep_a.countdowns["BTH-CUT-05"]["closing_in_min"])
        finally:
            svc_a.close()
            svc_b.close()

    def test_crash_resume_matches_full_run_at_multiple_fault_points(self) -> None:
        for fault_seq in (51, 137, 260, 399):
            with self.subTest(fault_seq=fault_seq):
                scenario_root = self.root / f"scenario-{fault_seq}"
                result = run_fault_replay_scenario(
                    workdir=scenario_root,
                    n_records=400,
                    seed=20261209,
                    chunk_size=50,
                    checkpoint_every=100,
                    fault_seq=fault_seq,
                    withdrawal_seq=220,
                )
                self.assertTrue(
                    result["ok"],
                    msg=f"fault_seq={fault_seq} failed checks: "
                    f"{ {k: v for k, v in result['checks'].items() if v is not True} }",
                )
                fixed = result["phases"][0]
                self.assertTrue(fixed["crash"]["interrupted"])
                self.assertIsNotNone(fixed["crash"]["checkpoint_seq_at_interrupt"])
                # Resume reached the end with identical business outputs.
                self.assertTrue(fixed["equivalence"]["countdown_exact_match"])
                self.assertTrue(fixed["equivalence"]["calibration_exact_match"])
                self.assertTrue(fixed["equivalence"]["state_digest_match"])
                self.assertTrue(fixed["equivalence"]["snapshot_fingerprints_match"])
                self.assertEqual(
                    fixed["equivalence"]["max_countdown_abs_delta"], 0.0
                )

    def test_service_level_crash_then_resume_continues_from_checkpoint(self) -> None:
        # Clean reference.
        ref = FlowReplayService(workdir=self.root / "ref", config=self._config("REF"))
        ref_report = ref.replay_file(self.dataset.jsonl_path)
        ref_digest = ref.state.business_digest()
        ref.close()

        # Crash run: fault inside the second chunk/window.
        crash = FlowReplayService(workdir=self.root / "crash", config=self._config("CRASH"))
        interrupted = crash.replay_file(self.dataset.jsonl_path, fault_after_seq=137)
        self.assertTrue(interrupted.interrupted)
        self.assertEqual(interrupted.fault_seq, 137)
        durable_cp = interrupted.checkpoint_seq_at_interrupt
        self.assertLess(durable_cp, 137)
        crash.close()

        # A brand-new service over the same workdir behaves like a restart.
        resumed = FlowReplayService(workdir=self.root / "crash", config=self._config("CRASH"))
        self.assertEqual(resumed.state.checkpoint_seq, durable_cp)
        self.assertLess(resumed.state.processed_seq, 137)
        done = resumed.replay_file(self.dataset.jsonl_path)
        try:
            self.assertTrue(done.completed)
            self.assertEqual(done.record_count, 400)
            self.assertEqual(resumed.state.business_digest(), ref_digest)
            self.assertEqual(
                canonical_json_digest(resumed.countdowns()),
                canonical_json_digest(ref_report.countdowns),
            )
            self.assertEqual(
                canonical_json_digest(resumed.calibration()),
                canonical_json_digest(ref_report.calibration),
            )
        finally:
            resumed.close()

    def test_handheld_chunk_resend_is_idempotent_and_journaled_once(self) -> None:
        svc = FlowReplayService(workdir=self.root / "ingest", config=self._config("INGEST"))
        chunk = [
            {
                "record_id": "H-1", "seq": 1, "chunk_id": "HAND-CHK-1",
                "ts": "2026-12-09T20:00:00+08:00", "booth_id": "BTH-CER-01",
                "event_type": "FLOW", "flow_delta": 1,
                "logits": [2.8, 0.4, -0.9], "label": 0,
            },
            {
                "record_id": "H-2", "seq": 2, "chunk_id": "HAND-CHK-1",
                "ts": "2026-12-09T20:01:00+08:00", "booth_id": "BTH-CER-01",
                "event_type": "FLOW", "flow_delta": 2,
                "logits": [2.7, 0.5, -0.8], "label": 0,
            },
        ]
        try:
            r1 = svc.ingest_chunk(chunk, chunk_id="HAND-CHK-1", source_id="HAND-UNIT")
            self.assertFalse(r1.duplicate)
            self.assertEqual(r1.record_count, 2)
            self.assertTrue(r1.journal_event_id)
            digest_after_first = svc.state.digest()

            r2 = svc.ingest_chunk(chunk, chunk_id="HAND-CHK-1", source_id="HAND-UNIT")
            r3 = svc.ingest_chunk(chunk, chunk_id="HAND-CHK-1", source_id="HAND-UNIT")
            self.assertTrue(r2.duplicate and r3.duplicate)
            self.assertEqual(r2.resend_count, 1)
            self.assertEqual(r3.resend_count, 2)
            self.assertIsNone(r2.journal_event_id)
            self.assertEqual(svc.state.digest(), digest_after_first)

            key = chunk_key("HAND-UNIT", "HAND-CHK-1")
            self.assertEqual(svc.store.count_chunk_journal_rows("INGEST", key), 1)
            self.assertEqual(svc.store.diagnostics()["chunks"], 1)
            self.assertEqual(svc.store.diagnostics()["resend_observations"], 2)

            # Same chunk id with different content is a conflict, not a merge.
            tampered = [dict(chunk[0], flow_delta=99), chunk[1]]
            with self.assertRaises(ChunkConflictError):
                svc.ingest_chunk(tampered, chunk_id="HAND-CHK-1", source_id="HAND-UNIT")
            self.assertEqual(svc.store.count_chunk_journal_rows("INGEST", key), 1)
        finally:
            svc.close()

    def test_resending_a_file_chunk_after_replay_is_deduplicated(self) -> None:
        svc = FlowReplayService(workdir=self.root / "file-ingest", config=self._config("FILE-ING"))
        try:
            report = svc.replay_file(self.dataset.jsonl_path)
            self.assertTrue(report.completed)
            records = read_chunk_records(self.dataset.jsonl_path, "CHK-0003")
            self.assertEqual(len(records), 50)
            receipt = svc.ingest_chunk(records, chunk_id="CHK-0003", source_id="NIGHT-FAIR-FLOW")
            self.assertTrue(receipt.duplicate)
            self.assertEqual(receipt.resend_count, 1)
            key = chunk_key("NIGHT-FAIR-FLOW", "CHK-0003")
            self.assertEqual(svc.store.count_chunk_journal_rows("FILE-ING", key), 1)
        finally:
            svc.close()

    def test_late_withdrawal_changes_guide_but_old_snapshot_is_frozen(self) -> None:
        svc = FlowReplayService(workdir=self.root / "snap", config=self._config("SNAP"))
        try:
            report = svc.replay_file(self.dataset.jsonl_path)
            self.assertTrue(report.completed)
            snapshots = svc.snapshot_list()
            pre = max(
                (s for s in snapshots if s["published_seq"] < 220),
                key=lambda s: s["published_seq"],
            )
            post = next(s for s in snapshots if s["published_seq"] == 220)

            # Before the late withdrawal the剪纸 booth was still open.
            self.assertEqual(pre["countdowns"]["BTH-CUT-05"]["status"], "OPEN")
            self.assertEqual(pre["reason"], "PERIODIC")
            # The withdrawal snapshot flips verdict and removes the booth from
            # the guide ordering.
            self.assertEqual(post["reason"], "WITHDRAWAL")
            self.assertEqual(post["countdowns"]["BTH-CUT-05"]["status"], "WITHDRAWN")
            self.assertIsNone(post["countdowns"]["BTH-CUT-05"]["closing_in_min"])
            self.assertIn("BTH-CUT-05", post["withdrawn_ids"])
            self.assertNotIn("BTH-CUT-05", post["guide_order"])
            # The old snapshot content is unchanged after the event.
            old_row = svc.store.get_snapshot(pre["snapshot_id"])
            self.assertEqual(old_row["snapshot_digest"], pre["snapshot_digest"])

            # Storage-level immutability triggers reject UPDATE/DELETE.
            with self.assertRaises(sqlite3.IntegrityError):
                with svc.store.transaction() as conn:
                    conn.execute(
                        "UPDATE flow_snapshots SET reason='TAMPERED' WHERE snapshot_id=?",
                        (pre["snapshot_id"],),
                    )
            with self.assertRaises(sqlite3.IntegrityError):
                with svc.store.transaction() as conn:
                    conn.execute(
                        "DELETE FROM flow_snapshots WHERE snapshot_id=?",
                        (pre["snapshot_id"],),
                    )
            after = svc.store.get_snapshot(pre["snapshot_id"])
            self.assertEqual(after["snapshot_digest"], pre["snapshot_digest"])
            self.assertEqual(after["snapshot"]["reason"], "PERIODIC")

            # Versions are monotonic and ids deterministic.
            versions = [s["version"] for s in snapshots]
            self.assertEqual(versions, sorted(versions))
            self.assertTrue(all(s["snapshot_id"].startswith("SNAP-SNAP-") for s in snapshots))
        finally:
            svc.close()

    def test_adaptive_policy_records_tradeoff_decision_in_journal(self) -> None:
        cfg = self._config(
            "POLICY",
            policy_mode="adaptive",
            checkpoint_every_records=100,
            min_interval_records=50,
            max_interval_records=400,
            max_rework_records=400,
        )
        svc = FlowReplayService(workdir=self.root / "policy", config=cfg)
        try:
            report = svc.replay_file(self.dataset.jsonl_path)
            self.assertTrue(report.completed)
            decisions = report.policy_decisions
            self.assertGreaterEqual(len(decisions), 1)
            for decision in decisions:
                self.assertEqual(decision["mode"], "adaptive")
                self.assertTrue(decision["rationale"])
                candidates = decision["candidate_scores"]
                self.assertTrue(candidates)
                for candidate in candidates:
                    self.assertIn("checkpoint_overhead_ms", candidate)
                    self.assertIn("rework_cost_ms", candidate)
                    self.assertIn("total_ms", candidate)
                interval = decision["interval_records"]
                self.assertGreaterEqual(interval, 50)
                self.assertLessEqual(interval, 400)
                self.assertEqual(interval % 50, 0)  # chunk-aligned (chunk_size=50)

            journal = svc.journal_entries(limit=200)
            policy_events = [e for e in journal if e["event_type"] == "CHECKPOINT_POLICY"]
            self.assertGreaterEqual(len(policy_events), 1)
            # The market journal also carries chunk + completion events.
            types = {e["event_type"] for e in journal}
            self.assertIn("CHUNK_RECORDED", types)
            self.assertIn("CHECKPOINT_COMMITTED", types)
            self.assertIn("REPLAY_COMPLETED", types)
        finally:
            svc.close()

    def test_memory_peak_for_10k_replay_is_under_64_mib(self) -> None:
        result = run_replay_benchmark(
            self.root / "bench",
            n_records=10_000,
            source_path=FIXTURE_10K,
            memory_limit_mib=64.0,
        )
        self.assertTrue(result["completed"])
        self.assertEqual(result["record_count"], 10_000)
        self.assertTrue(result["memory_ok"], msg=json.dumps({
            "peak_mib": result["tracemalloc_peak_mib"],
            "limit_mib": result["memory_limit_mib"],
            "rss_mib": result["process_max_rss_mib"],
        }))
        self.assertLess(result["tracemalloc_peak_mib"], 64.0)
        # Engineering margin: the streaming design stays far below the cap.
        self.assertLess(result["tracemalloc_peak_mib"], 16.0)
        self.assertEqual(result["calibration"]["samples"], 9_999)


class FlowReplayCliTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run_cli(self, argv: list[str]) -> tuple[int, dict]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(argv)
        return code, json.loads(buf.getvalue())

    def test_cli_replay_committed_fixture(self) -> None:
        code, payload = self._run_cli([
            "replay", "--source", str(FIXTURE_10K),
            "--workdir", str(self.root / "cli-replay"),
            "--run-id", "CLI-TEST", "--policy", "fixed",
            "--checkpoint-every", "500",
        ])
        self.assertEqual(code, 0)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["record_count"], 10_000)
        self.assertEqual(payload["chunks_committed"], 100)
        self.assertEqual(payload["countdowns"]["BTH-CUT-05"]["status"], "WITHDRAWN")
        self.assertGreaterEqual(len(payload["policy_decisions"]), 1)

    def test_cli_fault_replay_verification_passes(self) -> None:
        code, payload = self._run_cli([
            "fault-replay", "--workdir", str(self.root / "fault"),
            "--records", "400", "--seed", "11", "--checkpoint-every", "100",
        ])
        self.assertEqual(code, 0, msg=json.dumps(payload.get("checks", {}), ensure_ascii=False))
        self.assertTrue(payload["ok"])
        for key, value in payload["checks"].items():
            self.assertTrue(value, msg=f"check {key} failed")

    def test_cli_fuzz_small_trial_count(self) -> None:
        code, payload = self._run_cli([
            "fuzz", "--trials", "2", "--seed", "99",
            "--workdir", str(self.root / "fuzz"),
        ])
        self.assertEqual(code, 0, msg=json.dumps(payload.get("results", []), ensure_ascii=False)[:2000])
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["passed"], 2)


class FlowReplayHttpTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.server = create_http_server(
            host="127.0.0.1", port=0,
            db_path=str(self.root / "http_rank.db"),
            flow_workdir=str(self.root / "flow_http"),
            seed_samples=False,
        )
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.service.close()
        if self.server.flow_service is not None:
            self.server.flow_service.close()
        self.server.server_close()
        self.thread.join(timeout=3.0)
        self.tmp.cleanup()

    def _call(self, method: str, path: str, body: dict | None = None):
        url = f"http://127.0.0.1:{self.port}{path}"
        raw = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(url, data=raw, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_flow_routes_registered(self) -> None:
        status, routes = self._call("GET", "/routes")
        self.assertEqual(status, 200)
        paths = {r["path"] for r in routes["routes"]}
        for path in (
            "/api/flow/replay", "/api/flow/chunks", "/api/flow/state",
            "/api/flow/snapshots", "/api/flow/journal", "/api/flow/diagnostics",
        ):
            self.assertIn(path, paths)

    def test_http_chunk_idempotency_and_withdrawal_snapshot(self) -> None:
        chunk = {
            "source_id": "HTTP-FLOW",
            "chunk_id": "HAND-HTTP-1",
            "records": [
                {"record_id": "H1", "seq": 1, "chunk_id": "HAND-HTTP-1",
                 "ts": "2026-12-09T20:00:00+08:00", "booth_id": "BTH-CER-01",
                 "event_type": "FLOW", "flow_delta": 1,
                 "logits": [2.8, 0.4, -0.9], "label": 0},
                {"record_id": "H2", "seq": 2, "chunk_id": "HAND-HTTP-1",
                 "ts": "2026-12-09T20:01:00+08:00", "booth_id": "BTH-CER-01",
                 "event_type": "FLOW", "flow_delta": 1,
                 "logits": [2.6, 0.5, -0.8], "label": 0},
                {"record_id": "H3", "seq": 3, "chunk_id": "HAND-HTTP-1",
                 "ts": "2026-12-09T20:05:00+08:00", "booth_id": "BTH-CUT-05",
                 "event_type": "WITHDRAW", "flow_delta": 0},
            ],
        }
        st, first = self._call("POST", "/api/flow/chunks", chunk)
        self.assertEqual(st, 200, msg=first)
        self.assertFalse(first["receipt"]["duplicate"])

        st, second = self._call("POST", "/api/flow/chunks", chunk)
        self.assertEqual(st, 200, msg=second)
        self.assertTrue(second["receipt"]["duplicate"])
        self.assertEqual(second["receipt"]["resend_count"], 1)

        st, state = self._call("GET", "/api/flow/state")
        self.assertEqual(st, 200)
        self.assertIn("BTH-CUT-05", state["withdrawn_ids"])
        self.assertEqual(state["countdowns"]["BTH-CUT-05"]["status"], "WITHDRAWN")

        st, snaps = self._call("GET", "/api/flow/snapshots")
        self.assertEqual(st, 200)
        withdrawal_snaps = [s for s in snaps["snapshots"] if s["reason"] == "WITHDRAWAL"]
        self.assertEqual(len(withdrawal_snaps), 1)
        self.assertNotIn("BTH-CUT-05", withdrawal_snaps[0]["guide_order"])

        st, journal = self._call("GET", "/api/flow/journal?limit=50")
        self.assertEqual(st, 200)
        recorded = [
            e for e in journal["entries"]
            if e["event_type"] == "CHUNK_RECORDED"
            and e["chunk_key"] == "HTTP-FLOW::HAND-HTTP-1"
        ]
        self.assertEqual(len(recorded), 1)

        # Tampered resend yields 409 CHUNK_CONTENT_MISMATCH.
        bad = json.loads(json.dumps(chunk))
        bad["records"][0]["flow_delta"] = 999
        st, conflict = self._call("POST", "/api/flow/chunks", bad)
        self.assertEqual(st, 409)
        self.assertEqual(conflict["error"], "CHUNK_CONTENT_MISMATCH")


if __name__ == "__main__":
    unittest.main()
