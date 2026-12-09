"""Standard-library ThreadingHTTPServer JSON API for craft_fair_rank."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .booth_attr_bundler.contracts import BoothProfile, VisitorStrollContext
from .core.fair_state_store import QuotaVersionConflict, load_fair_policy
from .flow_replay import ChunkConflictError, FlowReplayService, ReplayConfig
from .market_rank_journal.service import MarketRankJournalService

CRAFT_ROUTES = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness and WAL store status"},
    {"method": "GET", "path": "/routes", "summary": "Registered craft fair ranking routes"},
    {"method": "GET", "path": "/api/quotas/editions", "summary": "List craft category quota editions"},
    {"method": "GET", "path": "/api/journal/entries", "summary": "Fetch recent ranking invariant journal records"},
    {"method": "POST", "path": "/api/quotas/register", "summary": "Register quota edition with Hamilton conservation"},
    {"method": "POST", "path": "/api/quotas/promote", "summary": "Promote quota edition with CAS version lock"},
    {"method": "POST", "path": "/api/calib/score", "summary": "Temperature-calibrated booth scoring and OOD check"},
    {"method": "POST", "path": "/api/rank", "summary": "Run full craft spacing, urgency, and fatigue reranking"},
    {"method": "POST", "path": "/api/flow/replay", "summary": "Stream-replay crowd-flow records with checkpoint resume"},
    {"method": "POST", "path": "/api/flow/chunks", "summary": "Idempotent handheld chunk ingestion (resend deduplicated)"},
    {"method": "GET", "path": "/api/flow/state", "summary": "Current replay position, countdown vector, calibration score"},
    {"method": "GET", "path": "/api/flow/snapshots", "summary": "Published immutable guide snapshots"},
    {"method": "GET", "path": "/api/flow/journal", "summary": "Flow market journal: chunk, checkpoint policy, snapshot events"},
    {"method": "GET", "path": "/api/flow/diagnostics", "summary": "Flow replay SQLite store diagnostics"},
]


class CraftFairHttpServer(ThreadingHTTPServer):
    """HTTP server holding shared WAL-backed services."""

    def __init__(
        self,
        server_address: tuple[str, int],
        service: MarketRankJournalService,
        default_booths: list[dict[str, Any]],
        default_context: dict[str, Any],
        default_history: list[dict[str, Any]],
        flow_service: FlowReplayService | None = None,
    ) -> None:
        self.service = service
        self.default_booths = default_booths
        self.default_context = default_context
        self.default_history = default_history
        self.flow_service = flow_service
        super().__init__(server_address, CraftFairHandler)


class CraftFairHandler(BaseHTTPRequestHandler):
    """JSON HTTP request handler for craft fair ranking endpoints."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        return

    def _reply(self, status: int, payload: Any) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(encoded)
        self.close_connection = True

    def _read_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        srv: CraftFairHttpServer = self.server  # type: ignore[assignment]
        if path == "/healthz":
            self._reply(HTTPStatus.OK, {"status": "ok", "store": srv.service.store.diagnostics()})
            return
        if path == "/routes":
            self._reply(HTTPStatus.OK, {"routes": CRAFT_ROUTES})
            return
        if path == "/api/quotas/editions":
            editions = [ed.to_dict() for ed in srv.service.quota_registry.list_editions()]
            self._reply(HTTPStatus.OK, {"editions": editions})
            return
        if path == "/api/journal/entries":
            self._reply(HTTPStatus.OK, {"entries": srv.service.list_journal_entries()})
            return
        if path == "/api/flow/diagnostics":
            if srv.flow_service is None:
                self._reply(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "FLOW_REPLAY_UNAVAILABLE"})
                return
            self._reply(HTTPStatus.OK, {"diagnostics": srv.flow_service.diagnostics()})
            return
        if path == "/api/flow/state":
            if srv.flow_service is None:
                self._reply(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "FLOW_REPLAY_UNAVAILABLE"})
                return
            self._reply(
                HTTPStatus.OK,
                {
                    "run_id": srv.flow_service.run_id,
                    "processed_seq": srv.flow_service.state.processed_seq,
                    "record_count": srv.flow_service.state.record_count,
                    "checkpoint_seq": srv.flow_service.state.checkpoint_seq,
                    "checkpoint_no": srv.flow_service.state.checkpoint_no,
                    "watermark_ts": srv.flow_service.state.watermark_ts,
                    "state_digest": srv.flow_service.state.business_digest(),
                    "countdowns": srv.flow_service.countdowns(),
                    "calibration": srv.flow_service.calibration(),
                    "withdrawn_ids": list(srv.flow_service.state.withdrawn_ids()),
                },
            )
            return
        if path == "/api/flow/snapshots":
            if srv.flow_service is None:
                self._reply(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "FLOW_REPLAY_UNAVAILABLE"})
                return
            query = parse_qs(urlparse(self.path).query)
            limit = int(query.get("limit", ["100"])[0])
            snapshots = srv.flow_service.snapshot_list()
            self._reply(HTTPStatus.OK, {"snapshots": snapshots[-limit:] if limit else snapshots})
            return
        if path == "/api/flow/journal":
            if srv.flow_service is None:
                self._reply(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "FLOW_REPLAY_UNAVAILABLE"})
                return
            query = parse_qs(urlparse(self.path).query)
            limit = int(query.get("limit", ["100"])[0])
            self._reply(HTTPStatus.OK, {"entries": srv.flow_service.journal_entries(limit=limit)})
            return
        self._reply(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        srv: CraftFairHttpServer = self.server  # type: ignore[assignment]
        try:
            body = self._read_body()
        except Exception as exc:
            self._reply(HTTPStatus.BAD_REQUEST, {"error": "INVALID_JSON", "detail": str(exc)})
            return

        try:
            if path == "/api/quotas/register":
                saved = srv.service.quota_registry.register_from_dict(
                    body,
                    expected_version=body.get("expected_version"),
                )
                self._reply(HTTPStatus.OK, {"edition": saved.to_dict()})
                return

            if path == "/api/quotas/promote":
                promoted = srv.service.quota_registry.promote_edition(
                    edition_id=str(body["edition_id"]),
                    target_status=str(body["target_status"]),
                    expected_version=int(body["expected_version"]),
                )
                self._reply(HTTPStatus.OK, {"edition": promoted.to_dict()})
                return

            if path == "/api/calib/score":
                booths = [BoothProfile.from_dict(r) for r in body.get("booths", srv.default_booths)]
                ctx = VisitorStrollContext.from_dict(body.get("visitor_context", srv.default_context))
                bundled = srv.service.bundler.bundle_batch(booths, ctx, pad_to=body.get("pad_to_batch"))
                calib = srv.service.calibrator.calibrate_batch(bundled, temperature=body.get("temperature"))
                self._reply(HTTPStatus.OK, calib.to_dict())
                return

            if path == "/api/rank":
                booths = body.get("booths", srv.default_booths)
                ctx = body.get("visitor_context", srv.default_context)
                history = body.get("exposure_history", srv.default_history)
                res = srv.service.rank_itinerary(
                    booth_rows=booths,
                    context_payload=ctx,
                    exposure_rows=history,
                    pad_to_batch=body.get("pad_to_batch"),
                    urgency_scale=float(body.get("urgency_scale", 1.0)),
                    temperature_override=body.get("temperature"),
                    fair_date=body.get("fair_date"),
                )
                self._reply(HTTPStatus.OK, res.to_dict())
                return

            if path == "/api/flow/replay":
                if srv.flow_service is None:
                    self._reply(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "FLOW_REPLAY_UNAVAILABLE"})
                    return
                fault_seq = body.get("fault_after_seq")
                if body.get("source_path"):
                    report = srv.flow_service.replay_file(
                        str(body["source_path"]),
                        fault_after_seq=int(fault_seq) if fault_seq is not None else None,
                    )
                else:
                    records = body.get("records")
                    if not isinstance(records, list):
                        self._reply(HTTPStatus.BAD_REQUEST,
                                    {"error": "BAD_REQUEST", "detail": "provide source_path or records[]"})
                        return
                    report = srv.flow_service.replay_records(
                        records,
                        source_id=str(body.get("source_id", srv.flow_service.source_id)),
                        fault_after_seq=int(fault_seq) if fault_seq is not None else None,
                    )
                self._reply(HTTPStatus.OK, report.to_dict())
                return

            if path == "/api/flow/chunks":
                if srv.flow_service is None:
                    self._reply(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "FLOW_REPLAY_UNAVAILABLE"})
                    return
                receipt = srv.flow_service.ingest_chunk(
                    body["records"],
                    chunk_id=str(body["chunk_id"]),
                    source_id=body.get("source_id"),
                    chunk_digest=body.get("chunk_digest"),
                )
                self._reply(HTTPStatus.OK, {"receipt": receipt.to_dict()})
                return

            self._reply(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})
        except ChunkConflictError as exc:
            self._reply(HTTPStatus.CONFLICT, {"error": "CHUNK_CONTENT_MISMATCH", "detail": str(exc)})
        except QuotaVersionConflict as exc:
            self._reply(HTTPStatus.CONFLICT, {"error": "STALE_QUOTA_VERSION", "detail": str(exc)})
        except (KeyError, ValueError, FileNotFoundError) as exc:
            self._reply(HTTPStatus.BAD_REQUEST, {"error": "BAD_REQUEST", "detail": str(exc)})


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 18412,
    db_path: str | None = None,
    seed_samples: bool = True,
    flow_workdir: str | Path | None = None,
) -> CraftFairHttpServer:
    root = Path(__file__).resolve().parents[2]
    sdir = root / "sample_data"
    booths_data = json.loads((sdir / "craft_fair_booths.json").read_text(encoding="utf-8"))
    sched_data = json.loads((sdir / "craft_quota_schedule.json").read_text(encoding="utf-8"))
    policy = load_fair_policy(root / "configs" / "fair_policy.json")
    resolved_db = db_path or os.environ.get("CRAFT_FAIR_DB_PATH") or str(Path(tempfile.gettempdir()) / "craft_fair_rank.db")
    service = MarketRankJournalService(db_path=resolved_db, policy=policy)
    if seed_samples:
        service.seed_quota_editions(sched_data["quota_editions"])
    resolved_flow_workdir = Path(flow_workdir) if flow_workdir else Path(resolved_db).parent / "flow_replay"
    flow_config = ReplayConfig(
        run_id=os.environ.get("CRAFT_FLOW_RUN_ID", "flow-replay"),
        source_id=os.environ.get("CRAFT_FLOW_SOURCE_ID", "NIGHT-FAIR-FLOW"),
        expected_records=int(os.environ.get("CRAFT_FLOW_EXPECTED_RECORDS", "10000")),
    )
    flow_service = FlowReplayService(workdir=resolved_flow_workdir, config=flow_config)
    return CraftFairHttpServer(
        (host, port),
        service=service,
        default_booths=booths_data["booths"],
        default_context=booths_data["visitor_context"],
        default_history=booths_data["exposure_history"],
        flow_service=flow_service,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="craft_fair_rank HTTP API server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "18412")))
    parser.add_argument("--db-path", default=None)
    args = parser.parse_args(argv)
    server = create_http_server(host=args.host, port=args.port, db_path=args.db_path)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.service.close()
        if server.flow_service is not None:
            server.flow_service.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
