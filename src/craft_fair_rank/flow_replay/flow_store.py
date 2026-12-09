"""SQLite WAL persistence for flow replay.

Four durable facts live here:

* ``flow_chunks``  — idempotent chunk ledger keyed by ``source_id::chunk_id``
  with a content digest and a resend counter (the handheld redelivery trail).
* ``flow_checkpoints`` — one row per run holding the full serialised fold
  state and the committed sequence position.
* ``flow_journal`` — the market journal: exactly one ``CHUNK_RECORDED`` row
  per chunk key (partial unique index), plus checkpoint/policy/snapshot/
  withdrawal/completion events.
* ``flow_snapshots`` — append-only published guide snapshots; SQL triggers
  reject any UPDATE or DELETE so already-published guides stay frozen.

A separate ``flow_resend_log`` table records duplicate observations as
telemetry without adding business journal rows.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .contracts import JOURNAL_CHUNK_RECORDED


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


_DDL = (
    """
    CREATE TABLE IF NOT EXISTS flow_chunks (
        chunk_key TEXT PRIMARY KEY,
        run_id TEXT NOT NULL,
        source_id TEXT NOT NULL,
        chunk_id TEXT NOT NULL,
        chunk_digest TEXT NOT NULL,
        record_count INTEGER NOT NULL,
        first_seq INTEGER NOT NULL,
        last_seq INTEGER NOT NULL,
        status TEXT NOT NULL DEFAULT 'COMMITTED',
        resend_count INTEGER NOT NULL DEFAULT 0,
        committed_at TEXT NOT NULL,
        UNIQUE (source_id, chunk_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS flow_checkpoints (
        run_id TEXT PRIMARY KEY,
        source_id TEXT NOT NULL,
        last_seq INTEGER NOT NULL,
        record_count INTEGER NOT NULL,
        last_chunk_key TEXT,
        watermark_ts REAL NOT NULL,
        checkpoint_no INTEGER NOT NULL,
        state_json TEXT NOT NULL,
        last_reason TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS flow_journal (
        journal_id TEXT PRIMARY KEY,
        run_id TEXT NOT NULL,
        event_type TEXT NOT NULL,
        seq INTEGER NOT NULL,
        chunk_key TEXT,
        payload_json TEXT NOT NULL,
        payload_digest TEXT NOT NULL,
        logged_at TEXT NOT NULL
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_flow_journal_run_seq
        ON flow_journal (run_id, seq);
    """,
    # The market journal records each handheld chunk exactly once.
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_flow_chunk_recorded_once
        ON flow_journal (run_id, chunk_key)
        WHERE event_type = 'CHUNK_RECORDED';
    """,
    """
    CREATE TABLE IF NOT EXISTS flow_snapshots (
        snapshot_id TEXT PRIMARY KEY,
        run_id TEXT NOT NULL,
        version INTEGER NOT NULL,
        published_seq INTEGER NOT NULL,
        reason TEXT NOT NULL,
        as_of_ts REAL NOT NULL,
        state_digest TEXT NOT NULL,
        snapshot_json TEXT NOT NULL,
        snapshot_digest TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE (run_id, version)
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_flow_snapshots_run_version
        ON flow_snapshots (run_id, version);
    """,
    """
    CREATE TABLE IF NOT EXISTS flow_resend_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        chunk_key TEXT NOT NULL,
        resend_no INTEGER NOT NULL,
        observed_at TEXT NOT NULL
    );
    """,
    # Immutability enforcement for already-published guide snapshots.
    """
    CREATE TRIGGER IF NOT EXISTS trg_flow_snapshot_no_update
        BEFORE UPDATE ON flow_snapshots
        BEGIN
            SELECT RAISE(ABORT, 'FLOW_SNAPSHOT_IMMUTABLE');
        END;
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_flow_snapshot_no_delete
        BEFORE DELETE ON flow_snapshots
        BEGIN
            SELECT RAISE(ABORT, 'FLOW_SNAPSHOT_IMMUTABLE');
        END;
    """,
)


class FlowReplayStore:
    """Thread-safe SQLite WAL repository for the flow replay subsystem."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path), check_same_thread=False, timeout=15.0, isolation_level=None
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._closed = False
        with self.transaction() as conn:
            for ddl in _DDL:
                conn.execute(ddl)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._closed:
                raise RuntimeError("FlowReplayStore is closed")
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                yield self._conn
                if self._conn.in_transaction:
                    self._conn.execute("COMMIT;")
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise

    @contextmanager
    def readonly(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._closed:
                raise RuntimeError("FlowReplayStore is closed")
            yield self._conn

    # ------------------------------------------------------------- chunks
    def find_chunk(self, chunk_key_value: str) -> sqlite3.Row | None:
        with self.readonly() as conn:
            return conn.execute(
                "SELECT * FROM flow_chunks WHERE chunk_key = ?", (chunk_key_value,)
            ).fetchone()

    def record_resend(self, chunk_key_value: str) -> int:
        """Increment the resend counter and append telemetry; return new count."""
        ts = now_iso()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT resend_count FROM flow_chunks WHERE chunk_key = ?",
                (chunk_key_value,),
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown chunk_key={chunk_key_value}")
            new_count = int(row["resend_count"]) + 1
            conn.execute(
                "UPDATE flow_chunks SET resend_count = ? WHERE chunk_key = ?",
                (new_count, chunk_key_value),
            )
            conn.execute(
                "INSERT INTO flow_resend_log (chunk_key, resend_no, observed_at) VALUES (?, ?, ?)",
                (chunk_key_value, new_count, ts),
            )
        return new_count

    def count_chunk_journal_rows(self, run_id: str, chunk_key_value: str) -> int:
        with self.readonly() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM flow_journal "
                "WHERE run_id = ? AND chunk_key = ? AND event_type = ?",
                (run_id, chunk_key_value, JOURNAL_CHUNK_RECORDED),
            ).fetchone()
        return int(row["c"]) if row else 0

    # --------------------------------------------------------- checkpoints
    def load_checkpoint(self, run_id: str) -> dict[str, Any] | None:
        with self.readonly() as conn:
            row = conn.execute(
                "SELECT * FROM flow_checkpoints WHERE run_id = ?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        return {
            "run_id": str(row["run_id"]),
            "source_id": str(row["source_id"]),
            "last_seq": int(row["last_seq"]),
            "record_count": int(row["record_count"]),
            "last_chunk_key": row["last_chunk_key"],
            "watermark_ts": float(row["watermark_ts"]),
            "checkpoint_no": int(row["checkpoint_no"]),
            "last_reason": str(row["last_reason"]),
            "updated_at": str(row["updated_at"]),
            "state": json.loads(str(row["state_json"])),
        }

    # ------------------------------------------------------------- journal
    def list_journal(self, run_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        sql = (
            "SELECT journal_id, run_id, event_type, seq, chunk_key, "
            "payload_json, payload_digest, logged_at FROM flow_journal"
        )
        params: list[Any] = []
        if run_id is not None:
            sql += " WHERE run_id = ?"
            params.append(run_id)
        sql += " ORDER BY rowid DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with self.readonly() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            {
                "journal_id": str(r["journal_id"]),
                "run_id": str(r["run_id"]),
                "event_type": str(r["event_type"]),
                "seq": int(r["seq"]),
                "chunk_key": r["chunk_key"],
                "payload": json.loads(str(r["payload_json"])),
                "payload_digest": str(r["payload_digest"]),
                "logged_at": str(r["logged_at"]),
            }
            for r in rows
        ]

    def count_journal_events(self, run_id: str, event_type: str) -> int:
        with self.readonly() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM flow_journal WHERE run_id = ? AND event_type = ?",
                (run_id, event_type),
            ).fetchone()
        return int(row["c"]) if row else 0

    def latest_journal_event(self, run_id: str, event_type: str) -> dict[str, Any] | None:
        with self.readonly() as conn:
            row = conn.execute(
                "SELECT journal_id, run_id, event_type, seq, chunk_key, "
                "payload_json, payload_digest, logged_at "
                "FROM flow_journal WHERE run_id = ? AND event_type = ? "
                "ORDER BY rowid DESC LIMIT 1",
                (run_id, event_type),
            ).fetchone()
        if row is None:
            return None
        return {
            "journal_id": str(row["journal_id"]),
            "run_id": str(row["run_id"]),
            "event_type": str(row["event_type"]),
            "seq": int(row["seq"]),
            "chunk_key": row["chunk_key"],
            "payload": json.loads(str(row["payload_json"])),
            "payload_digest": str(row["payload_digest"]),
            "logged_at": str(row["logged_at"]),
        }

    # ----------------------------------------------------------- snapshots
    def list_snapshots(self, run_id: str) -> list[dict[str, Any]]:
        with self.readonly() as conn:
            rows = conn.execute(
                "SELECT snapshot_id, run_id, version, published_seq, reason, as_of_ts, "
                "state_digest, snapshot_json, snapshot_digest, created_at "
                "FROM flow_snapshots WHERE run_id = ? ORDER BY version ASC",
                (run_id,),
            ).fetchall()
        return [self._snapshot_row_to_dict(r) for r in rows]

    def get_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        with self.readonly() as conn:
            row = conn.execute(
                "SELECT * FROM flow_snapshots WHERE snapshot_id = ?", (snapshot_id,)
            ).fetchone()
        return self._snapshot_row_to_dict(row) if row is not None else None

    def snapshot_digest_by_seq(self, run_id: str, published_seq: int) -> str | None:
        with self.readonly() as conn:
            row = conn.execute(
                "SELECT snapshot_digest FROM flow_snapshots WHERE run_id = ? AND published_seq = ?",
                (run_id, int(published_seq)),
            ).fetchone()
        return str(row["snapshot_digest"]) if row else None

    @staticmethod
    def _snapshot_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "snapshot_id": str(row["snapshot_id"]),
            "run_id": str(row["run_id"]),
            "version": int(row["version"]),
            "published_seq": int(row["published_seq"]),
            "reason": str(row["reason"]),
            "as_of_ts": float(row["as_of_ts"]),
            "state_digest": str(row["state_digest"]),
            "snapshot": json.loads(str(row["snapshot_json"])),
            "snapshot_digest": str(row["snapshot_digest"]),
            "created_at": str(row["created_at"]),
        }

    def diagnostics(self) -> dict[str, Any]:
        with self.readonly() as conn:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()
            chunks = conn.execute("SELECT COUNT(*) AS c FROM flow_chunks;").fetchone()
            cp = conn.execute("SELECT COUNT(*) AS c FROM flow_checkpoints;").fetchone()
            jr = conn.execute("SELECT COUNT(*) AS c FROM flow_journal;").fetchone()
            sn = conn.execute("SELECT COUNT(*) AS c FROM flow_snapshots;").fetchone()
            rs = conn.execute("SELECT COUNT(*) AS c FROM flow_resend_log;").fetchone()
        return {
            "db_path": str(self.db_path),
            "journal_mode": mode[0] if mode else "unknown",
            "chunks": int(chunks["c"]) if chunks else 0,
            "checkpoints": int(cp["c"]) if cp else 0,
            "journal_entries": int(jr["c"]) if jr else 0,
            "snapshots": int(sn["c"]) if sn else 0,
            "resend_observations": int(rs["c"]) if rs else 0,
        }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except sqlite3.Error:
                pass
            try:
                self._conn.close()
            except sqlite3.Error:
                pass


# ---------------------------------------------------------------------------
# Atomic progress commit (chunk ledger + checkpoint + journal + snapshots).
# ---------------------------------------------------------------------------

def commit_progress(
    store: FlowReplayStore,
    *,
    run_id: str,
    source_id: str,
    state_json: dict[str, Any],
    state_digest: str,
    checkpoint_no: int,
    reason: str,
    chunk_metas: list[dict[str, Any]],
    journal_events: list[dict[str, Any]],
    snapshots: list[dict[str, Any]],
) -> None:
    """Atomically persist one replay progress window.

    All rows commit together: a crash before this transaction leaves the
    previous checkpoint and ledger intact, so the window is simply replayed.
    Journal event ids are deterministic and snapshot ids are deterministic;
    ``INSERT OR IGNORE`` plus the unique indexes make retries safe.
    """
    ts = now_iso()
    state = state_json
    with store.transaction() as conn:
        # 1) Chunk ledger rows for chunks folded in this window.
        for meta in chunk_metas:
            conn.execute(
                """
                INSERT INTO flow_chunks (
                    chunk_key, run_id, source_id, chunk_id, chunk_digest,
                    record_count, first_seq, last_seq, status, resend_count, committed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'COMMITTED', 0, ?)
                ON CONFLICT(chunk_key) DO NOTHING
                """,
                (
                    meta["chunk_key"],
                    run_id,
                    source_id,
                    meta["chunk_id"],
                    meta["chunk_digest"],
                    int(meta["record_count"]),
                    int(meta["first_seq"]),
                    int(meta["last_seq"]),
                    ts,
                ),
            )

        # 2) Latest checkpoint (single row per run).
        conn.execute(
            """
            INSERT INTO flow_checkpoints (
                run_id, source_id, last_seq, record_count, last_chunk_key,
                watermark_ts, checkpoint_no, state_json, last_reason, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                source_id=excluded.source_id,
                last_seq=excluded.last_seq,
                record_count=excluded.record_count,
                last_chunk_key=excluded.last_chunk_key,
                watermark_ts=excluded.watermark_ts,
                checkpoint_no=excluded.checkpoint_no,
                state_json=excluded.state_json,
                last_reason=excluded.last_reason,
                updated_at=excluded.updated_at
            """,
            (
                run_id,
                source_id,
                int(state.get("processed_seq", 0)),
                int(state.get("record_count", 0)),
                state.get("last_chunk_key"),
                float(state.get("watermark_ts", 0.0) or 0.0),
                int(checkpoint_no),
                json.dumps(state, sort_keys=True, ensure_ascii=False, separators=(",", ":")),
                reason,
                ts,
            ),
        )

        # 3) Market journal events (deterministic ids; unique chunk guard).
        for event in journal_events:
            payload = event["payload"]
            payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            conn.execute(
                """
                INSERT OR IGNORE INTO flow_journal (
                    journal_id, run_id, event_type, seq, chunk_key,
                    payload_json, payload_digest, logged_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event["journal_id"],
                    run_id,
                    event["event_type"],
                    int(event["seq"]),
                    event.get("chunk_key"),
                    payload_json,
                    event["payload_digest"],
                    ts,
                ),
            )

        # 4) Immutable guide snapshots.
        for snap in snapshots:
            snap_json = json.dumps(snap["snapshot"], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            conn.execute(
                """
                INSERT OR IGNORE INTO flow_snapshots (
                    snapshot_id, run_id, version, published_seq, reason, as_of_ts,
                    state_digest, snapshot_json, snapshot_digest, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snap["snapshot_id"],
                    run_id,
                    int(snap["version"]),
                    int(snap["published_seq"]),
                    snap["reason"],
                    float(snap["as_of_ts"]),
                    snap["state_digest"],
                    snap_json,
                    snap["snapshot_digest"],
                    ts,
                ),
            )
