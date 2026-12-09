"""Deterministic synthetic night-market flow dataset generation and streaming IO.

The generator emits a JSONL file of ``n_records`` flow/lifecycle records grouped
into fixed-size handheld chunks (``chunk_id=CHK-0000..``), plus a
``*.schedule.json`` sidecar carrying the per-booth closing timetable and the
scenario metadata (including the late withdrawal position).

Everything is seeded (``random.Random(seed)``) so the 10k-record fixture is
reproducible and the fault-replay verification can compare two runs exactly.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from .contracts import (
    EVENT_FLOW,
    EVENT_WITHDRAW,
    chunk_key,
)

# Twelve booths: the eight sample booths plus four extra night-market stalls.
DEFAULT_BOOTH_CATALOG: tuple[dict[str, Any], ...] = (
    {"booth_id": "BTH-CER-01", "booth_name": "龙泉青瓷拉坯工坊", "craft_category": "ceramic",
     "zone_code": "EAST-KILN", "walk_minutes": 4.0, "heritage_tier": "national",
     "indoor_shelter": True, "close_offset_min": 0.0,
     "logits": [2.8, 0.4, -0.9]},
    {"booth_id": "BTH-CER-02", "booth_name": "建盏曜变手绘摊", "craft_category": "ceramic",
     "zone_code": "EAST-KILN", "walk_minutes": 6.0, "heritage_tier": "provincial",
     "indoor_shelter": True, "close_offset_min": 15.0,
     "logits": [2.5, 0.5, -0.7]},
    {"booth_id": "BTH-LAC-03", "booth_name": "福州大漆脱胎器皿", "craft_category": "lacquer",
     "zone_code": "SOUTH-HALL", "walk_minutes": 5.0, "heritage_tier": "national",
     "indoor_shelter": True, "close_offset_min": 30.0,
     "logits": [2.3, 0.6, -0.8]},
    {"booth_id": "BTH-DYE-04", "booth_name": "大理白族扎染布艺", "craft_category": "tie_dye",
     "zone_code": "WEST-LANE", "walk_minutes": 7.0, "heritage_tier": "provincial",
     "indoor_shelter": False, "close_offset_min": 20.0,
     "logits": [2.1, 0.4, -0.6]},
    {"booth_id": "BTH-CUT-05", "booth_name": "蔚县阴刻点彩剪纸", "craft_category": "paper_cut",
     "zone_code": "NORTH-COURTYARD", "walk_minutes": 3.0, "heritage_tier": "national",
     "indoor_shelter": True, "close_offset_min": 21.0,
     "logits": [1.9, 0.3, -0.5]},
    {"booth_id": "BTH-BAM-06", "booth_name": "道明竹编茶器快闪", "craft_category": "bamboo_weave",
     "zone_code": "WEST-LANE", "walk_minutes": 8.0, "heritage_tier": "municipal",
     "indoor_shelter": False, "close_offset_min": 0.0,
     "logits": [1.8, 0.2, -0.4]},
    {"booth_id": "BTH-PUP-07", "booth_name": "华县皮影雕刻戏台", "craft_category": "shadow_puppet",
     "zone_code": "SOUTH-HALL", "walk_minutes": 9.0, "heritage_tier": "national",
     "indoor_shelter": True, "close_offset_min": 10.0,
     "logits": [1.6, 0.3, -0.3]},
    {"booth_id": "BTH-WOD-08", "booth_name": "桃花坞木版年画印坊", "craft_category": "woodblock",
     "zone_code": "NORTH-COURTYARD", "walk_minutes": 12.0, "heritage_tier": "provincial",
     "indoor_shelter": True, "close_offset_min": 25.0,
     "logits": [2.7, 0.6, -0.8]},
    {"booth_id": "BTH-TEA-09", "booth_name": "武夷岩茶茶席体验", "craft_category": "tea_art",
     "zone_code": "EAST-KILN", "walk_minutes": 5.0, "heritage_tier": "provincial",
     "indoor_shelter": True, "close_offset_min": 5.0,
     "logits": [2.2, 0.2, -0.5]},
    {"booth_id": "BTH-INC-10", "booth_name": "泉州香道制香工坊", "craft_category": "incense",
     "zone_code": "SOUTH-HALL", "walk_minutes": 6.0, "heritage_tier": "municipal",
     "indoor_shelter": True, "close_offset_min": 40.0,
     "logits": [1.7, 0.5, -0.2]},
    {"booth_id": "BTH-POR-11", "booth_name": "德化白瓷塑烧摊", "craft_category": "ceramic",
     "zone_code": "EAST-KILN", "walk_minutes": 4.0, "heritage_tier": "national",
     "indoor_shelter": True, "close_offset_min": 12.0,
     "logits": [2.6, 0.1, -0.7]},
    {"booth_id": "BTH-SIL-12", "booth_name": "苗族银饰锻制铺", "craft_category": "silverwork",
     "zone_code": "WEST-LANE", "walk_minutes": 10.0, "heritage_tier": "national",
     "indoor_shelter": False, "close_offset_min": 35.0,
     "logits": [2.4, 0.3, -0.9]},
)

FAIR_OPEN_ISO = "2026-12-09T19:00:00+08:00"
FAIR_CLOSE_ISO = "2026-12-09T22:00:00+08:00"


@dataclass(frozen=True)
class GeneratedDataset:
    jsonl_path: Path
    schedule_path: Path
    n_records: int
    chunk_size: int
    seed: int
    withdrawal_seq: int
    withdrawal_booth: str
    fair_open_ts: float
    fair_close_ts: float

    def schedule(self) -> dict[str, Any]:
        return json.loads(self.schedule_path.read_text(encoding="utf-8"))


def _iso_to_epoch(text: str) -> float:
    from .contracts import parse_event_ts

    return parse_event_ts(text)


def generate_flow_dataset(
    out_path: str | Path,
    *,
    n_records: int = 10_000,
    seed: int = 20261209,
    chunk_size: int = 100,
    withdrawal_seq: int | None = 6201,
    withdrawal_booth: str = "BTH-CUT-05",
    fair_close_iso: str = FAIR_CLOSE_ISO,
    fair_open_iso: str = FAIR_OPEN_ISO,
    booth_catalog: Sequence[dict[str, Any]] = DEFAULT_BOOTH_CATALOG,
) -> GeneratedDataset:
    """Write a deterministic JSONL flow dataset and its schedule sidecar."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    schedule_path = out.with_name(out.name + ".schedule.json")

    rng = random.Random(seed)
    open_ts = _iso_to_epoch(fair_open_iso)
    close_ts = _iso_to_epoch(fair_close_iso)
    span_seconds = max(1.0, close_ts - open_ts)
    catalog = list(booth_catalog)
    booth_ids = [b["booth_id"] for b in catalog]
    base_logits = {b["booth_id"]: list(b.get("logits", [0.0, 0.0, 0.0])) for b in catalog}

    # Withdrawal position must be a valid global seq and not the first record.
    w_seq = withdrawal_seq if withdrawal_seq is not None else None
    if w_seq is not None:
        w_seq = max(2, min(int(w_seq), n_records - 1))
        if withdrawal_booth not in booth_ids:
            withdrawal_booth = booth_ids[0]

    chunk_size = max(1, int(chunk_size))
    tmp_path = out.with_suffix(out.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        for seq in range(1, n_records + 1):
            chunk_index = (seq - 1) // chunk_size
            chunk_id = f"CHK-{chunk_index:04d}"
            # Event time spreads evenly across the evening with tiny deterministic
            # jitter (rounded to ms so values stay stable).
            base_ts = open_ts + (seq - 1) * (span_seconds / max(1, n_records - 1))
            ts = round(base_ts + rng.uniform(-2.0, 2.0), 3)

            if w_seq is not None and seq == w_seq:
                record = {
                    "record_id": f"F-{seq:08d}",
                    "seq": seq,
                    "chunk_id": chunk_id,
                    "ts": ts,
                    "booth_id": withdrawal_booth,
                    "visitor_id": "",
                    "event_type": EVENT_WITHDRAW,
                    "flow_delta": 0,
                    "logits": [],
                    "label": -1,
                    "note": "late-arriving booth withdrawal (撤展)",
                }
            else:
                # Guarantee every booth appears in the first len(catalog) records
                # so early snapshots already carry the full countdown vector.
                if seq <= len(catalog):
                    booth = catalog[seq - 1]
                else:
                    booth = catalog[rng.randrange(len(catalog))]
                bid = booth["booth_id"]
                logits = [round(v + rng.uniform(-0.18, 0.18), 4) for v in base_logits[bid]]
                top_idx = max(range(len(logits)), key=lambda i: logits[i])
                if rng.random() < 0.85:
                    label = top_idx
                else:
                    label = rng.randrange(len(logits))
                flow_delta = rng.choices((1, 2, 3), weights=(70, 22, 8), k=1)[0]
                visitor_id = f"VIS-{1000 + (seq % 240):04d}"
                record = {
                    "record_id": f"F-{seq:08d}",
                    "seq": seq,
                    "chunk_id": chunk_id,
                    "ts": ts,
                    "booth_id": bid,
                    "visitor_id": visitor_id,
                    "event_type": EVENT_FLOW,
                    "flow_delta": int(flow_delta),
                    "logits": logits,
                    "label": int(label),
                }
            fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp_path.replace(out)

    schedule = {
        "schedule_version": "flow-schedule-2026.12-v1",
        "seed": seed,
        "n_records": n_records,
        "chunk_size": chunk_size,
        "fair_open_iso": fair_open_iso,
        "fair_close_iso": fair_close_iso,
        "fair_open_ts": open_ts,
        "fair_close_ts": close_ts,
        "withdrawal": (
            {"seq": w_seq, "booth_id": withdrawal_booth, "event_type": EVENT_WITHDRAW}
            if w_seq is not None
            else None
        ),
        "booths": [
            {
                "booth_id": b["booth_id"],
                "booth_name": b.get("booth_name", ""),
                "craft_category": b.get("craft_category", "unknown"),
                "zone_code": b.get("zone_code", ""),
                "walk_minutes": float(b.get("walk_minutes", 5.0)),
                "heritage_tier": b.get("heritage_tier", "municipal"),
                "indoor_shelter": bool(b.get("indoor_shelter", False)),
                "close_offset_min": float(b.get("close_offset_min", 0.0)),
                "closing_ts": round(close_ts - float(b.get("close_offset_min", 0.0)) * 60.0, 3),
            }
            for b in catalog
        ],
    }
    schedule_path.write_text(
        json.dumps(schedule, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )

    return GeneratedDataset(
        jsonl_path=out,
        schedule_path=schedule_path,
        n_records=n_records,
        chunk_size=chunk_size,
        seed=seed,
        withdrawal_seq=w_seq if w_seq is not None else -1,
        withdrawal_booth=withdrawal_booth,
        fair_open_ts=open_ts,
        fair_close_ts=close_ts,
    )


# ---------------------------------------------------------------------------
# Streaming JSONL reading and chunk grouping.
# ---------------------------------------------------------------------------

def iter_jsonl_records(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield parsed JSON objects line by line without loading the whole file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


@dataclass(frozen=True)
class ChunkInput:
    """A group of raw records sharing one handheld chunk identity."""

    chunk_id: str
    records: list[dict[str, Any]]
    first_seq: int
    last_seq: int

    @property
    def key(self) -> str:
        return chunk_key("", self.chunk_id)  # source prefix applied by service


def group_records_into_chunks(
    records: Iterable[dict[str, Any]],
    chunk_size: int = 100,
    *,
    synthesize_prefix: str = "FILE-CHK",
) -> Iterator[ChunkInput]:
    """Group a flat record stream into chunks.

    Records carrying an explicit ``chunk_id`` are grouped by contiguous runs
    of that id (the generator emits contiguous chunks).  Records without a
    chunk id are windows of ``chunk_size`` with synthesized ids.
    """
    size = max(1, int(chunk_size))
    current_id: str | None = None
    buffer: list[dict[str, Any]] = []
    synth_index = 0

    def flush() -> ChunkInput | None:
        nonlocal buffer, current_id, synth_index
        if not buffer:
            return None
        seqs = [int(r.get("seq", 0) or 0) for r in buffer]
        cid = current_id or f"{synthesize_prefix}-{synth_index:04d}"
        if current_id is None:
            synth_index += 1
        chunk = ChunkInput(
            chunk_id=cid,
            records=buffer,
            first_seq=min(seqs) if seqs else 0,
            last_seq=max(seqs) if seqs else 0,
        )
        buffer = []
        current_id = None
        return chunk

    for raw in records:
        cid = str(raw.get("chunk_id") or "").strip() or None
        if cid is None:
            if len(buffer) >= size:
                chunk = flush()
                if chunk is not None:
                    yield chunk
            buffer.append(raw)
            continue
        if current_id is None:
            current_id = cid
        elif cid != current_id:
            chunk = flush()
            if chunk is not None:
                yield chunk
            current_id = cid
        buffer.append(raw)
    chunk = flush()
    if chunk is not None:
        yield chunk


def read_chunk_records(path: str | Path, chunk_id: str) -> list[dict[str, Any]]:
    """Stream-scan a JSONL file and return the raw records of one chunk."""
    found: list[dict[str, Any]] = []
    for raw in iter_jsonl_records(path):
        if str(raw.get("chunk_id", "")) == chunk_id:
            found.append(raw)
    return found


def load_schedule_for_source(source_path: str | Path) -> dict[str, Any] | None:
    """Load the ``<source>.schedule.json`` sidecar if present."""
    path = Path(source_path)
    sidecar = path.with_name(path.name + ".schedule.json")
    if sidecar.is_file():
        return json.loads(sidecar.read_text(encoding="utf-8"))
    alt = path.with_suffix(".schedule.json")
    if alt.is_file():
        return json.loads(alt.read_text(encoding="utf-8"))
    return None
