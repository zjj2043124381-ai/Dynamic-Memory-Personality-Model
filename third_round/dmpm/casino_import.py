"""Observation-only CaSiNo importer and grouped holdout manifest builder.

The public CaSiNo archive has no reliable event timestamps.  This module therefore
creates dialogue-level observational records only.  It never labels a row as
``paired_future`` and keeps the deal outcome outside the prefix feature payload.
"""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Any, Iterable


EXPECTED_SHA256 = "71448281f192ffcecfa05877e0aecb0b2f7c68db763b8cf8dc5f9d1010ece387"
EXPECTED_COUNTS = {"dialogs": 1030, "speakers": 846, "utterances": 14297}
_EVENT_RE = re.compile(r"[-_\s]+")


def _event(text: str) -> str:
    return _EVENT_RE.sub("-", str(text).strip().lower())


def _read_json(zf: zipfile.ZipFile, suffix: str) -> Any:
    names = [n for n in zf.namelist() if n.endswith(suffix)]
    if len(names) != 1:
        raise ValueError(f"expected one {suffix}, found {len(names)}")
    return json.loads(zf.read(names[0]))


def _grouped_split(dialogue_ids: Iterable[int], seed: int, holdout_fraction: float) -> dict[int, str]:
    ids = sorted({int(x) for x in dialogue_ids})
    if not ids or not 0.0 < holdout_fraction < 1.0:
        raise ValueError("need non-empty IDs and holdout_fraction in (0,1)")
    keyed = sorted((hashlib.sha256(f"{seed}/{i}".encode()).hexdigest(), i) for i in ids)
    holdout_n = max(1, min(len(ids) - 1, round(len(ids) * holdout_fraction)))
    holdout = {i for _, i in keyed[:holdout_n]}
    return {i: ("holdout" if i in holdout else "train") for i in ids}


def import_archive(path: str | Path, *, seed: int = 20261231,
                   holdout_fraction: float = 0.20,
                   expected_sha256: str | None = EXPECTED_SHA256,
                   expected_counts: dict[str, int] | None = EXPECTED_COUNTS) -> dict[str, Any]:
    """Import a fixed CaSiNo archive into a leakage-safe observed manifest.

    The returned records contain only prefix metadata in ``features``.  Outcome
    and participant attributes are labels or audit metadata and are not included
    in features.  Records use ``label_status=observed`` and
    ``paired_future_status=BLOCKED`` because the release has null timestamps.
    """
    archive = Path(path)
    raw = archive.read_bytes()
    archive_hash = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and archive_hash != expected_sha256:
        raise ValueError(f"archive sha256 mismatch: {archive_hash}")
    with zipfile.ZipFile(archive) as zf:
        conversations = _read_json(zf, "conversations.json")
        speakers = _read_json(zf, "speakers.json")
        utterance_names = [n for n in zf.namelist() if n.endswith("utterances.jsonl")]
        if len(utterance_names) != 1:
            raise ValueError("expected one utterances.jsonl")
        utterances = [json.loads(line) for line in zf.read(utterance_names[0]).splitlines() if line]
    counts = {"dialogs": len(conversations), "speakers": len(speakers), "utterances": len(utterances)}
    if expected_counts is not None and counts != expected_counts:
        raise ValueError(f"unexpected archive dimensions: {counts}")
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in utterances:
        groups.setdefault(str(row["conversation_id"]), []).append(row)
    records: list[dict[str, Any]] = []
    for conversation_id, rows in sorted(groups.items(), key=lambda kv: int(kv[1][0].get("meta", {}).get("dialogue_id", 0))):
        decision_index = next((i for i, row in enumerate(rows) if _event(row.get("text", "")) == "submit-deal"), None)
        if decision_index is None or decision_index + 1 >= len(rows):
            continue
        offer = rows[decision_index]
        response = rows[decision_index + 1]
        outcome = (response.get("meta") or {}).get("data")
        if outcome not in {"accept_deal", "reject_deal", "walk_away"}:
            continue
        dialogue_id = int((rows[0].get("meta") or {}).get("dialogue_id"))
        history = rows[:decision_index]
        history_ids = [str(x.get("id")) for x in history]
        speakers_seen = sorted({str(x.get("speaker")) for x in history if x.get("speaker") is not None})
        # Prefix-only feature packet.  No outcome, personality, demographics or
        # post-decision fields are copied here.
        feature_packet = {
            "dialogue_id": dialogue_id,
            "conversation_id": conversation_id,
            "history_event_ids": history_ids,
            "history_turn_count": len(history),
            "available_at": None,
            "decision_ts": None,
        }
        records.append({
            "decision_id": f"casino:{dialogue_id}:first-deal",
            "dialogue_id": dialogue_id,
            "person_ids": speakers_seen,
            "event_root": f"casino:{dialogue_id}",
            "features": feature_packet,
            "label": {"outcome": outcome, "label_status": "observed"},
            "paired_future_status": "BLOCKED",
            "provenance": {"archive_sha256": archive_hash, "source": "CaSiNo public archive"},
        })
    split = _grouped_split((r["dialogue_id"] for r in records), seed, holdout_fraction)
    for row in records:
        row["split"] = split[row["dialogue_id"]]
    split_payload = [(r["dialogue_id"], r["split"]) for r in records]
    split_hash = hashlib.sha256(json.dumps(split_payload, separators=(",", ":")).encode()).hexdigest()
    manifest = {
        "schema": "dmpm.casino.observed.v1",
        "source": {"archive": str(archive), "sha256": archive_hash, "license": "CC BY 4.0"},
        "counts": counts | {"analyzable_dialogues": len(records)},
        "design": {
            "unit": "dialogue",
            "split": "grouped_dialogue_hash",
            "seed": int(seed),
            "holdout_fraction": float(holdout_fraction),
            "train_dialogues": sum(r["split"] == "train" for r in records),
            "holdout_dialogues": sum(r["split"] == "holdout" for r in records),
            "split_hash": split_hash,
            "timestamps_available": False,
            "paired_future_status": "BLOCKED",
            "identity_status": "PARTIAL",
            "withdrawal_status": "PARTIAL/BLOCKED",
        },
        "records": records,
        "status": "PARTIAL",
        "limitations": [
            "observational dialogue-level proxy",
            "no reliable event timestamps or prospective intervention",
            "no paired_future labels",
            "speaker IDs are archive-local pseudonyms",
        ],
    }
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest: dict[str, Any]) -> None:
    if manifest.get("schema") != "dmpm.casino.observed.v1":
        raise ValueError("unknown manifest schema")
    if manifest.get("status") not in {"PASS", "PARTIAL", "BLOCKED"}:
        raise ValueError("invalid status")
    if manifest.get("design", {}).get("paired_future_status") != "BLOCKED":
        raise ValueError("CaSiNo import cannot claim paired_future")
    seen: set[str] = set()
    for row in manifest.get("records", []):
        rid = row.get("decision_id")
        if not rid or rid in seen:
            raise ValueError("duplicate or missing decision_id")
        seen.add(rid)
        if row.get("label", {}).get("label_status") != "observed":
            raise ValueError("unexpected label status")
        if row.get("paired_future_status") != "BLOCKED":
            raise ValueError("record paired_future must stay BLOCKED")
        if "outcome" in row.get("features", {}):
            raise ValueError("outcome leaked into features")
    design = manifest["design"]
    if design["train_dialogues"] + design["holdout_dialogues"] != len(manifest.get("records", [])):
        raise ValueError("split counts do not match records")


def write_manifest(manifest: dict[str, Any], destination: str | Path) -> str:
    validate_manifest(manifest)
    dest = Path(destination)
    dest.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return hashlib.sha256(dest.read_bytes()).hexdigest()

