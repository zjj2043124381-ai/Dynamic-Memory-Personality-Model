"""Independent, leakage-safe replay of the public CaSiNo archive.

The archive is observational and does not contain a prospective time axis.  This
script therefore builds one record per dialogue's *first submitted deal*.  Only
the dialogue prefix is placed in ``features``.  The response is kept as an
observed label, while every prospective/``paired_future`` claim is explicitly
blocked.

The implementation intentionally uses only the Python standard library and
does not import the project's CaSiNo parser.  That makes the replay a useful
independent check of the canonical manifest.  No network access or download is
performed by this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Any, Iterable


EXPECTED_SHA256 = "71448281f192ffcecfa05877e0aecb0b2f7c68db763b8cf8dc5f9d1010ece387"
EXPECTED_COUNTS = {"dialogs": 1030, "speakers": 846, "utterances": 14297}
OUTCOMES = {"accept_deal", "reject_deal", "walk_away"}
_EVENT_RE = re.compile(r"[-_\s]+")


def event_name(text: Any) -> str:
    """Normalize a CaSiNo event marker without using post-decision fields."""

    return _EVENT_RE.sub("-", str(text).strip().lower())


def _read_unique_json(zf: zipfile.ZipFile, suffix: str) -> Any:
    names = [name for name in zf.namelist() if name.endswith(suffix)]
    if len(names) != 1:
        raise ValueError(f"expected exactly one {suffix}, found {len(names)}")
    return json.loads(zf.read(names[0]))


def _read_archive(archive: Path) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], str]:
    raw = archive.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    with zipfile.ZipFile(archive) as zf:
        conversations = _read_unique_json(zf, "conversations.json")
        speakers = _read_unique_json(zf, "speakers.json")
        names = [name for name in zf.namelist() if name.endswith("utterances.jsonl")]
        if len(names) != 1:
            raise ValueError(f"expected exactly one utterances.jsonl, found {len(names)}")
        utterances = [
            json.loads(line)
            for line in zf.read(names[0]).splitlines()
            if line.strip()
        ]
    if not isinstance(conversations, dict) or not isinstance(speakers, dict):
        raise ValueError("conversations.json and speakers.json must be objects")
    return conversations, speakers, utterances, digest


def grouped_split(dialogue_ids: Iterable[int], seed: int, holdout_fraction: float) -> dict[int, str]:
    """Assign each dialogue to one deterministic holdout group.

    A dialogue is the atomic group.  Hash ordering avoids dependence on archive
    row order, and the lower/upper guards ensure both partitions remain
    non-empty for a valid sample.
    """

    ids = sorted({int(value) for value in dialogue_ids})
    if len(ids) < 2 or not 0.0 < float(holdout_fraction) < 1.0:
        raise ValueError("need at least two dialogue IDs and holdout_fraction in (0,1)")
    ranked = sorted(
        (hashlib.sha256(f"{int(seed)}/{dialogue_id}".encode("ascii")).hexdigest(), dialogue_id)
        for dialogue_id in ids
    )
    count = max(1, min(len(ids) - 1, int(round(len(ids) * float(holdout_fraction)))))
    holdout = {dialogue_id for _, dialogue_id in ranked[:count]}
    return {dialogue_id: ("holdout" if dialogue_id in holdout else "train") for dialogue_id in ids}


def _dialogue_id(row: dict[str, Any]) -> int:
    try:
        return int((row.get("meta") or {}).get("dialogue_id"))
    except (TypeError, ValueError) as exc:
        raise ValueError("utterance has no integer meta.dialogue_id") from exc


def _build_records(
    conversations: dict[str, Any], utterances: list[dict[str, Any]], archive_hash: str,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build prefix-only records and retain private rows for leak checks."""

    by_conversation: dict[str, list[dict[str, Any]]] = {}
    for row in utterances:
        if not isinstance(row, dict):
            raise ValueError("utterance rows must be objects")
        cid = str(row.get("conversation_id"))
        by_conversation.setdefault(cid, []).append(row)

    records: list[dict[str, Any]] = []
    audit_rows: dict[str, dict[str, Any]] = {}
    for cid, rows in sorted(
        by_conversation.items(), key=lambda pair: (_dialogue_id(pair[1][0]), pair[0])
    ):
        if cid not in conversations:
            raise ValueError(f"utterance conversation {cid!r} missing from conversations.json")
        markers = [index for index, row in enumerate(rows) if event_name(row.get("text", "")) == "submit-deal"]
        if not markers:
            continue
        decision_index = markers[0]
        if decision_index + 1 >= len(rows):
            continue
        response = rows[decision_index + 1]
        outcome = (response.get("meta") or {}).get("data")
        if outcome not in OUTCOMES:
            continue
        dialogue_id = _dialogue_id(rows[0])
        # A conversation must have one stable dialogue id.  Mixing IDs would
        # make a grouped split ambiguous, so fail closed.
        if any(_dialogue_id(row) != dialogue_id for row in rows):
            raise ValueError(f"conversation {cid!r} mixes dialogue IDs")
        history = rows[:decision_index]
        history_ids = [str(row.get("id")) for row in history]
        if any(value in {"None", ""} for value in history_ids):
            raise ValueError(f"conversation {cid!r} has an utterance without id")
        people = sorted({str(row.get("speaker")) for row in history if row.get("speaker") is not None})
        # Prefix metadata only.  The response, outcome, participant traits and
        # any post-decision IDs stay outside the feature packet.
        features = {
            "dialogue_id": dialogue_id,
            "conversation_id": cid,
            "history_event_ids": history_ids,
            "history_turn_count": len(history),
            "available_at": None,
            "decision_ts": None,
        }
        decision_id = f"casino:{dialogue_id}:first-deal"
        records.append({
            "decision_id": decision_id,
            "dialogue_id": dialogue_id,
            "person_ids": people,
            "event_root": f"casino:{dialogue_id}",
            "features": features,
            "label": {"outcome": outcome, "label_status": "observed"},
            "paired_future_status": "BLOCKED",
            "provenance": {"archive_sha256": archive_hash, "source": "CaSiNo public archive"},
        })
        audit_rows[decision_id] = {
            "prefix_ids": set(history_ids),
            "future_ids": {str(row.get("id")) for row in rows[decision_index:]},
            "dialogue_id": dialogue_id,
            "conversation_id": cid,
        }
    return records, audit_rows


def _check_prefix_leakage(records: list[dict[str, Any]], audit_rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    failures: list[str] = []
    for record in records:
        decision_id = record["decision_id"]
        features = record.get("features", {})
        if "outcome" in features or "label" in features or "response" in features:
            failures.append(f"{decision_id}: label key in features")
        audit = audit_rows.get(decision_id)
        if audit is None:
            failures.append(f"{decision_id}: missing private audit row")
            continue
        observed_ids = set(features.get("history_event_ids", []))
        if not observed_ids <= audit["prefix_ids"]:
            failures.append(f"{decision_id}: feature IDs outside prefix")
        if observed_ids & audit["future_ids"]:
            failures.append(f"{decision_id}: post-decision ID in prefix")
        if features.get("decision_ts") is not None or features.get("available_at") is not None:
            failures.append(f"{decision_id}: fabricated timestamp")
        if record.get("paired_future_status") != "BLOCKED":
            failures.append(f"{decision_id}: paired_future was not blocked")
    return {"status": "PASS" if not failures else "BLOCKED", "failures": failures,
            "records_checked": len(records)}


def _check_grouped_holdout(records: list[dict[str, Any]], split: dict[int, str]) -> dict[str, Any]:
    by_dialogue: dict[int, set[str]] = {}
    for row in records:
        by_dialogue.setdefault(int(row["dialogue_id"]), set()).add(str(row.get("split")))
    split_failures = [dialogue_id for dialogue_id, values in by_dialogue.items() if len(values) != 1]
    unknown = sorted({value for values in by_dialogue.values() for value in values} - {"train", "holdout"})
    expected = {int(row["dialogue_id"]): split[int(row["dialogue_id"])] for row in records}
    mismatch = sorted(dialogue_id for dialogue_id, value in expected.items()
                      if by_dialogue.get(dialogue_id) != {value})
    train = sum(row.get("split") == "train" for row in records)
    holdout = sum(row.get("split") == "holdout" for row in records)
    failures = split_failures + mismatch + unknown
    return {
        "status": "PASS" if not failures else "BLOCKED",
        "failures": failures,
        "train_dialogues": train,
        "holdout_dialogues": holdout,
        "group_count": len(by_dialogue),
        "groups_with_multiple_splits": len(split_failures),
    }


def replay(
    archive: str | Path,
    *, seed: int = 20261231,
    holdout_fraction: float = 0.20,
    expected_sha256: str | None = EXPECTED_SHA256,
    expected_counts: dict[str, int] | None = EXPECTED_COUNTS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Replay an archive and return ``(manifest, checks)``."""

    path = Path(archive)
    conversations, speakers, utterances, digest = _read_archive(path)
    counts = {"dialogs": len(conversations), "speakers": len(speakers), "utterances": len(utterances)}
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"archive sha256 mismatch: {digest}")
    if expected_counts is not None and counts != expected_counts:
        raise ValueError(f"unexpected archive dimensions: {counts}")
    records, audit_rows = _build_records(conversations, utterances, digest)
    split = grouped_split((record["dialogue_id"] for record in records), seed, holdout_fraction)
    for record in records:
        record["split"] = split[int(record["dialogue_id"])]
    split_payload = [(record["dialogue_id"], record["split"]) for record in records]
    split_hash = hashlib.sha256(json.dumps(split_payload, separators=(",", ":")).encode()).hexdigest()
    manifest: dict[str, Any] = {
        "schema": "dmpm.casino.observed.v1",
        "source": {"archive": str(path), "sha256": digest, "license": "CC BY 4.0"},
        "counts": counts | {"analyzable_dialogues": len(records)},
        "design": {
            "unit": "dialogue",
            "split": "grouped_dialogue_hash",
            "seed": int(seed),
            "holdout_fraction": float(holdout_fraction),
            "train_dialogues": sum(record["split"] == "train" for record in records),
            "holdout_dialogues": sum(record["split"] == "holdout" for record in records),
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
    leakage = _check_prefix_leakage(records, audit_rows)
    grouped = _check_grouped_holdout(records, split)
    checks = {
        "archive_hash": {"status": "PASS" if expected_sha256 is None or digest == expected_sha256 else "BLOCKED",
                         "sha256": digest},
        "dimensions": {"status": "PASS" if expected_counts is None or counts == expected_counts else "BLOCKED",
                       "counts": counts},
        "prefix_leakage": leakage,
        "grouped_holdout": grouped,
        "paired_future": {"status": "BLOCKED", "reason": "archive has null timestamps and no prospective future block"},
        "overall": "PARTIAL",
    }
    return manifest, checks


def validate_manifest(manifest: dict[str, Any]) -> None:
    if manifest.get("schema") != "dmpm.casino.observed.v1":
        raise ValueError("unknown manifest schema")
    if manifest.get("status") not in {"PASS", "PARTIAL", "BLOCKED"}:
        raise ValueError("invalid status")
    design = manifest.get("design", {})
    if design.get("paired_future_status") != "BLOCKED":
        raise ValueError("paired_future must remain BLOCKED")
    seen: set[str] = set()
    groups: dict[int, str] = {}
    for row in manifest.get("records", []):
        decision_id = row.get("decision_id")
        if not decision_id or decision_id in seen:
            raise ValueError("duplicate or missing decision_id")
        seen.add(decision_id)
        if row.get("label", {}).get("label_status") != "observed":
            raise ValueError("unexpected label status")
        if row.get("paired_future_status") != "BLOCKED":
            raise ValueError("record paired_future must remain BLOCKED")
        if "outcome" in row.get("features", {}):
            raise ValueError("outcome leaked into features")
        dialogue_id = int(row["dialogue_id"])
        previous = groups.setdefault(dialogue_id, str(row.get("split")))
        if previous != row.get("split"):
            raise ValueError("dialogue group split across partitions")
    if design.get("train_dialogues", 0) + design.get("holdout_dialogues", 0) != len(groups):
        raise ValueError("split counts do not match dialogue groups")


def _write_json(value: Any, destination: Path) -> str:
    destination.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return hashlib.sha256(destination.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path(r"inputs/casino-corpus.zip"))
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--holdout-fraction", type=float, default=0.20)
    parser.add_argument("--reference", type=Path, default=None,
                        help="optional canonical manifest for an independent comparison")
    args = parser.parse_args(argv)
    manifest, checks = replay(args.archive, seed=args.seed, holdout_fraction=args.holdout_fraction)
    validate_manifest(manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_hash = _write_json(manifest, args.output_dir / "replayed_manifest.json")
    report: dict[str, Any] = {
        "schema": "dmpm.casino.exp10.replay.v1",
        "archive": str(args.archive),
        "archive_sha256": manifest["source"]["sha256"],
        "manifest_sha256": manifest_hash,
        "records": manifest["counts"]["analyzable_dialogues"],
        "design": manifest["design"],
        "checks": checks,
        "status": "PARTIAL",
        "paired_future_status": "BLOCKED",
        "withdrawal_status": "PARTIAL/BLOCKED",
        "download": {"performed": False, "reason": "reused existing local archive"},
    }
    if args.reference is not None:
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        report["reference_comparison"] = {
            "path": str(args.reference),
            "counts_match": reference.get("counts") == manifest.get("counts"),
            "split_hash_match": reference.get("design", {}).get("split_hash") == manifest["design"]["split_hash"],
            "paired_future_blocked": reference.get("design", {}).get("paired_future_status") == "BLOCKED",
        }
    _write_json(report, args.output_dir / "replay_report.json")
    print(json.dumps({"status": report["status"], "paired_future_status": report["paired_future_status"],
                      "records": report["records"], "checks": checks}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

