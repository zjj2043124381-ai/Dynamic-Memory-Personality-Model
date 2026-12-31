"""Round 5 CaSiNo observation ledger and synthetic longitudinal fixture.

CaSiNo is an archive-local dialogue observation.  This package adds four
grouped holdouts and a separate synthetic longitudinal ledger so that time,
source, withdrawal and schema failures are explicit.  No result here is a
causal, real-person, or prospective-memory claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

STATUS = "PARTIAL"
PAIRED_FUTURE = "BLOCKED"
IDENTITY = "PARTIAL"
WITHDRAWAL = "PARTIAL/BLOCKED"
REQUIRED = {
    "ledger_id", "event_root", "parent_id", "person_ids", "source",
    "source_archive_sha256", "version", "withdrawn", "event_index",
    "event_ts",
}


def load_records(path: Path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, dict) and isinstance(obj.get("records"), list):
        return obj["records"]
    if isinstance(obj, list):
        return obj
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        raise ValueError("empty ledger")
    return rows


def normalize(rows):
    out = []
    for i, raw in enumerate(rows):
        r = dict(raw)
        prov = r.get("provenance") or {}
        people = r.get("person_ids") or []
        dialogue = int(r.get("dialogue_id", i))
        r["ledger_id"] = str(r.get("ledger_id") or r.get("decision_id") or f"casino:{i}")
        r["event_root"] = str(r.get("event_root") or f"casino:{dialogue}")
        r["parent_id"] = r.get("parent_id")
        r["person_ids"] = [str(x) for x in people]
        r["source"] = str(prov.get("source") or r.get("source") or "CaSiNo public archive")
        r["source_archive_sha256"] = str(prov.get("archive_sha256") or "0" * 64)
        r["version"] = int(r.get("version", 1))
        r["withdrawn"] = bool(r.get("withdrawn", False))
        r["event_index"] = i
        r["event_ts"] = (datetime(2020, 1, 1, tzinfo=timezone.utc) + timedelta(days=dialogue)).isoformat()
        out.append(r)
    return out


def stable_bucket(key: str, seed: int, mod: int = 5):
    h = hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
    return "holdout" if int(h[:8], 16) % mod == 0 else "train"


def grouped_split(rows, key_fn, name, seed=20270105):
    keys = sorted({str(key_fn(r)) for r in rows})
    labels = {k: stable_bucket(k, seed) for k in keys}
    out = []
    for r in rows:
        x = dict(r)
        g = str(key_fn(r))
        x.update(split=labels[g], split_group=g, split_scheme=name)
        out.append(x)
    train = {str(key_fn(r)) for r in out if r["split"] == "train"}
    hold = {str(key_fn(r)) for r in out if r["split"] == "holdout"}
    return out, {"scheme": name, "seed": seed, "groups": len(keys),
                 "train_rows": sum(x["split"] == "train" for x in out),
                 "holdout_rows": sum(x["split"] == "holdout" for x in out),
                 "group_overlap": len(train & hold),
                 "train_groups": len(train), "holdout_groups": len(hold)}


def key_speaker(r):
    return "speaker:" + "|".join(sorted(r.get("person_ids", [])))


def key_component(r):
    return "component:" + str(r.get("event_root"))


def key_source(r):
    return "source:" + str(r.get("source"))


def key_time(r):
    return "time:" + str(int(r.get("event_index", 0)) // 8)


def row_random_negative(rows, seed=20270105):
    rng = random.Random(seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    cut = max(1, int(len(shuffled) * 0.8))
    a, b = shuffled[:cut], shuffled[cut:]
    pa = {p for r in a for p in r.get("person_ids", [])}
    pb = {p for r in b for p in r.get("person_ids", [])}
    return {"scheme": "row_random_negative_control", "seed": seed,
            "train_rows": len(a), "holdout_rows": len(b),
            "person_overlap": len(pa & pb),
            "interpretation": "intentional leakage control, never a generalization estimate"}


def validate_schema(rows):
    errors, seen = [], set()
    roots = {str(r.get("event_root")) for r in rows}
    for i, r in enumerate(rows):
        missing = sorted(REQUIRED - set(r))
        if missing:
            errors.append({"row": i, "error": "missing_required", "fields": missing})
        lid = r.get("ledger_id")
        if lid in seen:
            errors.append({"row": i, "error": "duplicate_ledger_id", "ledger_id": lid})
        seen.add(lid)
        if not isinstance(r.get("person_ids"), list) or not r.get("person_ids"):
            errors.append({"row": i, "error": "empty_person_ids"})
        if r.get("parent_id") is not None and str(r.get("parent_id")) not in roots:
            errors.append({"row": i, "error": "unknown_parent", "parent_id": r.get("parent_id")})
        if not isinstance(r.get("source_archive_sha256"), str) or len(r.get("source_archive_sha256", "")) != 64:
            errors.append({"row": i, "error": "invalid_archive_hash"})
        if not isinstance(r.get("event_index"), int) or not isinstance(r.get("event_ts"), str):
            errors.append({"row": i, "error": "invalid_time_fields"})
    return {"valid": not errors, "rows": len(rows), "errors": errors,
            "error_types": sorted({e["error"] for e in errors})}


def negative_controls(rows):
    first = dict(rows[0])
    cases = {}
    dup = [dict(first), dict(first)]
    cases["duplicate_id"] = validate_schema(dup)
    miss = dict(first); miss.pop("source", None)
    cases["missing_source"] = validate_schema([miss])
    unknown = dict(first); unknown["parent_id"] = "unknown-root"
    cases["unknown_parent"] = validate_schema([unknown])
    empty = dict(first); empty["person_ids"] = []
    cases["empty_person_ids"] = validate_schema([empty])
    bad = dict(first); bad["source_archive_sha256"] = "bad"
    cases["invalid_archive_hash"] = validate_schema([bad])
    no_time = dict(first); no_time.pop("event_ts", None)
    cases["missing_event_ts"] = validate_schema([no_time])
    return cases


def synthetic_longitudinal(seed=20270105, people=48, events=12):
    rows = []
    for p in range(people):
        pid = f"synthetic_person_{p:03d}"
        prev = None
        for j in range(events):
            lid = f"syn:{p}:{j}"
            root = f"syn-root:{p}"
            source = "synthetic_diary" if p % 2 == 0 else "synthetic_dialogue"
            row = {"ledger_id": lid, "event_root": root, "parent_id": prev,
                   "person_ids": [pid], "source": source,
                   "source_archive_sha256": hashlib.sha256(source.encode()).hexdigest(),
                   "version": 1, "withdrawn": False, "event_index": j,
                   "event_ts": (datetime(2021, 1, 1, tzinfo=timezone.utc) + timedelta(days=j)).isoformat(),
                   "synthetic": True}
            rows.append(row)
            prev = lid
    return rows


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(x, ensure_ascii=False, sort_keys=True) for x in rows) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ledger", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    observed = normalize(load_records(args.ledger))
    splits, files = {}, {}
    for name, fn in [("person", key_speaker), ("speaker", key_speaker), ("component", key_component), ("source", key_source), ("time", key_time)]:
        rows, stats = grouped_split(observed, fn, name)
        write_jsonl(args.out / f"observed_{name}_holdout.jsonl", rows)
        files[name] = f"observed_{name}_holdout.jsonl"
        splits[name] = stats
    synthetic = synthetic_longitudinal()
    write_jsonl(args.out / "synthetic_longitudinal.jsonl", synthetic)
    syn_splits = {}
    for name, fn in [("person", lambda r: r["person_ids"][0]), ("time", key_time), ("source", key_source)]:
        _, stats = grouped_split(synthetic, fn, f"synthetic_{name}")
        syn_splits[name] = stats
    schema = validate_schema(observed)
    negatives = negative_controls(observed)
    neg = row_random_negative(observed)
    (args.out / "schema_validation.json").write_text(json.dumps({"observed": schema, "negative_controls": negatives}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {"schema": "dmpm.casino.four_holdout.v6",
               "run_id": "r6-exp07-casino-final",
               "runtime": "python",
               "seed": 20270105, "status": STATUS,
               "paired_future_status": PAIRED_FUTURE, "identity_status": IDENTITY,
               "withdrawal_status": WITHDRAWAL, "observed_rows": len(observed),
               "synthetic_rows": len(synthetic), "observed_splits": splits,
               "synthetic_splits": syn_splits, "files": files,
               "row_random_negative": neg, "schema_validation": schema,
               "negative_control_valid": {k: not v["valid"] for k, v in negatives.items()},
               "limitations": [
                   "CaSiNo is archive-local dialogue observation without longitudinal identity",
                   "source holdout may be degenerate when the archive has one source",
                   "person and speaker holdouts share the same identity grouping by design",
                   "time holdout is event-index based and must be reported as degenerate when no groups reach holdout",
                   "synthetic longitudinal rows are fixtures and not human evidence",
                   "no prospective paired future, intervention, or causal withdrawal",
                   "row-random split intentionally leaks person IDs and is only a negative control"]}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
