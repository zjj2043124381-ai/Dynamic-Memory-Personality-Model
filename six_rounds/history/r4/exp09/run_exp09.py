"""Round 4 CaSiNo observation-only grouped holdout and schema negatives.

This package tests archive-local grouping and deliberately malformed ledgers.
CaSiNo remains observational.  The outputs cannot establish longitudinal
identity, intervention, withdrawal, or personality causality.
"""
from __future__ import annotations
import argparse, hashlib, json, random
from pathlib import Path

STATUS = "PARTIAL"
BLOCKED = "BLOCKED"
REQUIRED = {"ledger_id", "event_root", "parent_id", "person_ids", "source",
            "source_archive_sha256", "version", "withdrawn"}

def load_jsonl(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        raise ValueError("empty ledger")
    return rows

def stable_bucket(key: str, seed: int, mod: int = 5) -> str:
    h = hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
    return "holdout" if int(h[:8], 16) % mod == 0 else "train"

def grouped_split(rows, key_fn, seed=20270104, name="group"):
    keys = sorted({str(key_fn(r)) for r in rows})
    labels = {k: stable_bucket(k, seed) for k in keys}
    out = []
    for r in rows:
        x = dict(r)
        x["split"] = labels[str(key_fn(r))]
        x["split_group"] = str(key_fn(r))
        x["split_scheme"] = name
        out.append(x)
    train = {str(key_fn(r)) for r in out if r["split"] == "train"}
    hold = {str(key_fn(r)) for r in out if r["split"] == "holdout"}
    return out, {"groups": len(keys), "train_rows": sum(x["split"] == "train" for x in out),
                 "holdout_rows": sum(x["split"] == "holdout" for x in out),
                 "group_overlap": len(train & hold), "seed": seed, "scheme": name}

def speaker_key(r):
    ids = tuple(sorted(str(x) for x in r.get("person_ids", [])))
    return "speaker:" + "|".join(ids) if ids else "speaker:missing"

def component_key(r):
    return "component:" + str(r.get("group_key") or speaker_key(r))

def source_key(r):
    return "source:" + str(r.get("source") or "missing")

def row_random_negative(rows, seed=20270104):
    rng = random.Random(seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    cut = max(1, int(len(shuffled) * .8))
    train, hold = shuffled[:cut], shuffled[cut:]
    train_ids = {str(x) for r in train for x in r.get("person_ids", [])}
    hold_ids = {str(x) for r in hold for x in r.get("person_ids", [])}
    return {"scheme": "row_random_negative_control", "seed": seed,
            "train_rows": len(train), "holdout_rows": len(hold),
            "person_overlap": len(train_ids & hold_ids),
            "person_count_train": len(train_ids), "person_count_holdout": len(hold_ids),
            "interpretation": "expected leakage control only; never use as evidence of generalization"}

def validate_schema(rows):
    errors = []
    seen = set()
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
    return {"valid": not errors, "rows": len(rows), "errors": errors,
            "error_types": sorted({e["error"] for e in errors})}

def schema_negative_controls(rows):
    cases = {}
    duplicate = [dict(rows[0]), dict(rows[0])]
    cases["duplicate_id"] = validate_schema(duplicate)
    missing = dict(rows[0]); missing.pop("source", None)
    cases["missing_source"] = validate_schema([missing])
    unknown = dict(rows[0]); unknown["parent_id"] = "missing-root"
    cases["unknown_parent"] = validate_schema([unknown])
    empty_people = dict(rows[0]); empty_people["person_ids"] = []
    cases["empty_person_ids"] = validate_schema([empty_people])
    bad_hash = dict(rows[0]); bad_hash["source_archive_sha256"] = "bad"
    cases["invalid_archive_hash"] = validate_schema([bad_hash])
    return cases

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ledger", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    rows = load_jsonl(args.ledger)
    args.out.mkdir(parents=True, exist_ok=True)
    split_stats, split_files = {}, {}
    for name, fn in [("speaker", speaker_key), ("component", component_key), ("source", source_key)]:
        split, stats = grouped_split(rows, fn, name=name)
        path = args.out / f"{name}_grouped_ledger.jsonl"
        path.write_text("\n".join(json.dumps(x, ensure_ascii=False, sort_keys=True) for x in split) + "\n", encoding="utf-8")
        split_files[name] = path.name
        split_stats[name] = stats
    negative = row_random_negative(rows)
    schema = validate_schema(rows)
    negatives = schema_negative_controls(rows)
    (args.out / "identity_leakage_negative_control.json").write_text(json.dumps(negative, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    (args.out / "schema_validation.json").write_text(json.dumps({"observed": schema, "negative_controls": negatives}, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    summary = {"schema": "dmpm.casino.grouped_holdout.v4", "status": STATUS,
               "paired_future_status": BLOCKED, "identity_status": "PARTIAL",
               "withdrawal_status": "PARTIAL/BLOCKED", "rows": len(rows),
               "splits": split_stats, "files": split_files,
               "negative_control": negative, "schema_validation": schema,
               "schema_negative_controls": {k: v["valid"] for k, v in negatives.items()},
               "limitations": [
                   "CaSiNo rows are dialogue-level observations, not longitudinal identities",
                   "speaker IDs are archive-local and may not represent real people",
                   "source grouping tests archive provenance only",
                   "no timestamps, intervention, prospective paired future, or causal withdrawal",
                   "row-random control intentionally leaks identities and is not a valid generalization result",
                   "schema validation cannot repair missing provenance in the public archive"]}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))

if __name__ == "__main__":
    main()
