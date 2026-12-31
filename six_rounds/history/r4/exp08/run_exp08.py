"""Strict evidence manifest and replay gate for a synthetic DMPM contract."""
from __future__ import annotations
import argparse, hashlib, json, platform, shutil, sys
from pathlib import Path

SEED = 20270104
MAX_EVENTS = 32
ROOT = Path(__file__).resolve().parent

def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
def sha_obj(obj) -> str:
    return sha_bytes(canonical(obj))
def make_events(seed: int = SEED, n: int = MAX_EVENTS):
    x = seed & 0xFFFFFFFF
    rows = []
    for i in range(n):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        rows.append({"event_id": f"e{i:04d}", "seed": seed, "t": i,
                     "value": round(((x >> 8) % 10000) / 10000.0, 8),
                     "parent_id": None if i == 0 else f"e{i-1:04d}",
                     "source_id": f"synthetic-source-{i % 8}", "revision": 1})
    return rows
def validate_budget(events, max_events=MAX_EVENTS):
    count = len(events)
    if count > max_events:
        raise ValueError(f"budget exceeded: {count}>{max_events}")
    return {"max_events": max_events, "events": count, "within_budget": True}
def replay_a(rows):
    state = 0.0; trace = []
    for row in rows:
        state = round(state * 0.97 + row["value"] * 0.03, 12)
        trace.append({"event_id": row["event_id"], "state": state})
    return trace
def replay_b(rows):
    state = 0.0; trace = []
    for row in tuple(rows):
        state = round((0.97 * state) + (0.03 * float(row["value"])), 12)
        trace.append({"event_id": str(row["event_id"]), "state": state})
    return trace
def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
def file_sha(path: Path):
    return sha_bytes(path.read_bytes()) if path.exists() else None
def rust_probe():
    return {"source": "rust_like_contract.rs", "rustc_available": bool(shutil.which("rustc")),
            "compile_status": "BLOCKED", "reason": "real Rust compilation and cross-language execution were not performed"}
def build_manifest(events, trace_a, trace_b, over_budget_error):
    replay_ok = trace_a == trace_b
    budget = validate_budget(events)
    files = {}
    for name in ["run_exp08.py", "test_exp08.py", "rust_like_contract.rs", "events.json", "trace.json"]:
        p = ROOT / name
        if p.exists(): files[name] = {"sha256": file_sha(p), "bytes": p.stat().st_size}
    return {"manifest_version": "evidence-manifest.v2", "run_id": "r4-exp08-20270104",
            "experiment": "strict_budget_and_dual_replay", "status": "PARTIAL" if replay_ok else "BLOCKED",
            "evidence": "synthetic_only", "seed": SEED, "budget": budget,
            "negative_budget_test": {"events": MAX_EVENTS + 1, "expected": "BLOCKED", "observed_error": over_budget_error},
            "runtime": {"python": sys.version.split()[0], "platform": platform.platform(), "executable": sys.executable},
            "inputs": {"event_count": len(events), "input_sha256": sha_obj(events)},
            "outputs": {"trace_sha256": sha_obj(trace_a)},
            "replay": {"independent_replay_equal": replay_ok, "replay_a_sha256": sha_obj(trace_a), "replay_b_sha256": sha_obj(trace_b), "command": "python run_exp08.py --verify"},
            "files": files, "rust": rust_probe(),
            "limits": ["synthetic_only", "no_external_dataset", "no_real_cross_language_execution", "rust_compile_BLOCKED"]}
def main(verify=False):
    events = make_events(); trace_a = replay_a(events); trace_b = replay_b([dict(row) for row in events])
    try: validate_budget(events + [{"event_id": "overflow"}])
    except ValueError as exc: over_budget_error = str(exc)
    else: over_budget_error = "MISSING_EXPECTED_FAILURE"
    write_json(ROOT / "events.json", events); write_json(ROOT / "trace.json", trace_a)
    manifest = build_manifest(events, trace_a, trace_b, over_budget_error)
    write_json(ROOT / "evidence_manifest_v2.json", manifest); write_json(ROOT / "report.json", manifest)
    write_json(ROOT / "cleanup_report.json", {"status": "PARTIAL", "safe_patterns": ["__pycache__", "*.pyc", "run_output.txt"], "action": "exclude transient files from upload and remove only after hash verification", "unique_inputs_retained": True})
    if verify and (manifest["status"] == "BLOCKED" or not manifest["replay"]["independent_replay_equal"] or over_budget_error == "MISSING_EXPECTED_FAILURE"):
        raise SystemExit("verification failed")
    return manifest
if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--verify", action="store_true"); args = parser.parse_args()
    print(json.dumps(main(args.verify), ensure_ascii=False, sort_keys=True))
