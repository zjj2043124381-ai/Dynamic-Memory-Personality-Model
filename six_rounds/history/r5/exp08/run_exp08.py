from __future__ import annotations
import argparse, hashlib, json, platform, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parent
MAX_EVENTS = 32
SEED = 20270105
RUN_ID = "r5-exp08-evidence-v1"
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
def canonical_hash(obj) -> str:
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()
def make_events(n: int = MAX_EVENTS):
    return [{"event_id": f"e{i:04d}", "source": "fixture", "version": 1, "value": (i * 17 + SEED) % 101, "parent": None if i == 0 else f"e{i-1:04d}"} for i in range(n)]
def replay_events(path: Path) -> str:
    events = json.loads(path.read_text(encoding="utf-8"))
    return canonical_hash(sorted(events, key=lambda x: x["event_id"]))
def strict_status(*, observed_events: int, input_hash: str, output_hash: str, replay_hash: str, runtime: dict, synthetic_only: bool = True):
    missing = []
    if not input_hash: missing.append("input_hash")
    if not output_hash: missing.append("output_hash")
    if not replay_hash: missing.append("replay_hash")
    if not runtime.get("python") or not runtime.get("platform"): missing.append("runtime")
    if observed_events > MAX_EVENTS:
        return "BLOCKED", ["budget_exceeded", *missing]
    if missing:
        return "PARTIAL", missing
    if synthetic_only:
        return "PARTIAL", ["synthetic_only"]
    return "PASS", []
def build_manifest(observed_events: int = MAX_EVENTS) -> dict:
    events_path = ROOT / "events.json"
    events_path.write_text(json.dumps(make_events(observed_events), ensure_ascii=False, indent=2), encoding="utf-8")
    input_hash = canonical_hash({"seed": SEED, "generator": "make_events", "n": observed_events})
    output_hash = sha256_file(events_path)
    proc = subprocess.run([sys.executable, str(Path(__file__)), "--replay", str(events_path)], cwd=ROOT, check=True, capture_output=True, text=True)
    replay_hash = proc.stdout.strip()
    runtime = {"python": platform.python_version(), "platform": platform.platform(), "executable": sys.executable}
    status, blockers = strict_status(observed_events=observed_events, input_hash=input_hash, output_hash=output_hash, replay_hash=replay_hash, runtime=runtime)
    manifest = {"run_id": RUN_ID, "status": status, "evidence": "synthetic_only", "blockers": blockers, "seed": SEED, "budget": {"max_events": MAX_EVENTS, "observed_events": observed_events, "within_budget": observed_events <= MAX_EVENTS}, "runtime": runtime, "inputs": {"generator": "make_events", "input_hash": input_hash}, "outputs": {"events": str(events_path.name), "output_hash": output_hash}, "replay": {"command": f"{sys.executable} run_exp08.py --replay events.json", "replay_hash": replay_hash, "independent_process": True}, "tests": {"command": "python -m unittest -v test_exp08.py", "expected": "4 passed"}, "generated_at": datetime.now(timezone.utc).isoformat()}
    (ROOT / "evidence_manifest_v2.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
def verify_manifest() -> int:
    m = json.loads((ROOT / "evidence_manifest_v2.json").read_text(encoding="utf-8"))
    required = ["run_id", "status", "evidence", "seed", "budget", "runtime", "inputs", "outputs", "replay", "tests"]
    missing = [k for k in required if k not in m]
    if missing:
        print(json.dumps({"ok": False, "missing": missing})); return 2
    events = ROOT / m["outputs"]["events"]
    actual_hash = sha256_file(events); replay_hash = replay_events(events); observed = len(json.loads(events.read_text(encoding="utf-8")))
    ok = actual_hash == m["outputs"]["output_hash"] and replay_hash == m["replay"]["replay_hash"]
    ok = ok and ((observed <= m["budget"]["max_events"]) == bool(m["budget"]["within_budget"]))
    if observed > m["budget"]["max_events"] and m["status"] != "BLOCKED": ok = False
    print(json.dumps({"ok": ok, "status": m["status"], "observed_events": observed, "replay_match": replay_hash == m["replay"]["replay_hash"]}, ensure_ascii=False)); return 0 if ok else 1
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--verify", action="store_true"); ap.add_argument("--replay"); ap.add_argument("--events", type=int, default=MAX_EVENTS); args = ap.parse_args()
    if args.replay: print(replay_events(Path(args.replay))); return
    if args.verify: raise SystemExit(verify_manifest())
    print(json.dumps(build_manifest(args.events), ensure_ascii=False, indent=2))
if __name__ == "__main__": main()
