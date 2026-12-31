"""R3 EXP09 evidence-manifest.v2 and deterministic replay contract.

The fixture is synthetic. It records enough evidence to reproduce the run, but
it does not claim an external dataset or a compiled Rust implementation.
"""
from __future__ import annotations
import argparse, hashlib, json, platform, shutil, subprocess, sys
from pathlib import Path

SEED = 20270103
BUDGET = 32
N_EVENTS = 512
ROOT = Path(__file__).resolve().parent


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_obj(obj) -> str:
    return sha_bytes(canonical(obj))


def make_events(seed: int = SEED, n: int = N_EVENTS):
    x = seed & 0xFFFFFFFF
    rows = []
    for i in range(n):
        x = (1664525 * x + 1013904223) & 0xFFFFFFFF
        value = ((x >> 8) % 10000) / 10000.0
        rows.append({
            "event_id": f"e{i:04d}", "seed": seed, "t": i,
            "value": round(value, 8),
            "parent_id": None if i == 0 else f"e{i-1:04d}",
            "source_id": f"synthetic-source-{i % 8}",
            "revision": 1,
        })
    return rows


def replay(rows):
    state = 0.0
    trace = []
    for row in rows:
        state = round((state * 0.97 + row["value"] * 0.03), 12)
        trace.append({"event_id": row["event_id"], "state": state})
    return trace


def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def file_sha(path: Path):
    return sha_bytes(path.read_bytes()) if path.exists() else None


def rust_probe():
    rustc = shutil.which("rustc")
    result = {"source": "rust_like_contract.rs", "rustc_available": bool(rustc),
              "compile_status": "BLOCKED", "reason": "rustc unavailable or compile not executed"}
    if rustc:
        try:
            p = subprocess.run([rustc, "--version"], capture_output=True, text=True, timeout=5)
            if p.returncode == 0:
                result.update({"rustc_available": True, "rustc_version": p.stdout.strip(),
                               "compile_status": "NOT_RUN",
                               "reason": "compiler detected but no cross-language execution was authorized"})
        except (OSError, subprocess.SubprocessError):
            pass
    return result


def build_manifest(events, trace, replay_a, replay_b):
    files = {}
    for name in ["run_exp09.py", "test_exp09.py", "rust_like_contract.rs", "events.json", "trace.json"]:
        p = ROOT / name
        if p.exists():
            files[name] = {"sha256": file_sha(p), "bytes": p.stat().st_size}
    replay_ok = replay_a == replay_b == trace
    return {
        "manifest_version": "evidence-manifest.v2",
        "run_id": "r3-exp09-20270103",
        "experiment": "r3_exp09_runtime_seed_budget_replay",
        "status": "PARTIAL" if replay_ok else "BLOCKED",
        "evidence": "synthetic_only",
        "seed": SEED,
        "budget": {"max_events": BUDGET, "events": len(events), "within_budget": len(events) >= BUDGET},
        "runtime": {"python": sys.version.split()[0], "platform": platform.platform(), "executable": sys.executable},
        "inputs": {"event_count": len(events), "input_sha256": sha_obj(events)},
        "outputs": {"trace_sha256": sha_obj(trace)},
        "replay": {"command": "python run_exp09.py --verify", "independent_replay_equal": replay_ok,
                   "replay_a_sha256": sha_obj(replay_a), "replay_b_sha256": sha_obj(replay_b)},
        "files": files,
        "rust": rust_probe(),
        "limits": ["synthetic_only", "no_external_dataset", "no_real_cross_language_execution", "rust_compile_BLOCKED"],
    }


def main(verify=False):
    events = make_events()
    trace = replay(events)
    replay_a = replay(json.loads(json.dumps(events)))
    replay_b = replay([dict(row) for row in events])
    write_json(ROOT / "events.json", events)
    write_json(ROOT / "trace.json", trace)
    manifest = build_manifest(events, trace, replay_a, replay_b)
    write_json(ROOT / "evidence_manifest_v2.json", manifest)
    write_json(ROOT / "report.json", manifest)
    if verify and not manifest["replay"]["independent_replay_equal"]:
        raise SystemExit("independent replay mismatch")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(json.dumps(main(args.verify), ensure_ascii=False, sort_keys=True))
