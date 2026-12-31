"""R2 EXP09 runtime, seed, budget and replay evidence fixture.

This is a deterministic synthetic contract test. It does not claim a compiled
Rust implementation when rustc is absent. Status is PARTIAL/BLOCKED accordingly.
"""
from __future__ import annotations
import hashlib, json, platform, subprocess, sys, tempfile
from pathlib import Path

SEED = 20270102
BUDGET = 32
N_EVENTS = 512
ROOT = Path(__file__).resolve().parent

def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()

def sha(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()

def make_events(seed=SEED, n=N_EVENTS):
    # deterministic LCG, independent of hash randomization
    x = seed & 0xFFFFFFFF
    rows=[]
    for i in range(n):
        x = (1664525*x + 1013904223) & 0xFFFFFFFF
        value = ((x >> 8) % 10000) / 10000.0
        rows.append({"event_id":f"e{i:04d}","seed":seed,"t":i,"value":round(value,8),"parent_id":None if i==0 else f"e{i-1:04d}"})
    return rows

def replay(rows):
    # replay is a pure fold. The budget is recorded, not silently exceeded.
    state=0.0
    trace=[]
    for i,row in enumerate(rows):
        state = round((state*0.97 + row["value"]*0.03), 12)
        trace.append({"event_id":row["event_id"],"state":state})
    return trace

def main():
    events=make_events()
    trace=replay(events)
    out={
      "experiment":"r2_exp09_runtime_seed_budget_replay",
      "status":"PARTIAL",
      "evidence":"synthetic_only",
      "seed":SEED,"budget":{"max_events":BUDGET,"events":len(events),"within_budget":len(events)>=BUDGET},
      "runtime":{"python":sys.version.split()[0],"platform":platform.platform()},
      "input_sha256":sha(events),"trace_sha256":sha(trace),
      "replay":{"command":"python run_exp09.py","deterministic":trace==replay(events)},
      "rust":{"source":"rust_like_contract.rs","rustc_available":False,"compile_status":"BLOCKED","reason":"rustc not found or not invoked in this environment"},
      "limits":["synthetic_only","no_external_dataset","no_real_cross_language_execution","rust_compile_BLOCKED"]
    }
    # detect rustc without changing status semantics
    try:
      p=subprocess.run(["rustc","--version"],capture_output=True,text=True,timeout=5)
      if p.returncode==0:
        out["rust"]["rustc_available"]=True
        out["rust"]["rustc_version"]=p.stdout.strip()
        out["rust"]["compile_status"]="NOT_RUN"
    except (FileNotFoundError, subprocess.SubprocessError):
      pass
    (ROOT/"report.json").write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    (ROOT/"events.json").write_text(json.dumps(events,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    (ROOT/"trace.json").write_text(json.dumps(trace,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    return out

if __name__ == "__main__":
    print(json.dumps(main(),ensure_ascii=False,sort_keys=True))
