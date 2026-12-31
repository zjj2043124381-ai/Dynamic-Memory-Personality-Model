"""Four-path revocation leakage stress fixture.

This is a deterministic synthetic protocol. It tracks a source event through
retrieval index, derived summary, tool trace and parameter proxy. Strategies
are append-only, provenance-only and cascade retraction. No live model,
production cache, parameter service or human longitudinal data is exercised.
"""
from __future__ import annotations
import hashlib, json
from dataclasses import dataclass, field
from pathlib import Path

OUT = Path(__file__).resolve().parent
SEED = 20270104
PATHS = ("retrieval_index", "derived_summary", "tool_trace", "parameter_proxy")

@dataclass
class Record:
    event_id: str
    source_id: str
    parent_id: str | None
    revoked: bool = False
    values: dict[str, str] = field(default_factory=dict)


def make_records(n: int = 120) -> list[Record]:
    rows: list[Record] = []
    for i in range(n):
        eid = f"e{i:04d}"
        src = f"src:{i % 12}"
        parent = None if i % 5 == 0 else f"e{i-1:04d}"
        rows.append(Record(eid, src, parent, values={p: f"{p}:{i}" for p in PATHS}))
    return rows


def revoke(records: list[Record], strategy: str, targets: set[str]) -> dict:
    rows = [r for r in records if r.event_id in targets]
    neighbours = [r for r in records if r.event_id not in targets and r.event_id[-1] in {"1", "2"}]
    for r in rows:
        r.revoked = True
        if strategy == "append_only":
            continue
        if strategy == "versioned_provenance":
            # Only source and retrieval are gated. Derived paths remain stale.
            r.values["retrieval_index"] = "REVOKED"
        elif strategy == "cascade_retraction":
            for p in PATHS:
                r.values[p] = "REVOKED"
        else:
            raise ValueError(strategy)
    leaked = sum(v != "REVOKED" for r in rows for v in r.values.values())
    target_cells = max(1, len(rows) * len(PATHS))
    collateral = sum(r.values["retrieval_index"] == "REVOKED" for r in neighbours)
    # Derived residue is explicit for any path that remains readable after source revoke.
    derived_residue = sum(
        any(r.values[p] != "REVOKED" for p in ("derived_summary", "tool_trace", "parameter_proxy"))
        for r in rows
    )
    return {
        "strategy": strategy,
        "target_count": len(rows),
        "neighbor_count": len(neighbours),
        "revocation_leakage": leaked / target_cells,
        "derived_residue_rate": derived_residue / max(1, len(rows)),
        "neighbor_retention": 1 - collateral / max(1, len(neighbours)),
        "collateral_loss": collateral / max(1, len(neighbours)),
        "path_leakage": {
            p: sum(r.values[p] != "REVOKED" for r in rows) / max(1, len(rows))
            for p in PATHS
        },
    }


def run() -> dict:
    targets = {"e0003", "e0017", "e0042", "e0088", "e0111"}
    rows = [revoke(make_records(), s, targets) for s in ("append_only", "versioned_provenance", "cascade_retraction")]
    report = {
        "experiment": "r4_exp04_four_path_revocation",
        "seed": SEED,
        "status": "PARTIAL",
        "evidence": "synthetic_only",
        "paths": list(PATHS),
        "strategies": rows,
        "blocked": [
            "no live retrieval or tool service",
            "no parameter update or production cache audit",
            "no longitudinal human consented data",
            "no real concurrency or asynchronous write replay",
        ],
        "limitations": [
            "parameter_proxy is symbolic",
            "all paths are deterministic in-memory fixtures",
            "cascade result does not prove production deletion",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    digest = hashlib.sha256((OUT / "results.json").read_bytes()).hexdigest()
    (OUT / "sha256.txt").write_text(digest + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
