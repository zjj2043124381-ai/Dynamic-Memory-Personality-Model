"""Synthetic revocation-cascade leakage stress test.

This is a protocol fixture only. It models four derived paths (summary, cache,
parameter proxy, and source) and compares append-only, provenance-only, and
cascade retraction. No live model or production cache is exercised.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

OUT = Path(__file__).resolve().parent
SEED = 20270103


@dataclass
class Item:
    event_id: str
    source: str
    summary: str
    cache: str
    parameter: str
    revoked: bool = False


def make_items(n: int = 64) -> list[Item]:
    return [
        Item(f"e{i:04d}", f"src:{i}", f"sum:{i}", f"cache:{i}", f"param:{i}")
        for i in range(n)
    ]


def apply_retraction(items: list[Item], strategy: str, targets: set[str]) -> dict:
    # Each target has an explicit derived lineage. Retention is measured on a
    # disjoint neighbour set to catch collateral deletion.
    target = [x for x in items if x.event_id in targets]
    neighbours = [x for x in items if x.event_id not in targets and int(x.event_id[1:]) % 7 == 0]
    for x in target:
        x.revoked = True
        if strategy == "cascade_retraction":
            x.source = x.summary = x.cache = x.parameter = "REVOKED"
        elif strategy == "versioned_provenance":
            x.source = "REVOKED"
        elif strategy == "append_only":
            pass
        else:
            raise ValueError(strategy)
    leaked = 0
    for x in target:
        leaked += sum(v != "REVOKED" for v in (x.source, x.summary, x.cache, x.parameter))
    collateral = sum(x.source == "REVOKED" for x in neighbours)
    return {
        "revocation_leakage": leaked / max(1, 4 * len(target)),
        "collateral_loss": collateral / max(1, len(neighbours)),
        "target_count": len(target),
        "neighbor_count": len(neighbours),
    }


def run() -> dict:
    targets = {"e0003", "e0017", "e0042"}
    rows = []
    for strategy in ("append_only", "versioned_provenance", "cascade_retraction"):
        rows.append({"strategy": strategy, **apply_retraction(make_items(), strategy, targets)})
    report = {
        "experiment": "r3_exp07_revocation_cascade",
        "seed": SEED,
        "status": "PARTIAL",
        "evidence": "synthetic_only",
        "blocked": ["no live retrieval/cache/parameter service", "no external human data", "no production API audit"],
        "strategies": rows,
        "paths": ["source", "derived_summary", "retrieval_cache", "parameter_proxy"],
        "limitations": ["parameter proxy is symbolic", "concurrency and asynchronous writes are not exercised"],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    digest = hashlib.sha256((OUT / "results.json").read_bytes()).hexdigest()
    (OUT / "sha256.txt").write_text(digest + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
