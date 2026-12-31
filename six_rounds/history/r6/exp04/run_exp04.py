"""Versioned shared-DAG revocation stress test.

Synthetic protocol only. Four materialisation paths share an explicit dependency
DAG. Twenty deterministic operation interleavings exercise three sequential
revocations and fresh writes. Results are PARTIAL by design.
"""
from __future__ import annotations
import hashlib, json, platform, random, sys
from dataclasses import dataclass, field
from pathlib import Path

OUT = Path(__file__).resolve().parent
SEED = 20270106
PATHS = ("retrieval_index", "derived_summary", "tool_trace", "parameter_proxy")
STRATEGIES = ("append_only", "versioned_provenance", "cascade_retraction")
TARGETS = ("src:002", "src:006", "src:010")

@dataclass
class Node:
    node_id: str
    source_id: str
    path: str
    parents: tuple[str, ...] = ()
    value: str = ""
    revoked: bool = False
    version: int = 1


def _stable_int(label: str) -> int:
    return int(hashlib.sha256(label.encode()).hexdigest()[:16], 16)


def build_dag(source_count: int = 12) -> dict[str, Node]:
    dag: dict[str, Node] = {}
    for i in range(source_count):
        sid = f"src:{i:03d}"
        # A source node makes provenance explicit.
        dag[sid] = Node(sid, sid, "source", (), f"source:{sid}")
        for path in PATHS:
            nid = f"{path}:{i:03d}"
            parents: list[str] = [sid]
            # Summary and parameter state intentionally create positive
            # dependency edges to the previous source's derived state.
            if path == "derived_summary" and i:
                parents.append(f"derived_summary:{i-1:03d}")
            if path == "parameter_proxy" and i and i % 2 == 0:
                parents.append(f"derived_summary:{i-1:03d}")
            dag[nid] = Node(nid, sid, path, tuple(parents), f"{path}:{sid}")
    return dag


def descendants(dag: dict[str, Node], roots: set[str]) -> set[str]:
    changed = True
    affected = set(roots)
    while changed:
        changed = False
        for nid, node in dag.items():
            if nid not in affected and any(parent in affected for parent in node.parents):
                affected.add(nid)
                changed = True
    return affected


def apply_revoke(dag: dict[str, Node], strategy: str, source_id: str) -> int:
    roots = {source_id}
    affected = descendants(dag, roots)
    if strategy == "append_only":
        return 0
    if strategy == "versioned_provenance":
        # Only direct source and retrieval material are gated. Descendant
        # summaries/tool/parameter values remain as a deliberate leak control.
        affected = {nid for nid in affected if nid == source_id or dag[nid].path == "retrieval_index"}
    elif strategy != "cascade_retraction":
        raise ValueError(strategy)
    recomputed = 0
    for nid in sorted(affected):
        node = dag[nid]
        if not node.revoked or node.value != "REVOKED":
            recomputed += 1
        node.revoked = True
        node.value = "REVOKED"
        node.version += 1
    return recomputed


def write_new(dag: dict[str, Node], source_id: str, anchor: str) -> None:
    # New source has an independent negative-neighbour relationship to the
    # revoked target, while its summary can depend on the newest live anchor.
    dag[source_id] = Node(source_id, source_id, "source", (), f"source:{source_id}")
    for path in PATHS:
        nid = f"{path}:{source_id.split(':')[-1]}"
        parents = (source_id,)
        if path == "derived_summary" and anchor in dag and not dag[anchor].revoked:
            parents = (source_id, anchor)
        dag[nid] = Node(nid, source_id, path, parents, f"{path}:{source_id}")


def make_interleavings() -> list[list[tuple[str, str]]]:
    base = [("revoke", sid) for sid in TARGETS]
    # Each interleaving inserts a new write after a different revoke, then
    # shuffles with a stable per-seed permutation. Exactly 20 schedules.
    schedules: list[list[tuple[str, str]]] = []
    for k in range(20):
        ops = list(base)
        ops.insert((k % 3) + 1, ("write", f"new:{k:02d}"))
        rng = random.Random(_stable_int(f"{SEED}:interleave:{k}"))
        rng.shuffle(ops)
        schedules.append(ops)
    return schedules


def run_one(strategy: str, schedule: list[tuple[str, str]]) -> dict:
    dag = build_dag()
    revoked: set[str] = set()
    recompute = 0
    writes = 0
    for op, ident in schedule:
        if op == "revoke":
            revoked.add(ident)
            recompute += apply_revoke(dag, strategy, ident)
        else:
            anchor = "derived_summary:001"
            write_new(dag, ident, anchor)
            writes += 1
    affected = descendants(dag, revoked)
    # Positive neighbours are derived nodes downstream of a revoked source.
    positive = [n for nid, n in dag.items() if nid in affected and n.source_id not in revoked]
    # Negative neighbours are independent, non-revoked sources and all their
    # materialisations. They should remain readable after deletion.
    negative = [n for n in dag.values() if n.source_id not in revoked and n.node_id not in {p.node_id for p in positive}]
    revoked_nodes = [n for n in dag.values() if n.source_id in revoked]
    leaked = sum(n.value != "REVOKED" for n in revoked_nodes)
    positive_leak = sum(n.value != "REVOKED" for n in positive)
    negative_retained = sum(n.value != "REVOKED" for n in negative)
    new_nodes = [n for n in dag.values() if n.source_id.startswith("new:")]
    new_learning = sum(n.value != "REVOKED" for n in new_nodes) / max(1, len(new_nodes))
    return {
        "leak_rate": round(leaked / max(1, len(revoked_nodes)), 6),
        "positive_neighbor_leak": round(positive_leak / max(1, len(positive)), 6),
        "negative_neighbor_retention": round(negative_retained / max(1, len(negative)), 6),
        "new_learning": round(new_learning, 6),
        "recompute_nodes": recompute,
        "writes": writes,
        "positive_neighbor_count": len(positive),
        "negative_neighbor_count": len(negative),
    }


def run() -> dict:
    schedules = make_interleavings()
    reports: dict[str, dict] = {}
    for strategy in STRATEGIES:
        rows = [run_one(strategy, schedule) for schedule in schedules]
        reports[strategy] = {
            "interleavings": len(rows),
            "mean": {key: round(sum(row[key] for row in rows) / len(rows), 6)
                     for key in rows[0] if isinstance(rows[0][key], (int, float))},
            "rows": rows,
        }
    report = {
        "experiment": "r6_exp04_shared_dag_20_interleavings",
        "seed": SEED,
        "runtime": {"python": sys.version.split()[0], "platform": platform.platform()},
        "status": "PARTIAL",
        "evidence": "synthetic_only",
        "paths": list(PATHS),
        "strategies": list(STRATEGIES),
        "target_sequence": list(TARGETS),
        "interleavings": 20,
        "reports": reports,
        "blocked": [
            "no live retrieval, summary, tool, or parameter service",
            "no production concurrent writes or asynchronous scheduler",
            "no longitudinal consented human data",
            "parameter_proxy is symbolic and no production deletion audit",
        ],
        "limitations": [
            "DAG topology and values are synthetic",
            "positive/negative neighbour labels are graph-defined, not semantic claims",
            "new_learning is an in-memory writeability proxy",
            "cascade retraction does not establish production erasure",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    digest = hashlib.sha256((OUT / "results.json").read_bytes()).hexdigest()
    (OUT / "sha256.txt").write_text(digest + "\n", encoding="utf-8")
    return report

if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
