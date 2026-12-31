"""Continuous shared-DAG revocation fixture.

Synthetic, deterministic protocol only. A source event feeds four derived paths
(retrieval index, summary, tool trace, parameter proxy). Revocations are applied
sequentially so stale descendants, neighbour retention, new-learning after a
revoke, and recomputation cost are observable. Results remain PARTIAL.
"""
from __future__ import annotations
import hashlib, json
from dataclasses import dataclass, field
from pathlib import Path

OUT = Path(__file__).resolve().parent
SEED = 20270105
PATHS = ("retrieval_index", "derived_summary", "tool_trace", "parameter_proxy")
STRATEGIES = ("append_only", "versioned_provenance", "cascade_retraction")

@dataclass
class Node:
    node_id: str
    source_id: str
    parent_id: str | None
    path: str
    revoked: bool = False
    value: str = ""


def build_dag(n_sources: int = 24) -> dict[str, Node]:
    dag: dict[str, Node] = {}
    for i in range(n_sources):
        sid = f"src:{i:03d}"
        parent = f"src:{i-1:03d}" if i else None
        for path in PATHS:
            nid = f"{path}:{i:03d}"
            dag[nid] = Node(nid, sid, parent, path, False, f"{path}:{sid}")
    return dag


def apply_revoke(dag: dict[str, Node], strategy: str, source_id: str) -> int:
    """Revoke one source and return recomputed node count."""
    targets = [n for n in dag.values() if n.source_id == source_id]
    recomputed = 0
    for node in targets:
        node.revoked = True
        if strategy == "append_only":
            continue
        if strategy == "versioned_provenance":
            # Gate direct retrieval but leave already-materialised descendants.
            if node.path == "retrieval_index":
                node.value = "REVOKED"
                recomputed += 1
        elif strategy == "cascade_retraction":
            if node.value != "REVOKED":
                recomputed += 1
            node.value = "REVOKED"
        else:
            raise ValueError(strategy)
    return recomputed


def metrics(dag: dict[str, Node], revoked_sources: set[str], recompute: int, new_source: str) -> dict:
    target = [n for n in dag.values() if n.source_id in revoked_sources]
    neighbours = [n for n in dag.values() if n.source_id not in revoked_sources and n.source_id != new_source]
    leaked = sum(n.value != "REVOKED" for n in target)
    leak_rate = leaked / max(1, len(target))
    neighbour_retention = sum(n.value != "REVOKED" for n in neighbours) / max(1, len(neighbours))
    # Add a new source after revocation. New-learning is retained if all four
    # paths can be written without touching revoked descendants.
    new_nodes = [n for n in dag.values() if n.source_id == new_source]
    new_learning = sum(n.value == f"{n.path}:{new_source}" and not n.revoked for n in new_nodes) / max(1, len(new_nodes))
    return {
        "leak_rate": round(leak_rate, 6),
        "neighbor_retention": round(neighbour_retention, 6),
        "new_learning": round(new_learning, 6),
        "recompute_nodes": recompute,
    }


def run() -> dict:
    sequence = ["src:003", "src:011", "src:019"]
    reports = {}
    for strategy in STRATEGIES:
        dag = build_dag()
        steps = []
        total_recompute = 0
        for idx, sid in enumerate(sequence, 1):
            total_recompute += apply_revoke(dag, strategy, sid)
            # New event arrives after each revoke and is tested for learning.
            new_sid = f"src:new{idx}"
            for path in PATHS:
                nid = f"{path}:new{idx}"
                dag[nid] = Node(nid, new_sid, sid, path, False, f"{path}:{new_sid}")
            step = metrics(dag, set(sequence[:idx]), total_recompute, new_sid)
            step.update({"step": idx, "revoked_source": sid, "new_source": new_sid})
            steps.append(step)
        reports[strategy] = {
            "steps": steps,
            "final": steps[-1],
            "total_recompute_nodes": total_recompute,
        }
    report = {
        "experiment": "r5_exp04_shared_dag_continuous_revocation",
        "seed": SEED,
        "status": "PARTIAL",
        "evidence": "synthetic_only",
        "paths": list(PATHS),
        "revocation_sequence": sequence,
        "strategies": reports,
        "blocked": [
            "no live retrieval, summary, tool, or parameter service",
            "no real concurrent writes or asynchronous scheduling",
            "no longitudinal consented human data",
            "parameter_proxy is symbolic and no production deletion audit",
        ],
        "limitations": [
            "DAG topology is deterministic and small",
            "new_learning is an in-memory writeability proxy",
            "cascade retraction does not establish production erasure",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    digest = hashlib.sha256((OUT / "results.json").read_bytes()).hexdigest()
    (OUT / "sha256.txt").write_text(digest + "\n", encoding="utf-8")
    return report

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
