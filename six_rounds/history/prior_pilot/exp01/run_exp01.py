#!/usr/bin/env python3
"""Exp01: independent ablation of incremental value versus read cost.

The shared retrieval baseline is imported read-only from ``dmpm-r2-src`` and
the manifest implementation is imported read-only from ``dmpm-main-src``.
This runner writes only to its own output directory.  It uses one fixed
synthetic stream and one fixed read budget, then compares a no-memory control
with equal-budget query-value, finite-window, and recurrent-Q read policies.

The result is deliberately BLOCKED for external inference because the stream
is synthetic and no independent real-data holdout is supplied.  The numerical
smoke run remains fully replayable and auditable.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
R2_SRC = Path(r"inputs/dmpm-r2-src")
MAIN_SRC = Path(r"inputs/dmpm-main-src")
BASELINE_PATH = R2_SRC / "dmpm" / "retrieval_baseline.py"
MANIFEST_PATH = MAIN_SRC / "dmpm" / "experiment_manifest.py"

SEED = 20261231
READ_BUDGET = 4
WINDOW_SIZE = 4
N_RECORDS = 24
N_QUERIES = 12
ALPHA = 0.25
EXPERIMENT_ID = "r4-exp01-incremental-value-read-cost"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_baseline():
    # Prepending the source root prevents an unrelated installed ``dmpm`` from
    # changing the replay.  No file in that root is modified by this script.
    src = str(R2_SRC)
    if src not in sys.path:
        sys.path.insert(0, src)
    return _load_module("r4_exp01_retrieval_baseline", BASELINE_PATH)


def _load_manifest():
    return _load_module("r4_exp01_experiment_manifest", MANIFEST_PATH)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_probability(value: float) -> float:
    return min(0.999999, max(0.000001, float(value)))


def _score_stream(baseline: Any, data: Any, selections: list[dict[str, Any]],
                  *, strategy: str, ledger: dict[str, int]) -> dict[str, Any]:
    """Score held-out outcomes without putting them into selection logs."""
    losses: list[float] = []
    correct = 0
    probabilities: list[float] = []
    for index, query in enumerate(data.queries):
        result = baseline.select(query, data.records, no_memory=True)
        p = _safe_probability(result.probability)
        probabilities.append(p)
        y = int(data.outcomes[index])
        losses.append(-(y * math.log(p) + (1 - y) * math.log(1 - p)))
        correct += int((p >= 0.5) == bool(y))
        selections.append({
            "query_id": query.query_id,
            "candidate_ids": (),
            "chosen_path": (),
            "action": "skip",
            "strategy": strategy,
        })
    ledger.update({
        "queries": len(data.queries),
        "read_calls": 0,
        "skipped_calls": len(data.queries),
        "records_scanned": 0,
        "writes": 0,
        "recoveries": 0,
        "read_budget": READ_BUDGET,
        "latency_units": 0,
    })
    return {
        "accuracy": correct / len(data.queries),
        "log_loss": sum(losses) / len(losses),
        "mean_probability": sum(probabilities) / len(probabilities),
    }


def _arm_from_report(report: dict[str, Any]) -> tuple[dict[str, float], dict[str, int], list[dict[str, Any]]]:
    return (dict(report["results"]), dict(report["cost_ledger"]),
            [dict(row) for row in report["selection_path"]])


def run() -> dict[str, Any]:
    baseline = _load_baseline()
    data = baseline.synthetic_data(SEED, n_records=N_RECORDS, n_queries=N_QUERIES)

    arms: dict[str, dict[str, Any]] = {}
    no_memory_path: list[dict[str, Any]] = []
    no_memory_ledger: dict[str, int] = {}
    no_memory_metrics = _score_stream(
        baseline, data, no_memory_path, strategy="no_memory", ledger=no_memory_ledger
    )
    arms["no_memory"] = {
        "metrics": no_memory_metrics,
        "cost_ledger": no_memory_ledger,
        "selection_path": no_memory_path,
    }

    query_report = baseline.run_equal_budget_baseline(
        data, strategy="query_value", read_budget=READ_BUDGET, seed=SEED
    )
    window_report = baseline.run_equal_budget_baseline(
        data, strategy="window", read_budget=READ_BUDGET,
        window_size=WINDOW_SIZE, seed=SEED
    )
    recurrent_report = baseline.run_recurrent_q(
        data, read_budget=READ_BUDGET, window_size=WINDOW_SIZE,
        alpha=ALPHA, seed=SEED
    )
    for name, report in (
        ("query_value_equal_budget", query_report),
        ("window_equal_budget", window_report),
        ("dynamic_q_recurrent", recurrent_report),
    ):
        metrics, ledger, path = _arm_from_report(report)
        arms[name] = {"metrics": metrics, "cost_ledger": ledger,
                      "selection_path": path}

    ref_loss = arms["no_memory"]["metrics"]["log_loss"]
    ref_acc = arms["no_memory"]["metrics"]["accuracy"]
    rows: list[dict[str, Any]] = []
    for name, arm in arms.items():
        metrics = arm["metrics"]
        cost = arm["cost_ledger"]
        delta_loss = ref_loss - float(metrics["log_loss"])
        delta_accuracy = float(metrics["accuracy"]) - ref_acc
        latency = int(cost["latency_units"])
        rows.append({
            "arm": name,
            "accuracy": float(metrics["accuracy"]),
            "log_loss": float(metrics["log_loss"]),
            "delta_accuracy_vs_no_memory": delta_accuracy,
            "delta_log_loss_vs_no_memory": delta_loss,
            "read_calls": int(cost["read_calls"]),
            "records_scanned": int(cost["records_scanned"]),
            "writes": int(cost["writes"]),
            "latency_units": latency,
            "value_per_latency_unit": (delta_loss / latency if latency else None),
        })

    summary: dict[str, Any] = {
        "schema": "r4.exp01.incremental_value_read_cost.v1",
        "experiment_id": EXPERIMENT_ID,
        "status": "BLOCKED",
        "design": {
            "seed": SEED,
            "read_budget": READ_BUDGET,
            "window_size": WINDOW_SIZE,
            "alpha": ALPHA,
            "records": N_RECORDS,
            "queries": N_QUERIES,
            "paired_stream": True,
            "outcomes_in_selection_path": False,
            "external_holdout": False,
        },
        "arms": rows,
        "interpretation": {
            "incremental_value": "delta_log_loss_vs_no_memory, positive means lower held-out synthetic log loss",
            "read_cost": "latency_units = records_scanned + writes from the shared baseline ledger",
            "status_reason": "BLOCKED because this is a synthetic smoke run with no independent real-data holdout or uncertainty estimate",
        },
    }

    (ROOT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n"
    )
    with (ROOT / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = list(rows[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    paths_payload = {
        "schema": "r4.exp01.selection_paths.v1",
        "status": "BLOCKED",
        "design": summary["design"],
        "arms": {name: arm["selection_path"] for name, arm in arms.items()},
    }
    (ROOT / "selection_paths.json").write_text(
        json.dumps(paths_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n"
    )

    report = """# Exp01 增量价值 vs 读取成本

状态为 **BLOCKED**。本轮只运行 `retrieval_baseline.synthetic_data` 的固定合成流，
没有独立真实数据留出集，也没有不确定性估计，因此不支持外部性能结论。

## 冻结设计

- seed `20261231`
- queries `12`, records `24`
- 每个读取臂的 `read_budget=4`
- window 臂 `window_size=4`, recurrent-Q `alpha=0.25`
- 四个臂共享同一条合成流。`no_memory` 是零读取对照。

`delta_log_loss_vs_no_memory` 是同一流上的配对增量，正值表示合成留出损失降低。
`latency_units` 直接取基线 cost ledger 的 `records_scanned + writes`，不把它解释为
真实毫秒。选择路径只记录候选 ID、动作和路径，不包含 outcome 或 label。

## 复现

```text
python -B run_exp01.py
python -B -m unittest discover -s . -p "test_*.py" -v
```

输入源文件保持只读，哈希和重放命令记录在 `manifest.json`。
"""
    (ROOT / "README.md").write_text(report, encoding="utf-8", newline="\n")

    outputs = {name: _sha256(ROOT / name) for name in
               ("summary.json", "metrics.csv", "selection_paths.json", "README.md")}
    inputs = {
        "retrieval_baseline.py": _sha256(BASELINE_PATH),
        "experiment_manifest.py": _sha256(MANIFEST_PATH),
    }
    manifest_mod = _load_manifest()
    replay = {
        "command": "python -B run_exp01.py",
        "working_directory": str(ROOT),
        "source": "retrieval_baseline.synthetic_data + run_equal_budget_baseline + run_recurrent_q",
    }
    manifest = manifest_mod.ExperimentManifest(
        experiment_id=EXPERIMENT_ID,
        seed=SEED,
        budget={"read_budget": READ_BUDGET, "window_size": WINDOW_SIZE,
                "records": N_RECORDS, "queries": N_QUERIES},
        replay=replay,
        inputs=inputs,
        outputs=outputs,
        runtime={"python": platform.python_version(),
                 "implementation": platform.python_implementation(),
                 "platform": platform.platform()},
        dependencies={"retrieval_baseline": str(BASELINE_PATH),
                      "experiment_manifest": str(MANIFEST_PATH)},
        status="BLOCKED",
        notes=("synthetic-only", "no independent real-data holdout",
               "selection paths exclude outcomes", "retain BLOCKED/PARTIAL"),
    )
    manifest.write(ROOT / "manifest.json")
    return summary


if __name__ == "__main__":
    result = run()
    print(json.dumps({"status": result["status"], "output": str(ROOT)},
                     ensure_ascii=False))
