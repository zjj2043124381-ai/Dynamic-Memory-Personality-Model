"""Round-3 synthetic ablation for test-time memory update semantics.

This is a scalar, deterministic fixture.  It compares the semantic roles of
Titans alpha/eta/theta against an EMA, TTT-style gradient update, fast-weight
delta write, and a compressive FIFO memory.  It does not claim model or human
performance.  Every arm receives the same sequence, seed, and one update per
item.  The result is intended to expose semantic confounds before a larger
experiment.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Callable, Sequence

SCHEMA = "r3_exp08_titans_ablation.v1"


def _score(x: float, prev: float | None) -> float:
    return 0.0 if prev is None else max(0.0, min(1.0, abs(x - prev)))


def _series(name: str) -> list[float]:
    if name == "stable":
        return [0.0, 0.1, 0.0, 0.1, 0.0, 0.1, 0.0, 0.1]
    if name == "switch":
        return [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    if name == "noisy_tv":
        return [0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0]
    if name == "reversal":
        return [1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0]
    raise KeyError(name)


def titans(xs: Sequence[float]) -> list[float]:
    m, s, prev = 0.0, 0.0, None
    out: list[float] = []
    for x in xs:
        q = _score(float(x), prev)
        eta, theta, alpha = 0.95 - 0.60 * q, 0.10 + 0.50 * q, 0.05 + 0.70 * q
        grad = m - float(x)
        s = eta * s - theta * grad
        m = (1.0 - alpha) * m + s
        out.append(m)
        prev = float(x)
    return out


def ema(xs: Sequence[float], beta: float = 0.8) -> list[float]:
    state = 0.0
    out: list[float] = []
    for x in xs:
        state = beta * state + (1.0 - beta) * float(x)
        out.append(state)
    return out


def ttt(xs: Sequence[float], lr: float = 0.2) -> list[float]:
    # Test-time training style update with no independent forget gate.
    w = 0.0
    out: list[float] = []
    for x in xs:
        w -= lr * (w - float(x))
        out.append(w)
    return out


def fwp(xs: Sequence[float], beta: float = 0.2) -> list[float]:
    # Scalar delta-rule fast-weight write: beta*(v - current prediction).
    w = 0.0
    out: list[float] = []
    for x in xs:
        w += beta * (float(x) - w)
        out.append(w)
    return out


def compressive(xs: Sequence[float], window: int = 3) -> list[float]:
    # FIFO short memory plus a mean compressed memory.  No gradient update.
    short: list[float] = []
    compressed = 0.0
    out: list[float] = []
    for x in xs:
        short.append(float(x))
        if len(short) > window:
            compressed = sum(short[:-window]) / len(short[:-window])
            short = short[-window:]
        out.append(sum(short) / len(short) if short else compressed)
    return out


ARMS: dict[str, Callable[[Sequence[float]], list[float]]] = {
    "titans": titans,
    "ema": ema,
    "ttt": ttt,
    "fwp_delta": fwp,
    "compressive": compressive,
}


def _mse(a: Sequence[float], b: Sequence[float]) -> float:
    return sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)) / max(1, len(a))


def run(seed: int = 20261231) -> dict[str, object]:
    # Seed is recorded for replay.  The fixture itself is deterministic and
    # deliberately does not sample random values.
    scenarios: list[dict[str, object]] = []
    for name in ("stable", "switch", "noisy_tv", "reversal"):
        xs = _series(name)
        rows: list[dict[str, object]] = []
        for arm, fn in ARMS.items():
            pred = fn(xs)
            rows.append({
                "scenario": name,
                "arm": arm,
                "n": len(xs),
                "mse_to_input": _mse(pred, xs),
                "switch_or_reversal_tail_mse": _mse(pred[-3:], xs[-3:]),
                "update_count": len(xs),
                "read_count": len(xs),
                "cost_units": 2 * len(xs),
            })
        scenarios.extend(rows)
    payload = {"schema": SCHEMA, "seed": int(seed), "scenarios": scenarios,
               "status": "PARTIAL", "evidence": "synthetic_semantic_ablation"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["result_hash"] = hashlib.sha256(encoded).hexdigest()
    return payload


def write_report(output: Path, seed: int = 20261231) -> dict[str, object]:
    output.mkdir(parents=True, exist_ok=True)
    report = run(seed)
    with (output / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    with (output / "ablation.csv").open("w", newline="", encoding="utf-8") as f:
        rows = report["scenarios"]
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=Path(__file__).with_name("exp08_titans_ablation_results"))
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()
    report = write_report(args.output_dir, args.seed)
    print(json.dumps({"schema": report["schema"], "status": report["status"],
                      "rows": len(report["scenarios"]), "result_hash": report["result_hash"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
