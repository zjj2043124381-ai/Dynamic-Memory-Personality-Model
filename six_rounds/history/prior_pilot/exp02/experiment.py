"""Round-4 experiment 02: decision labels and calibration under read/skip cost.

This module is deliberately self-contained and standard-library only.  It uses a
synthetic, decision-time observable cue and writes a counterfactual ledger for
both actions.  No target outcome is exposed to a policy at decision time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


STATUS = "PARTIAL"
BLOCKED_REASONS = [
    "synthetic_only_no_real_retrieval_runtime",
    "no_human_or_service_internal_memory_outcome",
]
SEED = 20261231
BUDGET_PER_CASE = 1
COST_PER_READ = 0.25
BIN_COUNT = 12


@dataclass(frozen=True)
class Case:
    case_id: int
    split: str
    need: bool
    gain: float
    harm: float
    cue: float
    read_cost: float = COST_PER_READ

    @property
    def read_utility(self) -> float:
        return (self.gain if self.need else -self.harm) - self.read_cost

    @property
    def skip_utility(self) -> float:
        return 0.0

    @property
    def oracle_action(self) -> str:
        return "read" if self.read_utility > self.skip_utility else "skip"

    @property
    def oracle_label(self) -> int:
        return int(self.oracle_action == "read")


@dataclass(frozen=True)
class DynamicQModel:
    # Each bin stores a smoothed probability of an oracle read and the mean
    # observed net read utility in the training partition.
    edges: tuple[float, ...]
    p_read: tuple[float, ...]
    mean_q: tuple[float, ...]
    prior_p: float
    prior_q: float

    def bin_index(self, cue: float) -> int:
        for i, edge in enumerate(self.edges):
            if cue < edge:
                return i
        return len(self.edges)

    def score(self, cue: float) -> float:
        return self.mean_q[self.bin_index(cue)]

    def probability(self, cue: float, temperature: float = 0.35) -> float:
        q = self.score(cue)
        z = max(-40.0, min(40.0, q / temperature))
        return 1.0 / (1.0 + math.exp(-z))

    def probability_read_label(self, cue: float) -> float:
        return self.p_read[self.bin_index(cue)]


def _sigmoid(z: float) -> float:
    z = max(-40.0, min(40.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def generate_cases(n: int = 2400, seed: int = SEED, train_fraction: float = 0.5) -> list[Case]:
    """Generate fixed synthetic cases with a noisy decision-time cue.

    `need`, `gain`, and `harm` are latent outcomes.  A policy receives only
    `cue`; the ledger records all latent values after the policy is run.
    """
    if n < 20:
        raise ValueError("n must be at least 20")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be in (0, 1)")
    rng = random.Random(seed)
    rows: list[Case] = []
    train_cut = int(n * train_fraction)
    # Shuffle split assignment independently of generated values to avoid any
    # ordering artifact while retaining exact replay from one seed.
    split_ids = list(range(n))
    rng.shuffle(split_ids)
    train_ids = set(split_ids[:train_cut])
    for i in range(n):
        # Mixture keeps both positive and negative net-value decisions.
        need = rng.random() < 0.52
        if need:
            gain = rng.uniform(0.70, 1.95)
            harm = rng.uniform(0.20, 0.80)
            latent = 1.0
        else:
            gain = rng.uniform(0.20, 0.80)
            harm = rng.uniform(0.35, 1.75)
            latent = -1.0
        # Cue is available before reading.  It is intentionally noisy and only
        # partially predicts whether read utility exceeds skip utility.
        cue = 0.82 * latent + 0.45 * (gain - 0.95) - 0.35 * (harm - 0.75)
        cue += rng.gauss(0.0, 0.88)
        rows.append(
            Case(
                case_id=i,
                split="train" if i in train_ids else "test",
                need=need,
                gain=round(gain, 8),
                harm=round(harm, 8),
                cue=round(cue, 8),
            )
        )
    return rows


def fit_dynamic_q(cases: Sequence[Case], bins: int = BIN_COUNT) -> DynamicQModel:
    """Fit a binned Q estimate from training cases only.

    Laplace smoothing prevents empty bins from yielding infinite confidence.
    The fit target is the observed read utility and the oracle read indicator
    from prior cases.  Neither target is passed to `decide` at run time.
    """
    train = [c for c in cases if c.split == "train"]
    if not train:
        raise ValueError("at least one training case is required")
    cues = [c.cue for c in train]
    lo = min(cues)
    hi = max(cues)
    if math.isclose(lo, hi):
        edges = tuple(lo for _ in range(bins - 1))
    else:
        step = (hi - lo) / bins
        edges = tuple(lo + step * (i + 1) for i in range(bins - 1))
    counts = [0] * bins
    reads = [0] * bins
    q_sums = [0.0] * bins
    for c in train:
        # The final bin is selected when cue >= last edge.
        idx = 0
        while idx < len(edges) and c.cue >= edges[idx]:
            idx += 1
        counts[idx] += 1
        reads[idx] += c.oracle_label
        q_sums[idx] += c.read_utility - c.skip_utility
    prior_p = sum(c.oracle_label for c in train) / len(train)
    prior_q = sum(c.read_utility for c in train) / len(train)
    p_values: list[float] = []
    q_values: list[float] = []
    for count, read_count, q_sum in zip(counts, reads, q_sums):
        # Beta(1,1) smoothing and a prior-shrinkage utility estimate.
        p_values.append((read_count + 1.0) / (count + 2.0))
        q_values.append((q_sum + prior_q) / (count + 1.0))
    return DynamicQModel(tuple(edges), tuple(p_values), tuple(q_values), prior_p, prior_q)


def fit_isotonic_calibrator(cases: Sequence[Case], model: DynamicQModel) -> tuple[tuple[float, float], ...]:
    """Fit a tiny pool-adjacent-violators calibrator on training scores.

    Returns `(raw_probability, calibrated_probability)` knots.  This is used
    only for calibration reporting.  The dynamic-Q action itself is determined
    by the estimated Q value, so calibration cannot leak test outcomes.
    """
    train_rows = sorted(
        ((model.probability(c.cue), float(c.oracle_label)) for c in cases if c.split == "train"),
        key=lambda x: x[0],
    )
    if not train_rows:
        raise ValueError("at least one training case is required")
    # Aggregate identical raw scores before PAV. Dynamic-Q is binned, so this
    # keeps the calibration report compact and gives tied scores one outcome
    # rate instead of arbitrary within-tie ordering.
    grouped: list[list[float]] = []  # [weight, sum_y, lo_p, hi_p]
    for p, y in train_rows:
        if grouped and math.isclose(grouped[-1][2], p, rel_tol=0.0, abs_tol=1e-12):
            grouped[-1][0] += 1.0
            grouped[-1][1] += y
            grouped[-1][3] = p
        else:
            grouped.append([1.0, y, p, p])
    # Each group starts as a block. PAV merges blocks violating monotonicity.
    blocks = grouped
    i = 1
    while i < len(blocks):
        left = blocks[i - 1][1] / blocks[i - 1][0]
        right = blocks[i][1] / blocks[i][0]
        if left <= right:
            i += 1
            continue
        a = blocks.pop(i)
        b = blocks.pop(i - 1)
        blocks.insert(i - 1, [a[0] + b[0], a[1] + b[1], b[2], a[3]])
        i = max(1, i - 1)
    knots = [(b[3], b[1] / b[0]) for b in blocks]
    return tuple(knots)


def calibrated_probability(raw: float, knots: Sequence[tuple[float, float]]) -> float:
    if not knots:
        return raw
    for upper, value in knots:
        if raw <= upper:
            return max(0.0, min(1.0, value))
    return max(0.0, min(1.0, knots[-1][1]))


def decide(case: Case, strategy: str, model: DynamicQModel | None = None) -> tuple[str, float, float]:
    """Return `(action, p_read, q_estimate)` from decision-time inputs only."""
    if strategy == "always_read":
        return "read", 1.0, case.read_utility
    if strategy == "never_read":
        return "skip", 0.0, 0.0
    if strategy == "oracle":
        return case.oracle_action, float(case.oracle_label), case.read_utility - case.skip_utility
    if strategy == "dynamic_q":
        if model is None:
            raise ValueError("dynamic_q requires a fitted model")
        q = model.score(case.cue)
        p = model.probability(case.cue)
        return ("read" if q > 0.0 else "skip"), p, q
    raise ValueError(f"unknown strategy: {strategy}")


def decision_label(oracle_action: str, chosen_action: str) -> str:
    if oracle_action == "read" and chosen_action == "skip":
        return "false_forgetting"
    if oracle_action == "skip" and chosen_action == "read":
        return "false_restore"
    if oracle_action == "read":
        return "correct_read"
    return "correct_skip"


def _ece(rows: Sequence[Mapping[str, Any]], bins: int = 10) -> float:
    if not rows:
        return float("nan")
    groups = [[] for _ in range(bins)]
    for row in rows:
        p = max(0.0, min(1.0, float(row["p_read"])))
        idx = min(bins - 1, int(p * bins))
        groups[idx].append(row)
    total = len(rows)
    ece = 0.0
    for group in groups:
        if not group:
            continue
        conf = sum(float(r["p_read"]) for r in group) / len(group)
        freq = sum(int(r["oracle_label"]) for r in group) / len(group)
        ece += (len(group) / total) * abs(conf - freq)
    return ece


def _brier(rows: Sequence[Mapping[str, Any]]) -> float:
    if not rows:
        return float("nan")
    return sum((float(r["p_read"]) - int(r["oracle_label"])) ** 2 for r in rows) / len(rows)


def run_strategy(
    cases: Sequence[Case],
    strategy: str,
    model: DynamicQModel | None = None,
    calibrator: Sequence[tuple[float, float]] | None = None,
    budget: int = BUDGET_PER_CASE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if budget != 1:
        raise ValueError("this experiment fixes one read slot per case (budget=1)")
    ledger: list[dict[str, Any]] = []
    for case in cases:
        action, p_read, q_est = decide(case, strategy, model)
        if strategy == "dynamic_q" and calibrator:
            p_report = calibrated_probability(p_read, calibrator)
        else:
            p_report = p_read
        if action == "read" and budget < 1:
            action = "skip"
        chosen_u = case.read_utility if action == "read" else case.skip_utility
        alt_action = "skip" if action == "read" else "read"
        alt_u = case.skip_utility if action == "read" else case.read_utility
        label = decision_label(case.oracle_action, action)
        ff_cost = max(case.read_utility - case.skip_utility, 0.0) if label == "false_forgetting" else 0.0
        fr_cost = max(case.skip_utility - case.read_utility, 0.0) if label == "false_restore" else 0.0
        ledger.append(
            {
                "case_id": case.case_id,
                "split": case.split,
                "strategy": strategy,
                "budget": budget,
                "reads_used": int(action == "read"),
                "observable": {"cue": case.cue},
                "q_estimate": round(q_est, 10),
                "p_read": round(p_report, 10),
                "raw_p_read": round(p_read, 10),
                "chosen_action": action,
                "alternate_action": alt_action,
                "chosen_utility": round(chosen_u, 10),
                "counterfactual_utility": round(alt_u, 10),
                "oracle_action": case.oracle_action,
                "oracle_label": case.oracle_label,
                "decision_label": label,
                "false_forgetting_cost": round(ff_cost, 10),
                "false_restore_cost": round(fr_cost, 10),
                "regret": round(case.read_utility - chosen_u if case.oracle_action == "read" else case.skip_utility - chosen_u, 10),
                "read_cost": case.read_cost,
            }
        )
    test_rows = [r for r in ledger if r["split"] == "test"]
    rows = test_rows if test_rows else ledger
    counts = {label: sum(r["decision_label"] == label for r in rows) for label in ("correct_read", "correct_skip", "false_forgetting", "false_restore")}
    n = len(rows)
    summary = {
        "strategy": strategy,
        "n": n,
        "reads": sum(r["reads_used"] for r in rows),
        "read_rate": sum(r["reads_used"] for r in rows) / n if n else float("nan"),
        "mean_utility": sum(r["chosen_utility"] for r in rows) / n if n else float("nan"),
        "mean_regret": sum(r["regret"] for r in rows) / n if n else float("nan"),
        "false_forgetting_rate": counts["false_forgetting"] / n if n else float("nan"),
        "false_restore_rate": counts["false_restore"] / n if n else float("nan"),
        "false_forgetting_cost": sum(r["false_forgetting_cost"] for r in rows) / n if n else float("nan"),
        "false_restore_cost": sum(r["false_restore_cost"] for r in rows) / n if n else float("nan"),
        "counts": counts,
        "brier": _brier(rows),
        "ece_10": _ece(rows, 10),
        "budget_per_case": budget,
    }
    return ledger, summary


def canonical_hash(rows: Iterable[Mapping[str, Any]]) -> str:
    payload = "\n".join(json.dumps(dict(r), sort_keys=True, separators=(",", ":"), ensure_ascii=True) for r in rows).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def run_experiment(
    out_dir: str | Path,
    n: int = 2400,
    seed: int = SEED,
    budget: int = BUDGET_PER_CASE,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cases = generate_cases(n=n, seed=seed)
    model = fit_dynamic_q(cases)
    knots = fit_isotonic_calibrator(cases, model)
    all_ledger: list[dict[str, Any]] = []
    summaries: dict[str, dict[str, Any]] = {}
    for strategy in ("always_read", "never_read", "dynamic_q", "oracle"):
        ledger, summary = run_strategy(cases, strategy, model=model, calibrator=knots, budget=budget)
        all_ledger.extend(ledger)
        summaries[strategy] = summary
    # A separate calibrated probability report for dynamic-Q.  Actions remain
    # the raw Q policy so calibration does not alter the decision comparison.
    dynamic_rows = [r for r in all_ledger if r["strategy"] == "dynamic_q" and r["split"] == "test"]
    summaries["dynamic_q"]["calibrated_probability_brier"] = _brier(dynamic_rows)
    summaries["dynamic_q"]["calibrator_knots"] = [[round(a, 10), round(b, 10)] for a, b in knots]
    ledger_path = out / "counterfactual_ledger.jsonl"
    with ledger_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in all_ledger:
            f.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")
    case_rows = [
        {
            "case_id": c.case_id,
            "split": c.split,
            "observable": {"cue": c.cue},
            # Latent fields are kept in a separate audit file and are never
            # included in a policy's observable input.
            "latent": {
                "need": c.need,
                "gain": c.gain,
                "harm": c.harm,
                "read_utility": round(c.read_utility, 10),
                "skip_utility": c.skip_utility,
                "oracle_action": c.oracle_action,
            },
        }
        for c in cases
    ]
    with (out / "case_audit.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in case_rows:
            f.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")
    summary = {
        "experiment": "r4_exp02_false_forgetting_restore_calibration",
        "status": STATUS,
        "blocked_reasons": BLOCKED_REASONS,
        "synthetic_only": True,
        "seed": seed,
        "n_cases": n,
        "train_cases": sum(c.split == "train" for c in cases),
        "test_cases": sum(c.split == "test" for c in cases),
        "budget_per_case": budget,
        "read_cost": COST_PER_READ,
        "strategies": summaries,
        "ledger_sha256": canonical_hash(all_ledger),
        "policy_observable_fields": ["cue"],
        "forbidden_decision_fields": ["need", "gain", "harm", "read_utility", "oracle_action", "oracle_label"],
    }
    with (out / "summary.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2, sort_keys=True, ensure_ascii=True)
        f.write("\n")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--n", type=int, default=2400)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--budget", type=int, default=BUDGET_PER_CASE)
    args = parser.parse_args(argv)
    summary = run_experiment(args.out, n=args.n, seed=args.seed, budget=args.budget)
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

