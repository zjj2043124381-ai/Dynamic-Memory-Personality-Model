"""Per-person risk and service-floor evaluation for round-four experiment 05.

The evaluator treats a policy as a matrix whose rows are people and whose
columns are repeated service opportunities.  A row is reduced to a per-person
mean unless a risk measure that uses the trajectory is requested.  This keeps
population averages from hiding one person's outcome.

Losses are lower-is-better.  Utilities are higher-is-better.  ``coverage`` is
served people divided by all people.  ``floor_coverage`` additionally requires
the utility service floor.  The service-floor metric itself is the minimum
per-person utility, including unserved people, so an unserved person cannot be
silently dropped from the guarantee.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "r4_exp05_per_person_risk.v1"
DEFAULT_TAIL_ALPHA = 0.20


def _is_seq(x: Any) -> bool:
    return not isinstance(x, (str, bytes)) and hasattr(x, "__iter__")


def _finite(x: Any, name: str) -> float:
    try:
        value = float(x)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite numbers") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must contain finite numbers")
    return value


def _rows(values: Any, name: str) -> list[list[float]]:
    """Convert P or P x T values to a nonempty list of finite rows."""
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a one- or two-dimensional sequence")
    try:
        outer = list(values)
    except TypeError as exc:
        raise TypeError(f"{name} must be a one- or two-dimensional sequence") from exc
    if not outer:
        raise ValueError(f"{name} must contain at least one person")
    result: list[list[float]] = []
    for i, item in enumerate(outer):
        if _is_seq(item):
            row = list(item)
            if not row:
                raise ValueError(f"{name}[{i}] must contain at least one period")
        else:
            row = [item]
        result.append([_finite(v, f"{name}[{i}]") for v in row])
    width = len(result[0])
    if any(len(row) != width for row in result):
        raise ValueError(f"{name} must have equal periods per person")
    return result


def _means(rows: Sequence[Sequence[float]]) -> list[float]:
    return [math.fsum(row) / len(row) for row in rows]


def _broadcast(value: Any, n: int, name: str) -> list[float]:
    if _is_seq(value):
        out = list(value)
        if len(out) != n:
            raise ValueError(f"{name} must have length {n}")
        return [_finite(v, name) for v in out]
    return [_finite(value, name)] * n


def _bools(value: Any, n: int) -> list[bool]:
    if value is None:
        return [True] * n
    if isinstance(value, (str, bytes)):
        raise TypeError("served must be a sequence of booleans")
    out = list(value)
    if len(out) != n:
        raise ValueError(f"served must have length {n}")
    return [bool(v) for v in out]


def quantile(values: Iterable[float], q: float) -> float:
    """Linear-interpolated quantile, with q in [0, 1]."""
    vals = sorted(_finite(v, "values") for v in values)
    if not vals:
        raise ValueError("values must be nonempty")
    q = _finite(q, "q")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    if len(vals) == 1:
        return vals[0]
    index = q * (len(vals) - 1)
    lo = int(math.floor(index))
    hi = int(math.ceil(index))
    if lo == hi:
        return vals[lo]
    weight = index - lo
    return vals[lo] * (1.0 - weight) + vals[hi] * weight


def cvar(values: Iterable[float], alpha: float = DEFAULT_TAIL_ALPHA) -> float:
    """Expected upper-tail loss over the worst ``alpha`` fraction.

    The finite-sample convention takes ``ceil(alpha * n)`` largest values.
    This is auditable and avoids assigning a fractional person to a tail.
    """
    vals = sorted((_finite(v, "values") for v in values), reverse=True)
    if not vals:
        raise ValueError("values must be nonempty")
    alpha = _finite(alpha, "alpha")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    count = max(1, int(math.ceil(alpha * len(vals))))
    return math.fsum(vals[:count]) / count


def _row_risk(rows: Sequence[Sequence[float]], measure: str, alpha: float) -> list[float]:
    if measure == "mean":
        return _means(rows)
    if measure == "max":
        return [max(row) for row in rows]
    if measure == "cvar":
        return [cvar(row, alpha) for row in rows]
    raise ValueError("risk_measure must be 'mean', 'max', or 'cvar'")


@dataclass(frozen=True)
class PolicyMetrics:
    name: str
    n_people: int
    periods: int
    mean_loss: float
    mean_utility: float
    worst_individual_loss: float
    loss_q95: float
    cvar_loss: float
    worst_individual_utility: float
    coverage: float
    floor_coverage: float
    service_floor: float
    service_floor_target: float | None
    risk_measure: str
    tail_alpha: float
    risk_limit: float | None
    risk_violations: int
    floor_violations: int
    feasible: bool
    person_loss: tuple[float, ...]
    person_risk: tuple[float, ...]
    person_utility: tuple[float, ...]
    served: tuple[bool, ...]

    @property
    def tail_risk(self) -> float:
        return self.cvar_loss

    @property
    def worst_loss(self) -> float:
        return self.worst_individual_loss

    @property
    def average_utility(self) -> float:
        return self.mean_utility

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out.update({
            "tail_risk": self.tail_risk,
            "worst_loss": self.worst_loss,
            "average_utility": self.average_utility,
        })
        return out


def evaluate_policy(
    losses: Any,
    utilities: Any | None = None,
    *,
    name: str = "policy",
    served: Any | None = None,
    risk_limit: Any | None = None,
    service_floor: float | None = None,
    risk_measure: str = "mean",
    tail_alpha: float = DEFAULT_TAIL_ALPHA,
) -> PolicyMetrics:
    """Evaluate population and per-person constraints for one policy.

    ``risk_limit`` can be a scalar or one limit per person.  A person violates
    the risk constraint when their selected risk measure exceeds the limit.
    ``service_floor`` is a lower utility bound checked for every person.
    """
    loss_rows = _rows(losses, "losses")
    utility_rows = _rows(utilities, "utilities") if utilities is not None else [[1.0 - v for v in row] for row in loss_rows]
    if len(utility_rows) != len(loss_rows) or any(len(a) != len(b) for a, b in zip(loss_rows, utility_rows)):
        raise ValueError("losses and utilities must have the same shape")
    n, periods = len(loss_rows), len(loss_rows[0])
    served_flags = _bools(served, n)
    person_loss = _means(loss_rows)
    person_utility = _means(utility_rows)
    person_risk = _row_risk(loss_rows, risk_measure, tail_alpha)
    risk_limits = None if risk_limit is None else _broadcast(risk_limit, n, "risk_limit")
    risk_violations = 0 if risk_limits is None else sum(r > lim + 1e-12 for r, lim in zip(person_risk, risk_limits))
    floor_violations = 0 if service_floor is None else sum(u < float(service_floor) - 1e-12 for u in person_utility)
    floor_target = None if service_floor is None else _finite(service_floor, "service_floor")
    if floor_target is not None:
        floor_coverage = sum(s and u >= floor_target - 1e-12 for s, u in zip(served_flags, person_utility)) / n
    else:
        floor_coverage = sum(served_flags) / n
    feasible = risk_violations == 0 and floor_violations == 0
    limit_scalar = None
    if risk_limits is not None and all(abs(x - risk_limits[0]) <= 1e-12 for x in risk_limits):
        limit_scalar = risk_limits[0]
    return PolicyMetrics(
        name=str(name), n_people=n, periods=periods,
        mean_loss=math.fsum(person_loss) / n,
        mean_utility=math.fsum(person_utility) / n,
        worst_individual_loss=max(person_loss),
        loss_q95=quantile(person_loss, 0.95),
        cvar_loss=cvar(person_loss, tail_alpha),
        worst_individual_utility=min(person_utility),
        coverage=sum(served_flags) / n,
        floor_coverage=floor_coverage,
        service_floor=min(person_utility),
        service_floor_target=floor_target,
        risk_measure=risk_measure,
        tail_alpha=float(tail_alpha),
        risk_limit=limit_scalar,
        risk_violations=int(risk_violations),
        floor_violations=int(floor_violations),
        feasible=bool(feasible),
        person_loss=tuple(person_loss), person_risk=tuple(person_risk),
        person_utility=tuple(person_utility), served=tuple(served_flags),
    )


def select_policy(
    policies: Mapping[str, Mapping[str, Any] | Any],
    *,
    risk_limit: Any | None = None,
    service_floor: float | None = None,
    risk_measure: str = "mean",
    tail_alpha: float = DEFAULT_TAIL_ALPHA,
) -> tuple[PolicyMetrics, list[PolicyMetrics]]:
    """Choose highest-average-utility feasible policy with tail-risk tie-breaks."""
    metrics: list[PolicyMetrics] = []
    for name, spec in policies.items():
        if isinstance(spec, Mapping):
            kwargs = dict(spec)
            losses = kwargs.pop("losses")
            utilities = kwargs.pop("utilities", None)
            served = kwargs.pop("served", None)
            if kwargs:
                raise TypeError(f"unknown policy fields for {name}: {sorted(kwargs)}")
        else:
            losses, utilities, served = spec, None, None
        metrics.append(evaluate_policy(
            losses, utilities, name=name, served=served,
            risk_limit=risk_limit, service_floor=service_floor,
            risk_measure=risk_measure, tail_alpha=tail_alpha,
        ))
    feasible = [m for m in metrics if m.feasible]
    if not feasible:
        raise ValueError("no policy satisfies the per-person risk and service-floor constraints")
    chosen = min(feasible, key=lambda m: (-m.mean_utility, m.cvar_loss, m.worst_individual_loss, m.name))
    return chosen, metrics


def compare_policies(metrics: Sequence[PolicyMetrics], reference: str | None = None) -> list[dict[str, Any]]:
    """Serialize metrics and deltas from a named or first policy."""
    if not metrics:
        return []
    ref = next((m for m in metrics if m.name == reference), metrics[0])
    rows: list[dict[str, Any]] = []
    for m in metrics:
        row = m.as_dict()
        row.update({
            "reference": ref.name,
            "delta_mean_utility": m.mean_utility - ref.mean_utility,
            "delta_cvar_loss": m.cvar_loss - ref.cvar_loss,
            "delta_worst_loss": m.worst_individual_loss - ref.worst_individual_loss,
            "delta_coverage": m.coverage - ref.coverage,
            "delta_floor_coverage": m.floor_coverage - ref.floor_coverage,
        })
        rows.append(row)
    return rows


def synthetic_policies() -> dict[str, dict[str, Any]]:
    """Return deterministic policies with an average-vs-tail-risk trade-off."""
    average_means = [0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.95]
    protected_means = [0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42]
    # Four opportunities per person.  Offsets sum to zero, preserving the
    # declared person means while making trajectory-level CVaR testable.
    offsets = (-0.03, 0.01, 0.02, 0.00)
    def trajectories(means: Sequence[float]) -> list[list[float]]:
        return [[max(0.0, min(1.5, m + d)) for d in offsets] for m in means]
    mean_loss = trajectories(average_means)
    protected_loss = trajectories(protected_means)
    # A coverage-limited policy serves only the ten easiest people.  Unserved
    # rows retain a loss/utility record and therefore still count against the
    # floor, preventing coverage from being conflated with success.
    limited_means = [0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.26, 1.0, 1.0]
    limited_loss = trajectories(limited_means)
    return {
        "mean_optimal": {"losses": mean_loss, "utilities": [[1.0 - x for x in row] for row in mean_loss]},
        "tail_protected": {"losses": protected_loss, "utilities": [[1.0 - x for x in row] for row in protected_loss]},
        "coverage_limited": {
            "losses": limited_loss,
            "utilities": [[1.0 - x for x in row] for row in limited_loss],
            "served": [True] * 10 + [False, False],
        },
    }


def run_experiment(output_dir: str | Path) -> dict[str, Any]:
    """Run the frozen first-round synthetic comparison and write artifacts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    policies = synthetic_policies()
    chosen, metrics = select_policy(
        policies, risk_limit=0.60, service_floor=0.50,
        risk_measure="mean", tail_alpha=DEFAULT_TAIL_ALPHA,
    )
    rows = compare_policies(metrics, reference="mean_optimal")
    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "title": "Round-four experiment 05: per-person risk constraints",
        "design": {
            "people": 12, "periods": 4,
            "loss_direction": "lower is better",
            "utility_direction": "higher is better",
            "risk_measure": "per-person mean loss",
            "risk_limit": 0.60,
            "service_floor": 0.50,
            "tail_alpha": DEFAULT_TAIL_ALPHA,
            "coverage": "served people / all people",
            "floor_coverage": "served people meeting utility floor / all people",
            "cvar": "mean of ceil(alpha*n) largest person losses",
            "selection": "max mean utility among feasible policies, then min CVaR and worst loss",
            "synthetic": True,
            "interpretation": "This is a deterministic design check, not a claim about an external population.",
        },
        "chosen_policy": chosen.name,
        "policies": rows,
        "checks": {
            "chosen_is_feasible": chosen.feasible,
            "mean_optimal_has_risk_or_floor_violation": not metrics[0].feasible,
            "chosen_has_no_risk_violations": chosen.risk_violations == 0,
            "chosen_has_no_floor_violations": chosen.floor_violations == 0,
            "tail_risk_reduced_vs_mean_optimal": chosen.cvar_loss < metrics[0].cvar_loss,
            "worst_loss_reduced_vs_mean_optimal": chosen.worst_individual_loss < metrics[0].worst_individual_loss,
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    fields = ["name", "n_people", "periods", "mean_loss", "mean_utility", "worst_individual_loss", "loss_q95", "cvar_loss", "tail_risk", "worst_individual_utility", "coverage", "floor_coverage", "service_floor", "service_floor_target", "risk_measure", "tail_alpha", "risk_limit", "risk_violations", "floor_violations", "feasible", "reference", "delta_mean_utility", "delta_cvar_loss", "delta_worst_loss", "delta_coverage", "delta_floor_coverage"]
    with (out / "policy_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})
    with (out / "per_person.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["policy", "person", "loss_mean", "risk", "utility_mean", "served", "risk_limit", "service_floor", "risk_violation", "floor_violation"])
        writer.writeheader()
        for m in metrics:
            limit = m.risk_limit
            for i, (loss, risk, utility, is_served) in enumerate(zip(m.person_loss, m.person_risk, m.person_utility, m.served), 1):
                writer.writerow({"policy": m.name, "person": i, "loss_mean": loss, "risk": risk, "utility_mean": utility, "served": is_served, "risk_limit": limit, "service_floor": m.service_floor_target, "risk_violation": bool(limit is not None and risk > limit + 1e-12), "floor_violation": bool(m.service_floor_target is not None and utility < m.service_floor_target - 1e-12)})
    digest = hashlib.sha256()
    for path in (out / "policy_metrics.csv", out / "per_person.csv"):
        digest.update(path.name.encode("utf-8")); digest.update(path.read_bytes())
    summary["csv_artifacts_sha256"] = digest.hexdigest()
    summary["artifact_sha256"] = digest.hexdigest()
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).with_name("results"))
    args = parser.parse_args()
    summary = run_experiment(args.output_dir)
    print(json.dumps({"schema": summary["schema"], "chosen_policy": summary["chosen_policy"], "all_checks_pass": all(summary["checks"].values()), "artifact_sha256": summary["artifact_sha256"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
