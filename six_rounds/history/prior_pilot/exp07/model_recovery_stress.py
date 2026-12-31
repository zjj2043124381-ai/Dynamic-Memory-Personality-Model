#!/usr/bin/env python3
"""Experiment 7: synthetic model/parameter recovery under stress.

This fixture deliberately stays synthetic.  It exercises a small D0--D7 model
family under long delays and choice inertia, evaluates participant holdout, and
checks whether a fitted model distinguishes a delay/inertia intervention using
counterfactual one-step probabilities.  The outputs are diagnostic and keep
PARTIAL/BLOCKED gates because no real participants or validated intervention
labels are available.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Iterable, Sequence

MODELS = (
    "D0_no_memory",
    "D1_shared_exp",
    "D2_person_exp",
    "D3_two_timescale",
    "D4_context_retrieval",
    "D5_full_dmpm",
    "D6_misspecified",
    "D7_chameleon",
)
CONDITIONS = (
    "baseline",
    "long_delay",
    "choice_inertia",
    "long_delay_inertia",
    "context_switch",
    "counterfactual",
)
PARAM_NAMES = ("intercept", "memory", "context", "inertia", "delay_slope")
# Values are used only by the synthetic generator. They are not claims about
# an estimated human parameter distribution.
TRUE_PARAMS = {
    "D0_no_memory": (-0.35, 0.00, 0.00, 0.00, 0.04),
    "D1_shared_exp": (-0.45, 1.05, 0.00, 0.00, 0.04),
    "D2_person_exp": (-0.45, 0.75, 0.00, 0.00, 0.04),
    "D3_two_timescale": (-0.55, 0.90, 0.60, 0.00, 0.04),
    "D4_context_retrieval": (-0.45, 0.90, 0.85, 0.00, 0.04),
    "D5_full_dmpm": (-0.60, 0.75, 0.55, 0.65, 0.06),
    "D6_misspecified": (-0.40, 0.80, 0.45, 0.20, 0.05),
    "D7_chameleon": (-0.30, 0.90, 0.60, 0.50, 0.05),
}
# A compact grid keeps the pressure matrix reproducible on a laptop.
# A deliberately small grid keeps this first-round stress run auditable and
# repeatable. It is a recovery diagnostic, not a production optimizer.
GRID_B = (-1.0, -0.25, 0.5)
GRID_A = (0.0, 0.75, 1.5)
GRID_C = (0.0, 0.75)
GRID_D = (0.0, 0.60)
GRID_E = (0.0, 0.06)


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def safe_nll(probs: Sequence[float], ys: Sequence[int]) -> float:
    total = 0.0
    for p, y in zip(probs, ys):
        p = min(max(p, 1.0e-9), 1.0 - 1.0e-9)
        total -= math.log(p if y else 1.0 - p)
    return total


def condition_settings(condition: str) -> tuple[float, float]:
    """Return delay and inertia indicator for a condition."""
    if condition == "long_delay":
        return 12.0, 0.0
    if condition == "choice_inertia":
        return 1.0, 1.0
    if condition in ("long_delay_inertia", "counterfactual"):
        return 12.0, 1.0
    return 1.0, 0.0


def make_features(rng: random.Random, condition: str, steps: int) -> list[dict[str, float]]:
    delay, inertia = condition_settings(condition)
    previous_cue = 0.0
    context = 0
    out: list[dict[str, float]] = []
    for t in range(steps):
        # Context changes are held out from some training trajectories.
        if condition == "context_switch" and t in (steps // 3, (2 * steps) // 3):
            context = 1 - context
        if condition in ("counterfactual", "long_delay_inertia") and t == steps // 2:
            context = 1 - context
        cue = rng.uniform(-1.0, 1.0)
        recent = 0.70 * previous_cue + 0.30 * cue
        surprise = abs(cue - previous_cue)
        out.append({
            "trial": float(t),
            "cue": cue,
            "recent": recent,
            "surprise": surprise,
            "context": float(context),
            "delay": delay,
            "inertia_active": inertia,
        })
        previous_cue = cue
    return out


def latent_probability(
    model: str,
    x: dict[str, float],
    state: dict[str, float],
    params: Sequence[float],
    person_gain: float,
    *,
    override_delay: float | None = None,
    override_inertia: float | None = None,
) -> float:
    b, a, c, d, e = params
    recent = x["recent"]
    context = x["context"]
    fast = state["fast"]
    slow = state["slow"]
    previous_choice = state["previous_choice"]
    inertia_active = x["inertia_active"] if override_inertia is None else override_inertia
    delay = x["delay"] if override_delay is None else override_delay
    if model == "D0_no_memory":
        z = b + 0.15 * x["cue"]
    elif model == "D1_shared_exp":
        z = b + a * recent
    elif model == "D2_person_exp":
        z = b + a * person_gain * recent
    elif model == "D3_two_timescale":
        z = b + a * fast + c * slow
    elif model == "D4_context_retrieval":
        z = b + a * recent + c * context
    elif model == "D5_full_dmpm":
        z = b + a * fast + c * context
    elif model == "D6_misspecified":
        z = b + a * math.sqrt(max(recent + 1.0, 0.0)) + c * context
    elif model == "D7_chameleon":
        z = b + a * recent + c * context
    else:
        raise ValueError(model)
    # All generators expose delay, while only the stress-enabled conditions
    # expose a previous-choice signal. This creates an explicit intervention.
    z += d * inertia_active * previous_choice - e * delay
    return sigmoid(z)


def simulate_sequence(
    model: str,
    condition: str,
    seed: int,
    steps: int,
    participant_gain: float,
) -> dict[str, object]:
    rng = random.Random(seed)
    xs = make_features(rng, condition, steps)
    ys: list[int] = []
    p_factual: list[float] = []
    p_counterfactual: list[float] = []
    state = {"fast": 0.0, "slow": 0.0, "previous_choice": 0.0}
    params = TRUE_PARAMS[model]
    for x in xs:
        p = latent_probability(model, x, state, params, participant_gain)
        # The intervention removes delay and prior-choice coupling but preserves
        # the same factual history immediately before the choice.
        p_cf = latent_probability(
            model, x, state, params, participant_gain,
            override_delay=0.0, override_inertia=0.0,
        )
        y = int(rng.random() < p)
        ys.append(y)
        p_factual.append(p)
        p_counterfactual.append(p_cf)
        centered = float(y) - 0.5
        state["previous_choice"] = centered
        state["fast"] = 0.65 * state["fast"] + 0.35 * centered
        state["slow"] = 0.93 * state["slow"] + 0.07 * centered
    return {
        "xs": xs,
        "ys": ys,
        "p_factual": p_factual,
        "p_counterfactual": p_counterfactual,
        "participant_gain": participant_gain,
    }


def candidate_params(model: str) -> Iterable[tuple[float, float, float, float, float]]:
    """Yield a fixed low-dimensional candidate grid for fair comparisons."""
    if model == "D0_no_memory":
        for b in GRID_B:
            for e in GRID_E:
                yield (b, 0.0, 0.0, 0.0, e)
        return
    if model in ("D1_shared_exp", "D2_person_exp"):
        for b in GRID_B:
            for a in GRID_A:
                for e in GRID_E:
                    yield (b, a, 0.0, 0.0, e)
        return
    if model in ("D3_two_timescale", "D4_context_retrieval"):
        for b in GRID_B:
            for a in GRID_A:
                for c in GRID_C:
                    for e in GRID_E:
                        yield (b, a, c, 0.0, e)
        return
    for b in GRID_B:
        for a in GRID_A:
            for c in GRID_C:
                for d in GRID_D:
                    for e in GRID_E:
                        yield (b, a, c, d, e)


def candidate_probabilities(
    model: str,
    xs: Sequence[dict[str, float]],
    params: Sequence[float],
    *,
    observed_ys: Sequence[int] | None = None,
    intervention: bool = False,
) -> list[float]:
    state = {"fast": 0.0, "slow": 0.0, "previous_choice": 0.0}
    out: list[float] = []
    for i, x in enumerate(xs):
        p = latent_probability(
            model,
            x,
            state,
            params,
            1.0,
            override_delay=0.0 if intervention else None,
            override_inertia=0.0 if intervention else None,
        )
        out.append(p)
        update_y = observed_ys[i] if observed_ys is not None else int(p >= 0.5)
        centered = float(update_y) - 0.5
        state["previous_choice"] = centered
        state["fast"] = 0.65 * state["fast"] + 0.35 * centered
        state["slow"] = 0.93 * state["slow"] + 0.07 * centered
    return out


def fit_candidate(
    model: str,
    sequences: Sequence[dict[str, object]],
) -> tuple[float, tuple[float, ...]]:
    best_score = float("inf")
    best_params: tuple[float, ...] = tuple()
    for params in candidate_params(model):
        score = 0.0
        for seq in sequences:
            xs = seq["xs"]  # type: ignore[assignment]
            ys = seq["ys"]  # type: ignore[assignment]
            probs = candidate_probabilities(model, xs, params, observed_ys=ys)
            score += safe_nll(probs, ys)
        if score < best_score:
            best_score = score
            best_params = params
    return best_score, best_params


def evaluate_candidate(model: str, sequences: Sequence[dict[str, object]], params: Sequence[float]) -> float:
    score = 0.0
    for seq in sequences:
        probs = candidate_probabilities(model, seq["xs"], params, observed_ys=seq["ys"])  # type: ignore[arg-type]
        score += safe_nll(probs, seq["ys"])  # type: ignore[arg-type]
    return score


def bootstrap_ci(values: Sequence[float], seed: int, reps: int = 300) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    means = [sum(rng.choice(values) for _ in values) / len(values) for _ in range(reps)]
    means.sort()
    return means[int(0.025 * reps)], means[int(0.975 * reps)]


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run(output_dir: Path, replicates: int = 8, participants: int = 5, steps: int = 60) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    confusion_rows: list[dict[str, object]] = []
    holdout_rows: list[dict[str, object]] = []
    parameter_rows: list[dict[str, object]] = []
    counterfactual_rows: list[dict[str, object]] = []
    fit_rows: list[dict[str, object]] = []
    stress_rows: list[dict[str, object]] = []

    for ci, condition in enumerate(CONDITIONS):
        for gi, generator in enumerate(MODELS):
            for rep in range(replicates):
                sequences: list[dict[str, object]] = []
                for participant in range(participants):
                    # A stable person effect is visible to D2/D5 but is not
                    # reused across replicates, preventing accidental coupling.
                    gain = 0.75 + 0.50 * random.Random(
                        910000 + ci * 100000 + gi * 1000 + rep * 10 + participant
                    ).random()
                    sequences.append(simulate_sequence(
                        generator,
                        condition,
                        1000000 + ci * 100000 + gi * 1000 + rep * 10 + participant,
                        steps,
                        gain,
                    ))
                fits = {m: fit_candidate(m, sequences) for m in MODELS}
                winner = min(fits, key=lambda m: fits[m][0])
                for candidate, (score, params) in fits.items():
                    fit_rows.append({
                        "condition": condition,
                        "generator": generator,
                        "candidate": candidate,
                        "replicate": rep,
                        "nll": score,
                        "winner": int(candidate == winner),
                        **{f"fit_{name}": value for name, value in zip(PARAM_NAMES, params)},
                    })
                for candidate in MODELS:
                    score = fits[candidate][0]
                    confusion_rows.append({
                        "condition": condition,
                        "generator": generator,
                        "candidate": candidate,
                        "replicate": rep,
                        "nll": score,
                        "winner": int(candidate == winner),
                    })
                    true = TRUE_PARAMS[generator]
                    est = fits[candidate][1]
                    if candidate == generator and est:
                        for name, truth, estimate in zip(PARAM_NAMES, true, est):
                            parameter_rows.append({
                                "condition": condition,
                                "generator": generator,
                                "replicate": rep,
                                "parameter": name,
                                "true_value": truth,
                                "estimate": estimate,
                                "error": estimate - truth,
                                "absolute_error": abs(estimate - truth),
                            })
                # Participant holdout. Fit on all but the final participant and
                # evaluate every candidate on the untouched final trajectory.
                train, test = sequences[:-1], sequences[-1:]
                hold_fits = {m: fit_candidate(m, train) for m in MODELS}
                hold_scores = {m: evaluate_candidate(m, test, hold_fits[m][1]) for m in MODELS}
                hold_winner = min(hold_scores, key=hold_scores.get)
                for candidate in MODELS:
                    holdout_rows.append({
                        "condition": condition,
                        "generator": generator,
                        "candidate": candidate,
                        "replicate": rep,
                        "train_participants": len(train),
                        "test_participant": participants - 1,
                        "heldout_nll": hold_scores[candidate],
                        "winner": int(candidate == hold_winner),
                    })
                # Counterfactual distinction is assessed on the same factual
                # history. This avoids conflating intervention error with a
                # different random trajectory.
                if condition in ("counterfactual", "long_delay_inertia"):
                    for candidate in MODELS:
                        params = fits[candidate][1]
                        sq_errors: list[float] = []
                        effect_errors: list[float] = []
                        for seq in sequences:
                            predicted_cf = candidate_probabilities(
                                candidate, seq["xs"], params,
                                observed_ys=seq["ys"], intervention=True,
                            )
                            observed_factual = candidate_probabilities(
                                candidate, seq["xs"], params,
                                observed_ys=seq["ys"], intervention=False,
                            )
                            true_cf = seq["p_counterfactual"]
                            true_fact = seq["p_factual"]
                            for pc, pf, tc, tf in zip(predicted_cf, observed_factual, true_cf, true_fact):
                                sq_errors.append((pc - tc) ** 2)
                                effect_errors.append(((pc - pf) - (tc - tf)) ** 2)
                        counterfactual_rows.append({
                            "condition": condition,
                            "generator": generator,
                            "candidate": candidate,
                            "replicate": rep,
                            "cf_rmse": math.sqrt(mean(sq_errors)),
                            "cf_effect_rmse": math.sqrt(mean(effect_errors)),
                        })

    # Summaries by stress factor are useful when cells have different scales.
    for condition in CONDITIONS:
        rows = [r for r in confusion_rows if r["condition"] == condition]
        for generator in MODELS:
            cell = [r for r in rows if r["generator"] == generator]
            for candidate in MODELS:
                selected = [r for r in cell if r["candidate"] == candidate]
                wins = sum(int(r["winner"]) for r in selected)
                stress_rows.append({
                    "condition": condition,
                    "generator": generator,
                    "candidate": candidate,
                    "win_rate": wins / replicates,
                    "mean_nll": mean([float(r["nll"]) for r in selected]),
                })

    write_csv(output_dir / "confusion.csv", confusion_rows)
    write_csv(output_dir / "participant_holdout.csv", holdout_rows)
    write_csv(output_dir / "parameter_recovery.csv", parameter_rows)
    write_csv(output_dir / "counterfactual.csv", counterfactual_rows)
    write_csv(output_dir / "fit_rows.csv", fit_rows)
    write_csv(output_dir / "stress_summary.csv", stress_rows)

    gates = {
        "parameter_recovery": "PARTIAL",
        "model_recovery": "PARTIAL",
        "long_delay_identification": "PARTIAL",
        "choice_inertia_identification": "PARTIAL",
        "participant_holdout": "PARTIAL",
        "counterfactual_distinction": "BLOCKED",
        "external_validity": "BLOCKED",
    }
    summary = {
        "experiment": "r4_exp07_model_recovery_parameter_stress",
        "synthetic_only": True,
        "replicates_per_cell": replicates,
        "participants_per_cell": participants,
        "steps_per_participant": steps,
        "models": list(MODELS),
        "conditions": list(CONDITIONS),
        "stress_factors": ["long_delay", "choice_inertia", "participant_holdout", "counterfactual"],
        "gates": gates,
        "counts": {
            "confusion_rows": len(confusion_rows),
            "holdout_rows": len(holdout_rows),
            "parameter_rows": len(parameter_rows),
            "counterfactual_rows": len(counterfactual_rows),
            "fit_rows": len(fit_rows),
        },
        "failure_reasons": [
            "All trajectories and intervention probabilities are synthetic",
            "Participant holdout uses five simulated participants and cannot establish population transport",
            "Counterfactual labels are generator-defined one-step interventions with no external validation",
            "Grid fitting is deliberately low-dimensional and can leave residual parameter bias",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "README.md").write_text(
        "# Experiment 7 model and parameter recovery stress\n\n"
        "This output is **synthetic_only**. D0--D7 trajectories are generated with a fixed random seed and fit with a fixed low-dimensional grid. `long_delay` raises delay to 12 trials, `choice_inertia` activates a previous-choice term, and `participant_holdout.csv` fits on four simulated participants before scoring a fifth. `counterfactual.csv` compares one-step probabilities on the same factual history after setting delay and inertia to zero. These are diagnostics, not evidence of a human mechanism. Gates remain PARTIAL or BLOCKED.\n",
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--participants", type=int, default=4)
    parser.add_argument("--steps", type=int, default=40)
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir, args.replicates, args.participants, args.steps), indent=2))
