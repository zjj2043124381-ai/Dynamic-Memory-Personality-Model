"""Run from the repository root with python -m dmpm."""

import argparse
import json
from math import sqrt
from statistics import fmean, stdev

from .longitudinal import DRAWS_PER_PERSON, PEOPLE, PERSON_STEP, SEARCHES
from .memory import Memory, decay, predict
from .simulation import (
    DEFAULT_SEED,
    DRAWS_PER_SEED,
    FACTORIAL,
    DEVELOPMENT,
    EVALUATION,
    GRID,
    HISTORY,
    SCALE_CONTROLS,
    HOLDOUT,
    WORLDS,
    DetailedResult,
    analyze,
    analyze_seed,
    overlap,
)


def examples() -> dict[str, float]:
    history = (
        Memory("old", -18, -1, 0.95, 0.95),
        Memory("middle", -8, -1, 0.80, 0.85),
        Memory("recent", 0, 1, 0.10),
    )
    neutral = predict(history, day=3)
    cued = predict(history, day=3, cue="recent", multiplier=2.5)
    return {
        "old_day7": decay(0.6, 7, 30),
        "new_day7": decay(1.0, 7, 2),
        "neutral_day3": neutral.probability,
        "cued_day3": cued.probability,
        "change_percentage_points": 100 * (cued.probability - neutral.probability),
    }


def _mcse(xs: list[float]) -> float | None:
    """Standard error of a Monte Carlo mean over entire simulated studies."""
    return stdev(xs) / sqrt(len(xs)) if len(xs) > 1 else None


def _estimate(xs: list[float]) -> dict:
    return {"mean": fmean(xs), "mcse": _mcse(xs)}


def _summarize(rows: list[DetailedResult]) -> dict:
    fields = (
        "common_loss", "personal_loss", "swapped_loss", "gain", "swap_penalty",
        "all_other_loss", "all_other_penalty", "pooled_loss", "pooled_gain",
        "prior_loss", "update_gain",
    )
    data = {name: [getattr(r, name) for r in rows] for name in fields}
    data["pooled_over_personal"] = [r.personal_loss - r.pooled_loss for r in rows]
    summary = {k: fmean(v) for k, v in data.items()}
    summary["mcse"] = {k: _mcse(v) for k, v in data.items()}
    summary["positive_gain_runs"] = sum(r.gain > 0 for r in rows)
    summary["positive_pooled_gain_runs"] = sum(r.pooled_gain > 0 for r in rows)
    summary["positive_update_runs"] = sum(r.update_gain > 0 for r in rows)
    summary["mean_prior"] = [fmean(col) for col in zip(*(r.prior for r in rows))]
    summary["max_em_iterations"] = max(r.em_iterations for r in rows)
    summary["confusion_counts"] = None
    summary["recovery"] = None
    if rows[0].confusion is not None:
        def counts(r):
            return sum(r.confusion[j][j] for j in range(len(GRID)))

        summary["confusion_counts"] = [
            [sum(r.confusion[i][j] for r in rows) for j in range(len(GRID))]
            for i in range(len(GRID))
        ]
        summary["recovery"] = _estimate([counts(r) / EVALUATION for r in rows])
    return summary


def _contrasts(values: dict[str, float]) -> dict[str, float]:
    """Signed high-minus-low means for each factorial effect on ONE seed."""
    names = ("scale", "kernel", "noise")
    out = {"111-000": values["111"] - values["000"]}
    for mask in FACTORIAL[1:]:
        axes = [j for j, bit in enumerate(mask) if bit == "1"]
        name = "*".join(names[j] for j in axes)
        # For an interaction, "high" means a positive product of coded levels.
        out[name] = 2 * fmean(
            (-1) ** sum(cell[j] == "0" for j in axes) * values[cell] for cell in FACTORIAL
        )
    return out


def _effects(studies: list[dict[str, DetailedResult]], metric: str) -> dict:
    by_seed = [
        _contrasts({c: getattr(run[c], metric) for c in FACTORIAL}) for run in studies
    ]
    return {key: _estimate([row[key] for row in by_seed]) for key in by_seed[0]}


def single_event(seed: int, runs: int, factorial: bool) -> dict:
    studies = [
        analyze_seed(s) if factorial else {w: analyze(w, s) for w in WORLDS}
        for s in range(seed, seed + runs)
    ]

    def aggregate(key):
        return _summarize([run[key] for run in studies])

    report = {
        "synthetic": True,
        "first_seed": seed,
        "runs": runs,
        "loss": "mean natural-log loss per trial, equal person weight",
        "design": {
            "development_people": DEVELOPMENT,
            "test_people": EVALUATION,
            "history_per_person": HISTORY,
            "test_per_person": HOLDOUT,
            "half_life_grid_days": GRID,
            "draws_per_world": DRAWS_PER_SEED,
            "confusion_axes": "true by fitted, both in grid order, zero = no signal",
            "mcse_unit": "complete seed, paired within seed, null for one run",
        },
        "examples": examples(),
        "world_means": {w: aggregate(w) for w in WORLDS},
    }
    if factorial:
        report["factorial"] = {
            "bits": ["continuous scale", "hyperbolic kernel", "10% symmetric flips"],
            "cells": {c: aggregate(c) for c in FACTORIAL},
            "effects": {metric: _effects(studies, metric) for metric in ("gain", "pooled_gain", "update_gain")},
        }
        # Hold the response law fixed. G and T match U's log-scale mean and variance.
        controls = ("000", *SCALE_CONTROLS, "100")
        report["scale_controls"] = {
            "labels": {"000": "endpoints", "grid_matched": "1:3:3:1",
                       "narrow_pair": "two inner points", "100": "log-uniform"},
            "estimates": {
                k: {m: _estimate([getattr(run[k], m) for run in studies])
                    for m in ("gain", "update_gain")} for k in controls
            },
            "continuous_minus_control": {
                k: {m: _estimate([getattr(run["100"], m) - getattr(run[k], m)
                                  for run in studies]) for m in ("gain", "update_gain")}
                for k in controls[:-1]
            },
        }
    return report


def _format_se(value):
    return "   n/a" if value is None else f"{value:.5f}"


def _print_single(report: dict) -> None:
    demo = report["examples"]
    print(f"Day 7 weights: old {demo['old_day7']:.3f}, new {demo['new_day7']:.3f}")
    print(f"Day 3 hint probability: neutral {demo['neutral_day3']:.2%}, "
          f"cued {demo['cued_day3']:.2%} ({demo['change_percentage_points']:+.2f} pp)")
    print("World         Common  Personal   Pooled   Others      Gain     MCSE   Pool gain    Update")
    for name, row in report["world_means"].items():
        print(f"{name:11}  {row['common_loss']:7.4f}  {row['personal_loss']:8.4f}"
              f"  {row['pooled_loss']:7.4f}  {row['all_other_loss']:7.4f}"
              f"  {row['gain']:+8.5f}  {_format_se(row['mcse']['gain']):>7}"
              f"   {row['pooled_gain']:+8.5f}  {row['update_gain']:+8.5f}")
    print("Lower loss is better. Gains subtract personal or pooled loss from common loss.")
    print("Update = common mixture loss - posterior loss, using the same development prior.")
    if "factorial" in report:
        print("Effect on personal gain         Mean      MCSE")
        for key, row in report["factorial"]["effects"]["gain"].items():
            print(f"{key:28} {row['mean']:+8.5f}   {_format_se(row['mcse'])}")


def _longitudinal(seed, runs, people, search, stride, rolling=False) -> dict:
    if rolling:
        from .longitudinal import rolling_study as study
    else:
        from .longitudinal import study

    def execute(s):
        result = study(s, search=search)
        if not people:
            for row in result["worlds"].values():
                row.pop("person_rows")
        return result

    first = execute(seed)
    report = {
        "synthetic": True, "first_seed": seed, "runs": runs, "stride": stride, "design": first["design"],
        "first_seed_worlds": first["worlds"],
    }
    # Preserve estimates conditional on one fitted model separately from
    # variability under repeated generation, fitting and forward scoring.
    metrics = ("log_loss", "brier")
    differences = {
        k: {w: {m: [] for m in row["models"]} for w, row in first["worlds"].items()}
        for k in metrics
    }
    for i in range(runs):
        result = first if i == 0 else execute(seed + i * stride)
        for w, row in result["worlds"].items():
            for m, pair in row["paired"].items():
                for k in metrics:
                    differences[k][w][m].append(pair[k]["mean"])
    ref = first["design"].get("reference", "dual")
    for k in metrics:
        report[k + "_minus_" + ref] = {
            w: {m: {**_estimate(xs), "positive_runs": sum(x > 0 for x in xs)}
                for m, xs in table.items()}
            for w, table in differences[k].items()
        }
    return report


def _print_longitudinal(report):
    ref = report["design"].get("reference", "dual")
    print(f"Mean held-out log loss of each competitor minus {ref}. Positive favors {ref}.")
    print("World          Competitor            Mean      MCSE   Positive")
    for w, table in report["log_loss_minus_" + ref].items():
        for name, cell in table.items():
            if name != ref:
                print(f"{w:14} {name:18} {cell['mean']:+9.6f}  {_format_se(cell['mcse'])}"
                      f"    {cell['positive_runs']}/{report['runs']}")


def _selection(seed, runs):
    from .longitudinal import selection_study

    samples = [selection_study(s) for s in range(seed, seed + runs)]
    first = samples[0]

    def aggregate(xs):
        return {**_estimate(xs), "positive_runs": sum(x > 0 for x in xs)}

    summary = {}
    for world, table in first["worlds"].items():
        summary[world] = {}
        for strategy, example in table.items():
            rows = [s["worlds"][world][strategy] for s in samples]
            contrasts = {
                metric: {k: aggregate([row[metric][k] for row in rows]) for k in example[metric]}
                for metric in ("log_loss", "brier")
            }
            contrasts["dual_nonzero_gain_rate"] = _estimate([r["dual_nonzero_gain_rate"] for r in rows])
            summary[world][strategy] = contrasts
    # Use the pairing of worlds within a seed, including a shared training fit.
    paired = {
        s: {metric: aggregate([
            sample["worlds"]["stable"][s][metric]["shared_single_minus_single"]
            - sample["worlds"]["switch"][s][metric]["shared_single_minus_single"]
            for sample in samples
        ]) for metric in ("log_loss", "brier")}
        for s in first["worlds"]["stable"]
    }
    return {
        "synthetic": True, "first_seed": seed, "runs": runs, "design": first["design"],
        "first_seed_worlds": first["worlds"], "across_runs": summary,
        "single_personalization_stable_minus_switch": paired,
    }


def _print_selection(report):
    print("S shared, T individual time, P individual time and gain. Positive favors the second model.")
    print("World            Fit  Single-dual   MCSE      Dual-static   Dual-shared dual   Shared single-single")
    for w, table in report["across_runs"].items():
        for strategy, row in table.items():
            scores = row["log_loss"]
            sd = scores["single_minus_dual"]
            print(f"{w:15}   {strategy}   {sd['mean']:+10.6f}  {_format_se(sd['mcse'])}"
                  f"   {scores['dual_minus_personal']['mean']:+11.6f}"
                  f"   {scores['dual_minus_shared_dual']['mean']:+11.6f}"
                  f"       {scores['shared_single_minus_single']['mean']:+11.6f}")


def _prospective(seed: int, runs: int, draws: int) -> dict:
    from .cue import run_suite

    # Keep the first seed intact so interval denominators and locked
    # parameters can be inspected independently of the cross-seed means.
    first = run_suite(seed=seed, draws=draws)
    estimates = {w: {} for w in first}
    for i in range(runs):
        suite = first if i == 0 else run_suite(seed=seed + i, draws=draws)
        for w, row in suite.items():
            trial = row["trial"]
            centered = trial["centered"]
            check = row["simulation_check"]
            measures = {
                "personal_gain": row["no_cue"]["personal_gain"]["estimate"],
                "swap_cost": row["matching"]["swap_cost"]["estimate"],
                "match_coverage": row["matching"]["coverage"],
                "predicted": trial["overall"]["predicted"]["estimate"],
                "estimated": trial["overall"]["observed"]["estimate"],
                "forecast_error": trial["overall"]["error"]["estimate"],
                "adjusted_effect": centered["overall"]["observed"]["estimate"],
                "signed_effect": centered["signed"]["observed"]["estimate"],
                "true_effect": check["true_effect"],
                "true_signed_effect": check["true_signed_effect"],
                "effect_rmse": check["effect_rmse"],
                "slow_mae": check["slow_mae"],
                "shared_slow_mae": check["shared_slow_mae"],
            }
            for key in ("neutral_clip_fraction", "true_gain_vs_zero", "true_gain_vs_success",
                        "true_gain_vs_symmetric"):
                if key in check:
                    measures[key] = check[key]
            for ref in ("zero", "constant", "success", "symmetric", "swapped"):
                name = "gain_vs_" + ref
                measures[name] = centered[name]["estimate"]
            for name, value in measures.items():
                series = estimates[w].setdefault(name, [])
                if value is not None:
                    series.append(value)
    for row in estimates.values():
        for name, xs in row.items():
            row[name] = {
                **(_estimate(xs) if xs else {"mean": None, "mcse": None}),
                "valid_runs": len(xs), "positive_runs": sum(x > 0 for x in xs),
            }
    return {
        "synthetic": True, "first_seed": seed, "runs": runs,
        "first_seed_worlds": first, "across_runs": estimates,
    }


def _print_cue(report):
    print("Personal gain = best development baseline loss - personal loss.")
    print("Swap = partner loss - own loss. The last two columns use adjusted trial scores.")
    print("World          Personal gain    Swap       Forecast   Observed    vs success   vs symmetric")

    def number(row, key):
        value = row[key]["mean"]
        return "     n/a" if value is None else f"{value:+8.5f}"

    for w, row in report["across_runs"].items():
        print(f"{w:14} {number(row, 'personal_gain'):>13}  {number(row, 'swap_cost')}"
              f"    {number(row, 'predicted')}   {number(row, 'estimated')}"
              f"     {number(row, 'gain_vs_success')}    {number(row, 'gain_vs_symmetric')}")


def _print_panel(report):
    print("Synthetic fixed panel | positive loss difference favors personal model P")
    print("Window   G - P       B - P       I - P")
    for window, row in report["gains"].items():
        print(f"{window:7}" + "".join(f" {v:+11.8f}" for v in row.values()))
    for name in ("permutation", "conditional"):
        print(f"{name} one-sided p = {report[name]['p']:.9f}")
    sensitivity = report["conditional"]["fixed_margin_sensitivity"]
    print(f"Fixed margins, fitted types assumed true: power {sensitivity['power']:.6f}")
    limits = report["bootstrap"]["lower"]
    passed = sum(x > report["delta"] for x in limits)
    print(f"{passed}/{len(limits)} simultaneous lower bounds exceed {report['delta']}.")
    contact = report["recontact"]
    print("Separate missing-data panel | planned bounds", contact["bounds"])
    for key, row in contact["scenarios"].items():
        print(f"{key} strict sign: fixed {row['fixed']:.8f}  adaptive {row['adaptive']:.8f}")
    robust = contact["robust"]
    print("Worst regret across scenarios (fixed, deterministic, randomized):",
          *(robust[k + "_regret"] for k in ("fixed", "deterministic", "randomized")))
    codes = robust["messages"]
    print("Retain a binary message vs three states between visits:",
          codes["regrets"]["binary"], codes["three_messages"])
    print("Finite history: positive gain favors the fitted predictor over the shared mixture Q.")
    for world in ("two_type", "homogeneous"):
        for row in report["finite_history"][world]:
            gain = row["gains"]
            print(f"{world:12} n={row['n']:2}   MLE {gain['P']:+.6f}   posterior {gain['S']:+.6f}")


def _print_adaptation(name, values, factor):
    shared = values["gains"]["shared"]
    bounded = values["limits"]["0.01"]
    print(f"{name}  shared minus personal {factor*shared['mean']:+.6f}  "
          f"improved {shared['better']}  worse {shared['worse']}  "
          f"shared minus limited {factor*bounded['mean']:+.6f}")


def _print_states(report):
    if report.get("primary") == "talkative":
        print("Beck openESM | talkative item on its original 1-5 scale")
        print("Gain from adding a 24-hour trace after controlling for observed rank")
        for key in ("after28", "week2", "days15_28", "week2_frozen"):
            z = report[key]["talkative"]
            gain = z["gains"]["within-plus_clock"]
            interval = ""
            if "refit" in gain:
                a, b = gain["refit"]["interval"]
                interval = f" [{16*a:+.6f}, {16*b:+.6f}]"
            print(f"{key}  {z['people']} people  {z['predictions']} reports  "
                  f"{16*gain['mean']:+.6f}{interval}")
        _print_adaptation("week2", report["week2"]["talkative"]["adaptive"], 16)
        print("The original 28-day split has very few late observations.")
        return
    if "long_to_week" in report:
        print("Cross-study extraversion | train on one early sample, test on the other")
        for name in ("long_to_week", "week_to_long"):
            result = report[name]
            gain = result["gains"]["recent-both"]["mean"]
            lo, hi = result["refit"]["interval"]
            print(f"{name}  {result['people']} people  {result['predictions']} reports  "
                  f"recent minus both {gain:+.6f} [{lo:+.6f}, {hi:+.6f}]")
        print("Same-study leave-person-out gain from adding a 24-hour trace after survey rank")
        for key, factor in (("week", 10000), ("long", 36)):
            within = report["schedule"]["within_study"][key]
            diff = within["gains"]["within-plus_clock"]
            a, b = diff["refit"]["interval"]
            print(f"{key}  {factor*diff['mean']:+.6f} [{factor*a:+.6f}, {factor*b:+.6f}]")
        print("Update the personal 24-hour weight after each scored response")
        for key, factor in (("week", 10000), ("long", 36)):
            _print_adaptation(key, report["schedule"]["adaptive"][key], factor)
        print("Different rating scales. Each printed gain uses the target scale.")
        return
    if "early_rule" in report:
        print("Six-day extraversion | mean squared error per person")
        for name in ("early_rule", "ten_or_more"):
            group = report[name]
            if group is None:
                continue
            item = group["rolling"]
            print(f"{name}  {group['people']} people  {item['records']} reports  "
                  f"mean {item['mse']['mean']:.6f}  personal {item['mse']['personal']:.6f}  "
                  f"mean minus personal {item['gain']['personal']['mean']:+.6f}")
        print("The ten-or-more screen depends on later participation.")
        return
    print("OpenESM 0021 | self-reported states | mean squared error per person")
    print(f"{report['people']} people · {report['records']} reports before eligibility")
    print("Dimension              n     average  personal  blend     average - personal [95%]")
    for name, item in report["traits"].items():
        row = item["rolling"]
        mse, delta = row["mse"], row["minus_personal"]["mean"]
        lo, hi = delta["ci95"]
        print(f"{name:21} {item['people']:3}   {mse['mean']:.6f} {mse['personal']:.6f} "
              f"{mse['blend']:.6f}  {delta['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}]")
    print("Primary: extraversion. Other dimensions and blends are exploratory.")
    print(report["notes"])


def _print_savings(report):
    print("Published relearning savings | Murre & Dros (2015), Table 3")
    print("Mean absolute error in percentage points. Lower is better.")
    print("Model         Day 31     Expanding window")
    for name, value in report["longest"]["mae_pp"].items():
        print(f"{name:12}  {value:7.3f}    {report['rolling']['mae_pp'][name]:7.3f}")

    frozen = report["frozen_five"]
    print("Mean fall from day 6 to 31 (pp), using five training points for forecasts")
    print(f"Observed {frozen['observed_mean_drop_pp']:.5f}   dual {frozen['mean_drop_pp']['dual']:.5f}"
          f"   logtime {frozen['mean_drop_pp']['logtime']:.5f}")
    selected = report["selection_six"]
    print(f"Day 31 MAE using early selection (pp)   self {selected['self']['mae_pp']:.3f}"
          f"   other curves {selected['others']['mae_pp']:.3f}")

    for unit, values in report["measurement"].items():
        if unit in ("repetitions", "seconds"):
            print(f"Dros replaced with {unit}, four-curve day 31 dual MAE "
                  f"{values['longest']['dual']:.4f} pp")
    print("Separate recognition study | Chen & Yang (2020), day 7 MAE (pp)")
    for name, v in report["recognition"]["printed"]["scores"].items():
        print(f"{name:12} {v['mae_pp']:7.4f}  overestimates {v['over']}/6")


def _print_bandit(report):
    design = report["design"]
    print(f"Wyart (2024), partial feedback | {design['people']} people | block 1 to block 2")
    print("Model              Log loss     Brier      Scale or learning rate")
    for k, v in report["models"].items():
        scale = v.get("h", v.get("alpha", ""))
        print(f"{k:17} {v['log_loss']:10.6f}  {v['brier']:9.6f}   {scale}")
    for label, stats in (("Single minus dual", report["paired"]["single"]),
                         ("Single minus personal single", report["personal_gain"])):
        x = stats["log_loss"]
        lo, hi = x["ci95"]
        print(f"{label}   {x['mean']:+.6f}   paired 95% CI [{lo:+.6f}, {hi:+.6f}]")
    a = report["personal_gain"]["log_loss"]
    print(f"Single personalization   better {a['positive']}, tied {a['ties']}, "
          f"worse {design['people'] - a['positive'] - a['ties']}")
    if "bootstrap" in report:
        b = report["bootstrap"]
        print(f"Paired percentile intervals, {b['draws']} resamples with refitting")
        for label, row in b["percentile_ci95"].items():
            lo, hi = row["log_loss"]["refit"]
            print(f"{label:40} [{lo:+.6f}, {hi:+.6f}]")
    if "checks" in report:
        checks = report["checks"]
        clocks = checks["clocks"]["original"]["rms"]["paired"]
        print(f"Clock component {clocks['clock_component']['log_loss']['mean']:+.6f}")
        print("Same people split ten ways. Ranges are sensitivity checks, not intervals.")
        for name, values in checks["transfer"]["ranges"].items():
            print(f"{name:36} {values[0]:+.6f} to {values[1]:+.6f}")
        calibration = checks["transfer"]["first"]["calibration"]
        print("Positive logit rescaling | personal single minus personal Q")
        for key, row in calibration["single_minus_q"].items():
            print(f"{key:12} loss gap {row['log_loss']:+.6f}  Brier gap {row['brier']:+.6f}")
        rank = calibration["auc_same_previous"]
        if rank["people"]:
            print(f"Same previous action | within-person Q minus single AUC "
                  f"{rank['q_minus_single']:+.6f}")
        bound = calibration["test_label_lower_bounds"]["single"]["per_fold"]
        print(f"Single per-fold monotone bound (uses test labels) {bound['log_loss']:.6f}")
        online = checks["transfer"]["first"]["online"]
        print("Prequential choice forecasts | gain vs personal Q, before each block-2 answer")
        for name, stats in online["models"].items():
            delta = stats["vs_q"]
            print(f"{name:16} gain {delta['mean']:+.6f}  improved {delta['positive']:3}  "
                  f"lower tenth {delta['bottom_decile']:+.6f}")
        if "online_bootstrap" in checks:
            print("Within-fold resampling of participants with refitting")
            for name, item in checks["online_bootstrap"]["comparisons"].items():
                lo, hi = item["refit"]
                print(f"{name:32} {item['mean']:+.6f}  [{lo:+.6f}, {hi:+.6f}]")
        print("New-person clocks | normalized trial loss minus selected-arm loss")
        for key in ("raw_50", "rms_40", "rms_50", "rms_60", "wide_50"):
            row = checks["matched"][key]
            parts = row["paired"]
            delta = parts["trial_norm_minus_arm_raw"]["log_loss"]["mean"]
            by_clock = parts["clock_component"]["log_loss"]["mean"]
            moves = row["trial_norm_minus_arm_raw"]["strata"]
            print(f"{key:8} gap {delta:+.6f}  clock {by_clock:+.6f}  "
                  f"stay {moves['stay']['contribution']:+.6f}  "
                  f"switch {moves['switch']['contribution']:+.6f}  "
                  f"first {moves['first']['contribution']:+.6f}")
        traces = checks["matched"]["choice_traces"]
        print("Same twelve choice histories | normalized trial minus selected-arm loss")
        for name, comparison in traces["paired"].items():
            if name.endswith("_gap"):
                gap = comparison["log_loss"]
                lo, hi = gap["ci95"]
                print(f"{name:22} {gap['mean']:+.6f}  [{lo:+.6f}, {hi:+.6f}]  "
                      f"median {comparison['median']:+.6f}")
        tail = checks["older"]
        print("Beyond the most recent outcome of each arm | positive gain favors extra history")
        for name, row in tail["models"].items():
            gain = tail["models"]["recent"]["log_loss"] - row["log_loss"]
            print(f"{name:18} loss {row['log_loss']:.6f}  gain {gain:+.6f}")


def _print_design(report):
    print("Synthetic schedule comparison. Recovery includes unresolved runs in the denominator.")
    print("Schedule    Recovery   Unresolved   Wrong     Omitted assigned    Weak assigned")
    for name in ("log", "optimized"):
        row = report[name]["metrics"]
        print(f"{name:10} " + "  ".join(f"{row[k]['mean']:10.3%}" for k in
              ("recovery", "unresolved", "wrong", "omitted_assigned", "weak_assigned")))
        print(f"Days: {report[name]['days']}")
    d = report["optimized_minus_log"]["recovery"]
    print(f"Paired difference {d['mean']:+.4%}, Monte Carlo SE {d['mcse']:.4%}")


def _print_dissociation(report):
    print("Synthetic clock predictions. A = 2 days / 8 events. B = 9 days / 4 events.")
    print("Weight on days      A         B        A - B      Rejection rate")
    for r in report["grid"]:
        print(f"{r['rho']:14.2f}  {r['a']:8.5f}  {r['b']:8.5f}  "
              f"{r['contrast']:+10.6f}   {r['reject_a_greater']:.7f}")
    print("One-sided Fisher, alpha .025. Independent binomial groups of 320 each.")
    forced = report["forced_history"]
    print(f"Admissible forced histories: {forced['admissible']} pairs with signed rewards")
    print("At alpha=.4, A minus B before multiplying the logit interaction by two")
    for name, row in forced["examples"].items():
        diff = row["scores"][1]
        print(f"{name:14} Q {diff['q_difference']:+.4f}  W {diff['rival_difference']:+.4f}")
    print("Short-window controls | mean logit contrast at alpha=.4")
    for row in forced["windows"]["designs"]:
        print(f"k={row['window']}  pairs {row['pair_numbers']}  "
              f"window imbalance {row['imbalance']}  Q {row['interaction'][1]:+.4f}")
    print("At k=4 the eight-step schedule permits exact reconstruction of Q.")
    print("Longer histories | worst three-step contrast for alpha in [.2, .8]")
    for name, design in report["longer_histories"]["designs"].items():
        print(f"{name:14} {design['minimum']}  k=4 imbalance {design['four_step_imbalance']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline memory and choice studies")
    parser.add_argument("--seed", type=int, help=f"seed (default: {DEFAULT_SEED}, or 20261220 with --design)")
    parser.add_argument("--runs", type=int, help="simulations (default: 1, or 512 with --design)")
    parser.add_argument("--json", action="store_true", help="write JSON to stdout")
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--factorial", action="store_true", help="add all eight single-event cells")
    study.add_argument("--longitudinal", action="store_true", help="use dated multi-event streams")
    study.add_argument("--selection", action="store_true", help="compare shared and individual tuning")
    study.add_argument("--rolling", action="store_true", help="score one step ahead with lagged choices")
    study.add_argument("--bandit", metavar="ZIP", help="Wyart v1 archive (requires NumPy and SciPy)")
    study.add_argument("--design", action="store_true", help="recover curve families (requires NumPy)")
    study.add_argument("--dissociation", action="store_true", help="cross time with intervening events")
    study.add_argument("--states", nargs="+", metavar="FILE",
                       help="openESM 0021 or 0060 TSV, set_E.csv, or 0021 followed by CSV for transfer")
    study.add_argument("--savings", action="store_true", help="extrapolate published relearning curves")
    study.add_argument("--panel", action="store_true", help="fixed panel and exact finite histories")
    study.add_argument("--cue", action="store_true", help="run the 28-day forecast and cue study")
    parser.add_argument("--bootstrap", type=int, help="cluster draws for --cue (default 499) or --bandit (default 0)")
    parser.add_argument("--checks", action="store_true", help="add clock and transfer checks to --bandit")
    parser.add_argument("--people", action="store_true", help="include per-person dated study scores")
    parser.add_argument("--search", choices=SEARCHES, help="dated study grid sensitivity")
    parser.add_argument("--stride", type=int, default=1, help="step between dated study seeds")
    args = parser.parse_args()
    dated = args.longitudinal or args.rolling
    if args.checks and args.bandit is None:
        parser.error("--checks requires --bandit")
    fixed = (args.panel or args.savings or args.dissociation or args.bandit is not None
             or args.states is not None)
    if args.runs is None:
        args.runs = 512 if args.design else 1
    if fixed and (args.seed is not None or args.runs != 1):
        parser.error("fixed data studies do not use seeds or repeated runs")
    if args.seed is None:
        args.seed = 20261220 if args.design else DEFAULT_SEED
    if (args.search is not None or args.stride != 1) and not dated:
        parser.error("--search and --stride require --longitudinal or --rolling")
    if args.bootstrap is not None and ((not args.cue and args.bandit is None) or args.bootstrap < 0):
        parser.error("--bootstrap requires --cue or --bandit and a nonnegative draw count")
    if args.stride < 1:
        parser.error("--stride must be positive")
    if args.design and args.runs < 2:
        parser.error("--design requires at least two runs")
    last = args.seed if args.design else args.seed + (args.runs - 1) * args.stride
    if args.runs < 1 or args.seed < 1 or last > 2**31 - 1:
        parser.error("runs must be positive and all seeds must lie in [1, 2147483647]")
    if args.runs > 1 and not (args.cue or args.design):
        # Never silently report independent-run precision for overlapping
        # slices of the same finite stream. Paired worlds share by design.
        people, draws = (PEOPLE, DRAWS_PER_PERSON) if dated or args.selection else (1, DRAWS_PER_SEED)
        starts = (args.seed + i * args.stride + j * PERSON_STEP
                  for i in range(args.runs) for j in range(people))
        if args.runs * people * draws > 2**32 or overlap(starts, draws):
            parser.error("simulation streams overlap. Change the stride or reduce the run count.")
    if args.people and not (dated and args.json and args.runs == 1):
        parser.error("--people requires a dated study, --json and one run")
    if args.bandit is not None:
        try:
            from .bandit import public_study
            with open(args.bandit, "rb") as f:
                report = public_study(f, draws=args.bootstrap or 0, checks=args.checks)
        except ImportError:
            parser.error("--bandit needs NumPy and SciPy in this Python environment")
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    elif args.states is not None:
        from .states import public_study
        if len(args.states) > 2:
            parser.error("--states accepts one file or the pair TSV CSV")
        try:
            with open(args.states[0], "rb") as file:
                if len(args.states) == 1:
                    report = public_study(file)
                else:
                    with open(args.states[1], "rb") as second:
                        report = public_study(file, second)
        except ImportError:
            parser.error("the paired and 0060 --states studies require NumPy")
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    elif args.design:
        try:
            from .design import study as design_study
        except ImportError:
            parser.error("--design requires NumPy in this Python environment")
        report = design_study(seed=args.seed, runs=args.runs)
    elif args.dissociation:
        from .dissociation import study as dissociation_study
        report = dissociation_study()
    elif args.savings:
        from .savings import study as savings_study
        report = savings_study()
    elif args.panel:
        from .panel import study as panel_study
        report = panel_study()
    elif args.selection:
        report = _selection(args.seed, args.runs)
    elif args.cue:
        report = _prospective(args.seed, args.runs, 499 if args.bootstrap is None else args.bootstrap)
    elif dated:
        report = _longitudinal(args.seed, args.runs, args.people, args.search or "standard",
                               args.stride, args.rolling)
    else:
        report = single_event(args.seed, args.runs, args.factorial)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    if args.bandit is not None:
        _print_bandit(report)
        return
    if args.design:
        _print_design(report)
        return
    if args.dissociation:
        _print_dissociation(report)
        return
    if args.states is not None:
        _print_states(report)
        return
    if args.savings:
        _print_savings(report)
        return
    if args.panel:
        _print_panel(report)
        return
    print(f"Synthetic only | first seed {args.seed} | {args.runs} run(s)")
    if args.selection:
        _print_selection(report)
    elif args.cue:
        _print_cue(report)
    elif dated:
        _print_longitudinal(report)
    else:
        _print_single(report)


if __name__ == "__main__":
    main()
