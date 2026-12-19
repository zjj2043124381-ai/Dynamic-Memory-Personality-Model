"""Run from the repository root with python -m dmpm."""

import argparse
import json
from dataclasses import fields
from statistics import fmean

from .memory import Memory, decay, predict
from .simulation import (
    DEFAULT_SEED,
    DEVELOPMENT,
    EVALUATION,
    GRID,
    HISTORY,
    HOLDOUT,
    WORLDS,
    Result,
    experiment,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic memory-weighting controls")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="first seed")
    parser.add_argument("--runs", type=int, default=1, help="number of consecutive seeds")
    parser.add_argument("--json", action="store_true", help="print machine-readable results")
    args = parser.parse_args()
    if args.runs < 1 or args.seed < 1 or args.seed + args.runs - 1 > 2**31 - 1:
        parser.error("runs must be positive and all seeds must lie in [1, 2147483647]")

    demo = examples()
    worlds = {}
    for world in WORLDS:
        results = [experiment(world, args.seed + i) for i in range(args.runs)]
        worlds[world] = {
            field.name: fmean(getattr(r, field.name) for r in results)
            for field in fields(Result)
        }
        worlds[world]["positive_gain_runs"] = sum(r.gain > 0 for r in results)

    if args.json:
        report = {
            "synthetic": True,
            "first_seed": args.seed,
            "runs": args.runs,
            "loss": "mean natural-log loss per trial, equal person weight",
            "design": {
                "development_people": DEVELOPMENT,
                "test_people": EVALUATION,
                "history_per_person": HISTORY,
                "test_per_person": HOLDOUT,
                "half_life_grid_days": GRID,
            },
            "examples": demo,
            "world_means": worlds,
        }
        print(json.dumps(report, indent=2, allow_nan=False))
        return

    print(f"Synthetic only | first seed {args.seed} | {args.runs} run(s)")
    print(f"Day 7 weights: old {demo['old_day7']:.3f}, new {demo['new_day7']:.3f}")
    print(f"Day 3 hint probability: neutral {demo['neutral_day3']:.2%}, "
          f"cued {demo['cued_day3']:.2%} ({demo['change_percentage_points']:+.2f} pp)")
    print("World        Common  Personal  Swapped     Gain  Swap cost  Gain > 0")
    for world, r in worlds.items():
        print(f"{world:11} {r['common_loss']:7.4f}  {r['personal_loss']:8.4f}"
              f"  {r['swapped_loss']:7.4f}  {r['gain']:+7.4f}"
              f"    {r['swap_penalty']:+7.4f}  {r['positive_gain_runs']}/{args.runs}")
    print("Lower loss is better. Gain = common - personal. Swap cost = swapped - personal.")


if __name__ == "__main__":
    main()
