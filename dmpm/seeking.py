"""Independent behavioural checks of the first two stages of information seeking.

The rating task measures *stated* willingness. Sampling tasks measure a
subsequent action, not beliefs. The different experiments are never joined.
No network access, model downloads or raw participant records in the output.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import fsum, isfinite, log, log1p
from pathlib import Path
from random import Random
from statistics import fmean


def estimate(values, draws: int, seed: int, *, null=0.0) -> dict:
    """Equal-person contrast. Percentiles conditional on frozen predictions."""
    xs = tuple(values)
    n = len(xs)
    if not n or not all(isfinite(v) for v in xs):
        raise ValueError("need finite per-person values")
    if type(draws) is not int or draws < 0:
        raise ValueError("draws must be a nonnegative integer")
    out = dict(people=n, mean=fmean(xs), above_null=sum(x > null for x in xs), null=null)
    if draws:
        rng = Random(seed)
        samples = sorted(fmean(rng.choices(xs, k=n)) for _ in range(draws))
        out["conditional_95"] = [samples[draws // 40], samples[-1 - draws // 40]]
    return out


@dataclass(frozen=True)
class Willingness:
    person: int
    item: int
    response: int

    def __post_init__(self):
        if type(self.person) is not int or type(self.item) is not int:
            raise ValueError("invalid person or local item id")
        if type(self.response) is not int or self.response not in (-3, -2, -1, 1, 2, 3):
            raise ValueError("unknown willingness rating")


def willingness_file(path: Path) -> list[Willingness]:
    """Read ID, Choice and wave-local Index. The motive ratings follow choice."""
    import openpyxl

    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        rows = wb.active.values
        header = next(rows, ())
        if len(header) != 6 or (header[0], header[4], header[5]) != ("ID", "Choice", "Index"):
            raise ValueError("expected the public experimental long table")
        return [Willingness(r[0], r[5], r[4]) for r in rows]
    finally:
        wb.close()


def _by_person(rows):
    keys, counts = set(), defaultdict(list)
    for r in rows:
        key = (r.person, r.item)
        if key in keys:
            raise ValueError("duplicate person/item within wave")
        keys.add(key)
        counts[r.person].append(r.response > 0)
    if not counts:
        raise ValueError("empty wave")
    return {k: (sum(v), len(v)) for k, v in sorted(counts.items())}


def _loss(rate, pred):
    return -rate * log(pred) - (1 - rate) * log1p(-pred)


def _brier_sensitivity(first, observed, draws, seed):
    """Use the unsmoothed training mean, retaining ten pseudo-trials per person.

    The improvement is affine in the follow-up positive fraction. For each
    unknown person 0 or 1 therefore attains each extremum. This targets the
    hypothetical entire initial cohort, with one vote per person.
    """
    pop = sum(y for y, _ in first.values()) / sum(n for _, n in first.values())
    gains, low, high = [], [], []
    for i, (y, n) in first.items():
        own = (y + 10 * pop) / (n + 10)

        def improvement(rate):
            return (own - pop) * (2 * rate - own - pop)

        if i in observed:
            gains.append(improvement(observed[i]))
        else:
            possible = (improvement(0), improvement(1))
            low.append(min(possible))
            high.append(max(possible))
    return dict(
        training_rate=pop,
        returnee_gain=estimate(gains, draws, seed),
        full_cohort_bounds=[fmean(gains + low), fmean(gains + high)],
        missing_mean_gain_at_break_even=-fsum(gains) / len(low) if low else None,
    )


def willingness(first, later, draws=1999, seed=1226):
    """Fit one fixed rule on wave 1 only; evaluate a different item list.

    Ten pseudo-observations at the old-wave mean are a fixed sensitivity
    choice in this reanalysis. The choice was not preregistered.
    """
    a, b = _by_person(first), _by_person(later)
    if not b.keys() <= a.keys() or len(b) < 2:
        raise ValueError("need at least two linked returnees, no unknown ids")
    base = (0.5 + sum(y for y, _ in a.values())) / (1 + sum(n for _, n in a.values()))
    observed = {i: y / n for i, (y, n) in b.items()}
    ref = {i: (y + 10 * base) / (n + 10) for i, (y, n) in a.items()}
    own, gains, perm = [], [], []
    for i, rate in observed.items():
        score = _loss(rate, ref[i])
        own.append(score)
        gains.append(_loss(rate, base) - score)
        # The expected score under a derangement of returnee histories.
        other = fmean(_loss(rate, ref[j]) for j in b if j != i)
        perm.append(other - score)
    return dict(
        brier=_brier_sensitivity(a, observed, draws, seed),
        first_people=len(a), returnees=len(b),
        first_items=sum(n for _, n in a.values()), later_items=sum(n for _, n in b.values()),
        first_yes=sum(y for y, _ in a.values()), later_yes=sum(y for y, _ in b.values()),
        first_returnee_rate=fmean(a[i][0] / a[i][1] for i in b),
        later_rate=fmean(observed.values()), baseline=base, personal_nll=fmean(own),
        population_nll=fmean(_loss(x, base) for x in observed.values()),
        population_minus_own=estimate(gains, draws, seed),
        shuffled_minus_own=estimate(perm, draws, seed),
    )


@dataclass(frozen=True)
class Sample:
    person: str
    trial: str
    first: str
    final: str
    first_key: str | None
    chosen: float
    other: float
    tie: bool
    invalid_confidence: bool
    old_gap: float
    over_window: bool
    initial_wrong: bool

    def __post_init__(self):
        if not self.person or not self.trial:
            raise ValueError("missing id")
        if self.first not in ("left", "right") or self.final not in ("left", "right"):
            raise ValueError("invalid choice")
        if self.first_key not in ("left", "right", None):
            raise ValueError("invalid sampling key")
        if not isfinite(self.old_gap):
            raise ValueError("nonfinite old duration difference")
        if any(not isfinite(x) or x < 0 for x in (self.chosen, self.other)):
            raise ValueError("invalid duration")


def _key(raw: str) -> str | None:
    if raw == "['None']":
        return None
    keys = json.loads(raw)
    if not isinstance(keys, list) or not keys or not all(k in ("'left'", "'right'") for k in keys):
        raise ValueError("unexpected sampling sequence")
    return keys[0].strip("'")


def sample_row(row: dict, arm: str) -> Sample:
    is_key = arm == "keyboard"
    if not is_key and (arm not in ("Fixed", "Free") or row["Session"] != arm):
        raise ValueError("incorrect sampling condition")
    first = row["Response1"]
    left, right = float(row["LeftTime"]), float(row["RightTime"])
    chosen, other = float(row["ChosenTime"]), float(row["UnchosenTime"])
    a, b = (left, right) if first == "left" else (right, left)
    if min(left, right) < 0 or (chosen, other) != (a, b):
        raise ValueError("viewing time does not match side")
    conf = [float(row[k]) for k in ("Conf1", "Conf2")]
    dots = [float(row[k]) for k in ("DotNumberLeft", "DotNumberRight")]
    if not all(isfinite(v) for v in conf + dots):
        raise ValueError("invalid confidence or dot count")
    old_gap = chosen - other
    over = False
    if arm == "Fixed":
        # Author notebook, cell 17 (zero-based). The stored ChosenTime
        # columns predate the gaze revision. New columns use milliseconds.
        l, r = float(row["Left_Gazetime_New"]), float(row["Right_Gazetime_New"])
        window = float(row["LEFT_PRESENTATION_TIME_REV"]) + float(row["RIGHT_PRESENTATION_TIME_REV"])
        if not isfinite(window) or window <= 0:
            raise ValueError("bad presentation duration")
        over = l + r > window + 1e-6
        chosen, other = (l / 1000, r / 1000) if first == "left" else (r / 1000, l / 1000)
    return Sample(row["Participant" if is_key else "participant"], row["Trial"],
                  first, row["Response2"], _key(row["CipResponse"]) if is_key else None,
                  chosen, other, dots[0] == dots[1], any(not 0 <= c <= 1 for c in conf),
                  old_gap, over, (dots[0] - dots[1]) * (1 if first == "left" else -1) < 0)


def _sample_file(path, arm):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [sample_row(r, arm) for r in csv.DictReader(handle)]


def _groups(rows):
    people, keys = defaultdict(list), set()
    for row in rows:
        key = row.person, row.trial
        if key in keys:
            raise ValueError("duplicate person/trial within condition")
        people[row.person].append(row)
        keys.add(key)
    if not people:
        raise ValueError("empty condition")
    return {k: people[k] for k in sorted(people)}


def observational_twins(cells):
    """Same joint table, two intervention effects.

    In row-major order the cells are (more initial-side viewing, persisted),
    (more, corrected), (less, persisted), (less, corrected). World I draws
    viewing, then persistence. World II draws a latent persistence decision,
    then viewing, and copies that decision into the final choice. Neither is
    an assertion about the real causal order.
    """
    from fractions import Fraction as F

    a, b, c, d = cells
    if not all(type(x) is int and x >= 0 for x in (a, b, c, d)):
        raise ValueError("expected four count cells")
    n = a + b + c + d
    if not min(a + b, c + d, a + c, b + d):
        raise ValueError("both viewing and outcome values required")
    px, py = F(a + b, n), F(a + c, n)
    y1, y0 = F(a, a + b), F(c, c + d)
    x1, x0 = F(a, a + c), F(b, b + d)
    first = (px * y1, px * (1 - y1), (1 - px) * y0, (1 - px) * (1 - y0))
    latent = (py * x1, (1 - py) * x0, py * (1 - x1), (1 - py) * (1 - x0))
    if first != latent or first != tuple(F(v, n) for v in (a, b, c, d)):
        raise ArithmeticError("inconsistent reconstruction")
    return dict(
        counts=[a, b, c, d], trials=n,
        viewing_first=dict(more=float(px), persist_if_more=float(y1),
                           persist_if_less=float(y0), effect=float(y1 - y0)),
        latent_first=dict(persist=float(py), more_if_persist=float(x1),
                          more_if_corrected=float(x0), effect=0.0),
        # Binary potential outcomes, consistency only. These are identification
        # bounds for this selected population, not sampling intervals.
        consistency_bounds=[-(b + c) / n, (a + d) / n],
    )


def error_persistence(rows):
    """Initial error, no dot or duration ties. The unit here is a trial."""
    grouped = _groups(rows)
    counts = [0] * 4
    equal_time = 0
    for trials in grouped.values():
        for row in trials:
            if row.tie or not row.initial_wrong:
                continue
            if row.chosen == row.other:
                equal_time += 1
                continue
            index = 2 * int(row.chosen < row.other) + int(row.first != row.final)
            counts[index] += 1
    return dict(equal_time_excluded=equal_time, **observational_twins(counts))


def keyboard(rows, draws=1999, seed=1226):
    """First sampling key, standardized over the two initial choice sides."""
    people = _groups(rows)
    count, matched, left, gaps = Counter(), [], [], []
    for trials in people.values():
        sides = defaultdict(list)
        for r in trials:
            count[r.first_key] += 1
            if r.first_key is not None:
                sides[r.first].append(r.first == r.first_key)
        if all(sides[k] for k in ("left", "right")):
            matched.append((fmean(sides["left"]) + fmean(sides["right"])) / 2)
        left.extend(r.first_key == "left" for r in trials if r.first_key is not None)
        gaps.append(fmean(r.chosen - r.other for r in trials))
    return dict(
        trials=sum(count.values()), no_key=count[None], left_key_rate=fmean(left),
        people_without_both_sides=len(people) - len(matched),
        balanced_first_key_agreement=estimate(matched, draws, seed, null=0.5),
        chosen_minus_other_seconds=estimate(gaps, draws, seed),
    )


def gaze(free, fixed, draws=1999, seed=1226):
    """Free minus fixed chosen-side viewing advantage, paired by participant."""
    a, b = _groups(free), _groups(fixed)
    if a.keys() != b.keys():
        raise ValueError("unpaired free and fixed conditions")

    def gap(rows, clean):
        keep = [r for r in rows if not clean or not (r.tie or r.invalid_confidence or r.over_window)]
        if not keep:
            raise ValueError("empty person after sensitivity exclusion")
        return fmean(r.chosen - r.other for r in keep)

    def contrast(clean):
        return estimate((gap(a[k], clean) - gap(b[k], clean) for k in a), draws, seed)

    def summary(table):
        rows = [r for trials in table.values() for r in trials]
        return dict(trials=len(rows), ties=sum(r.tie for r in rows),
                    outside_confidence_scale=sum(r.invalid_confidence for r in rows),
                    over_window=sum(r.over_window for r in rows),
                    clean_trials=sum(not (r.tie or r.invalid_confidence or r.over_window) for r in rows),
                    mean_gap_seconds=fmean(gap(v, False) for v in table.values()),
                    reversal_rate=fmean(fmean(r.first != r.final for r in v) for v in table.values()))

    def old(k):
        return fmean(r.old_gap for r in a[k]) - fmean(r.old_gap for r in b[k])

    return dict(free=summary(a), fixed=summary(b), free_minus_fixed_seconds=contrast(False),
                old_columns_seconds=estimate((old(k) for k in a), draws, seed),
                sensitivity_seconds=contrast(True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--study", choices=("all", "gaze", "willingness"), default="all")
    parser.add_argument("--experiment", type=int, choices=(2, 3), default=2,
                        help="which Kelly & Sharot waves to use for willingness")
    parser.add_argument("--bootstrap", type=int, default=1999)
    parser.add_argument("--seed", type=int, default=1226)
    args = parser.parse_args()
    root, n, seed = args.folder, args.bootstrap, args.seed
    result = {"draws": n, "seed": seed}
    if args.study != "willingness":
        key = _sample_file(root / "exp1_main_data.csv", "keyboard")
        free = _sample_file(root / "exp2_data_free.csv", "Free")
        fixed = _sample_file(root / "exp2_data_fixed.csv", "Fixed")
        result["keyboard"] = keyboard(key, n, seed)
        result["gaze"] = gaze(free, fixed, n, seed)
        result["persistence"] = {k: error_persistence(xs) for k, xs in
                                 (("keyboard", key), ("free", free), ("fixed", fixed))}
    if args.study != "gaze":
        result["willingness_experiment"] = args.experiment
        result["willingness"] = willingness(
            willingness_file(root / f"Experiment_{args.experiment}_T1_Long.xlsx"),
            willingness_file(root / f"Experiment_{args.experiment}_T2_Long.xlsx"), n, seed)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
