"""Partial identification from published margins, with no individual records.

Karpicke & Roediger (2007), Experiment 1, single retrieval only, Tables 1–2.
Each path is a person–item's potential response at practice and at alternative
first final tests. The six-hour node is strictly hypothetical.
"""

import argparse
import itertools
import json
import math
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

# Order within each spacing is practice, 10 min, 6 h, 2 d.
CENTERS = (.81, .65, .22, .73, .57, .30)
PATHS = np.array(list(itertools.product((0, 1), repeat=8)), dtype=float)
PATHS.setflags(write=False)
TIMES = ("ten_min", "six_h", "two_days", "change")


def _prob(value):
    if (not isinstance(value, (float, int, np.floating, np.integer))
            or isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1):
        raise ValueError("expected a finite probability")
    return float(value)


def _solve(vector, eq, ub):
    """Bound one conditional contrast. Check primal and dual in original units."""
    n = len(eq)
    rhs = np.zeros(n)
    rhs[0] = 1.
    eps = 1e-7
    result = []
    for sign in (1, -1):
        c = sign * vector
        sol = linprog(c, A_eq=eq, b_eq=rhs, A_ub=ub, b_ub=np.zeros(len(ub)),
                      bounds=(0, None), method="highs")
        if sol.status == 2:
            raise ValueError("no joint distribution satisfies these margins and assumptions")
        if not sol.success:
            raise RuntimeError(sol.message)
        z = sol.x
        y, u = sol.eqlin.marginals, sol.ineqlin.marginals
        cost = c @ z
        err = max(np.max(np.abs(eq @ z - rhs)), np.max(ub @ z), -np.min(z),
                  np.max(u), np.max(eq.T @ y + ub.T @ u - c), abs(cost - rhs @ y))
        if not np.isfinite([err, cost, rhs @ y]).all() or err > eps:
            raise ArithmeticError("linear program failed its feasibility or optimality check")
        result.append(float(cost * sign))
    return result


def bounds(margins=CENTERS, *, rounding=0., exception=0., recover=(0., 0.),
           failed_practice_ok=False, cohort_gap=0., six_h=None, missed_long=None):
    """Bounds in the stratum successful at BOTH possible practice spacings.

    margins gives (practice, early, late) for short then long spacing.
    exception caps P(short practice fails, long succeeds). recover caps
    the probability of any 0-to-1 transition per spacing. If failed_practice_ok,
    only final-to-final transitions count. All caps are population fractions.
    cohort_gap bounds differences in potential early/late means between
    the two equally sized cohorts. None leaves the missing means unrestricted.
    Optional six_h (short, long) and missed_long (long practice fails but
    long two-day recall succeeds) are exact full-population probabilities.
    """
    rates = tuple(map(_prob, margins))
    radius = _prob(rounding)
    if len(rates) != 6 or rates[0] + rates[3] - 2 * radius <= 1:
        raise ValueError("need six margins with overlap guaranteed by practice rates")
    caps = tuple(map(_prob, recover))
    if len(caps) != 2 or not isinstance(failed_practice_ok, bool):
        raise ValueError("need two recovery caps and a boolean practice flag")
    if cohort_gap is not None:
        cohort_gap = _prob(cohort_gap)
    split = cohort_gap != 0
    paths = np.tile(PATHS, (2 if split else 1, 1))
    s, e, h, d, long_ok, f, i, j = paths.T
    both = s * long_ok
    # Charnes–Cooper: z = p/P(both), so both @ z = 1.
    eq, ub = [both], []

    def restrict(x, mean, tol=0.):
        if tol == 0:
            eq.append(x - mean)
        else:
            ub.extend((x - mean - tol, mean - tol - x))

    observations = [s, e, d, long_ok, f, j]
    if split:
        early = np.repeat([1., 0.], len(PATHS))
        restrict(early, .5)
        for k in (1, 2, 4, 5):
            if cohort_gap is not None:
                restrict(2 * (2 * early - 1) * observations[k], 0., cohort_gap)
            observations[k] = 2 * (early if k in (1, 4) else 1 - early) * observations[k]
    for x, rate in zip(observations, rates):
        restrict(x, rate, radius)
    if six_h is not None:
        short, long = six_h
        restrict(h, _prob(short))
        restrict(i, _prob(long))
    if missed_long is not None:
        restrict((1 - long_ok) * j, _prob(missed_long))
    ub.append((1 - s) * long_ok - _prob(exception))
    for start, cap in zip((0, 4), caps):
        seq = paths[:, start + int(failed_practice_ok):start + 4]
        ub.append((np.diff(seq, axis=1) > 0).any(axis=1).astype(float) - cap)
    contrasts = (f - e, i - h, j - d, (j - d) - (f - e))
    eq, ub = np.array(eq), np.array(ub)
    return {name: _solve(both * contrast, eq, ub)
            for name, contrast in zip(TIMES, contrasts)}


def witnesses():
    """Two synthetic couplings with identical full within-spacing histories.

    Each entry is a count of leading successes (0..4). Neither the counts
    nor the cross-spacing pairing are observed data.
    """
    for j in (0, 16):
        # Short-only practice stratum: 23 units, 20 early and 4 late successes.
        only = np.array([0, 3, 16 - j, j, 4])
        common = np.array([0, 45, 24, 100, 64]) - only
        short = np.r_[np.repeat(range(5), common), np.repeat(range(5), only),
                      np.zeros(55, dtype=int)]
        long = np.repeat([1, 2, 3, 4, 0], [46, 12, 66, 86, 78])
        yield np.stack([short, long], axis=1)[:, :, None] > np.arange(4)


def study():
    cases = dict(strict={}, rounded=dict(rounding=.005),
                 violation_08=dict(exception=.08),
                 finals_only=dict(failed_practice_ok=True),
                 two_caps=dict(exception=.04, recover=(.02, .02)),
                 combined=dict(rounding=.005, exception=.03, recover=(.02, .02),
                               cohort_gap=.02),
                 gap_08=dict(cohort_gap=.08),
                 unknown_cohorts=dict(cohort_gap=None),
                 unrestricted=dict(exception=1., recover=(1., 1.)),
                 cross_tab_05=dict(failed_practice_ok=True, recover=(1., 1.),
                                   missed_long=.05),
                 cross_tab_08=dict(failed_practice_ok=True, recover=(1., 1.),
                                   missed_long=.08))
    estimates = {label: bounds(**kwargs) for label, kwargs in cases.items()}
    synthetic = []
    for w in witnesses():
        a = w[:, :, 0].all(axis=1)
        diff = w[a, 1].astype(int) - w[a, 0]
        synthetic.append(dict(per_arm_counts=w.sum(axis=0).tolist(),
                              overlap=int(a.sum()), differences=diff.sum(axis=0).tolist()))
    return dict(margins=CENTERS, bounds=estimates, synthetic=synthetic)


def audit():
    """Independent endpoint formulas on the study-specific parameter grid."""
    # Hypothetical complete equal-weight items, *not* reconstructed raw records.
    grids = [tuple(k for k in range(n + 1) if 2 * abs(100*k - round(100*r)*n) < n)
             for r, n in zip(CENTERS, (288, 144, 144, 288, 144, 144))]
    max_error, checked, combined = 0., 0, 0
    for short, e, d, long, f, j in itertools.product(*grids):
        excess = short - long
        b = bounds(np.array([short, 2*e, 2*d, long, 2*f, 2*j])/288)
        lower = {"ten_min": 2*(f-e), "two_days": 2*(j-d),
                 "change": 2*(e-d-f+j) - excess}
        for name, num in lower.items():
            exact = (Fraction(num, long), Fraction(num + excess, long))
            for estimate, target in zip(b[name], exact):
                max_error = max(max_error, abs(estimate - float(target)))
                checked += 1

    for g, r, w, t in itertools.product(range(5), range(5), range(4), (0, 1)):
        if g + r + w + t > 8:
            continue
        b = bounds(rounding=t/200, exception=r/100, recover=(.02, w/100), cohort_gap=g/100)
        lower = Fraction(2*(8-g-r-w-t), 146 + t - 2*r)
        max_error = max(max_error, abs(b["two_days"][0] - float(lower)))
        combined += 1
    if max_error > 1e-7:
        raise ArithmeticError("endpoint check failed")
    return dict(candidate_grids=grids, endpoints=checked, combined=combined, max_error=max_error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true",
                        help="also check the endpoints against rational formulas")
    args = parser.parse_args()
    report = study()
    if args.audit:
        report["audit"] = audit()
    print(json.dumps(report, allow_nan=False, indent=2))
