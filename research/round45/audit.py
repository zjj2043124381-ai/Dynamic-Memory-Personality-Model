"""Exploratory R45 comparisons. Never used in the primary price or risk gates."""
from collections import Counter, defaultdict
from fractions import Fraction
from statistics import fmean
import sys

from dmpm.person_risk import cvar95
from dmpm.quiz_trust import disagree, offer, priors, score
from research.round43.evaluate import EPS
from .cost import load, validate

NAMES = ("clock", "weak_bound", "weak_free", "item")


def rational_check(seen, fractions, part, g, local):
    """Rebuild near-zero means without incremental floating point operations."""
    for selected, value in ((None, g), (part, local)):
        if abs(value) >= 1e-12:
            continue
        total = Fraction(0)
        for events in seen.values():
            residuals = [y-fractions[k] for k, y in events if selected in (None, k)]
            if residuals:
                total += sum(residuals)/len(residuals)
        if total:
            raise ValueError("tolerance would hide a genuine sign")


def policies(base, g, local, n, m):
    c = offer("clock", base, g, local, n, m)
    if 5 <= n < 15 and m < 2:
        return c, offer("bounded", base, g, local, n, m), offer("free", base, g, local, n, m), base
    return c, c, c, base


def summarize(rows):
    control, _, _, anchor = zip(*rows)
    out = {}
    for key, values in zip(NAMES, zip(*rows)):
        diff = [v-c for v, c in zip(values, control)]
        out[key] = dict(n=len(rows), loss=fmean(values),
                        affected=sum(v-z > EPS for v, z in zip(values, anchor)),
                        worse=sum(x > EPS for x in diff), better=sum(x < -EPS for x in diff),
                        paired_tail=float(cvar95(diff)))
    return out


def audit(folder):
    meta = validate(folder)
    train = load(folder, "fit")
    fit = priors(train)
    exact = [Fraction(1+sum(y for k, y in train if k == i), 2+sum(k == i for k, y in train))
             for i in range(3)]
    groups, counts = defaultdict(list), Counter()
    for idx, h in enumerate(load(folder, "test")):
        side = "A" if idx < meta["flow"]["A"] else "B"
        traces, minutes, mid = [], [], []
        score(h, "bounded", fit, trace=traces)
        seen = defaultdict(list)
        changed = False
        for targets, updates in h:
            if targets:
                tr = traces[len(minutes)]
                rows = []
                changed_now = False
                for (part, y), (_, n, m, g, local) in zip(targets, tr, strict=True):
                    if 5 <= n < 15:
                        rational_check(seen, exact, part, g, local)
                        if (g*local < 0) != disagree(g, local):
                            changed_now = True
                            counts["responses"] += 1
                    predictions = policies(fit[part], g, local, n, m)
                    rows.append([(v-y)**2 for v in predictions])
                changed |= changed_now
                counts["minutes"] += int(changed_now)
                minutes.append([fmean(v) for v in zip(*rows)])
                if 5 <= tr[0][1] < 15:
                    mid.append(minutes[-1])
            for b, part, y in updates:
                seen[b].append((part, y))
        counts["accounts"] += int(changed)
        for name, data in (("full", minutes), ("middle", mid)):
            if data:
                row = [fmean(col) for col in zip(*data)]
                groups[name].append(row)
                groups[name+"_"+side].append(row)
    return dict(changed=counts, comparisons={k: summarize(v) for k, v in groups.items()})


if __name__ == "__main__":
    print(audit(sys.argv[1]))
