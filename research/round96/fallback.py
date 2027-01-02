"""Exploratory fallback assignment after reading the first R96 frontier."""
from collections import Counter
from math import fsum
from statistics import fmean

from research.round50.diagnostic import _tail
from . import boundary as b


def kind(row):
    if row.impossible:
        return "C"
    return "J" if b.worst(row.p, row.q, row.p) > b.B+b.TOL else "S"


def excess(row, x):
    return max(0., b.worst(row.p, row.q, x)-b.B)


def reduction(row):
    old = excess(row, row.p)
    new = excess(row, row.dual)
    if abs(new-max(0., row.hard_cap-b.B)) > b.TOL or new > old+b.TOL:
        raise ValueError("hard-protected optimum missing")
    return 0. if old <= b.TOL else max(0., old-new)


def order(row, rule):
    tag = kind(row)
    if rule in ("repair", "by_school_repair"):
        bucket = int(tag != "J")
    elif rule == "both":
        bucket = "JSC".index(tag)
    elif rule == "severity_only":
        bucket = 0
    else:
        raise ValueError("unknown rule")
    return bucket, -reduction(row), row.tie


def select(rows, k, rule):
    if type(k) is not int or not 0 <= k <= len(rows) or not rows:
        raise ValueError("invalid quota")
    if rule in ("minimax", "random"):
        return b.choose(rows, k, rule)
    if rule == "by_school_repair":
        groups, seats = b.school_quota(rows, k)
        return frozenset(i for s, ix in groups.items()
                         for i in sorted(ix, key=lambda j: order(rows[j], rule))[:seats[s]])
    return frozenset(sorted(range(len(rows)), key=lambda i: order(rows[i], rule))[:k])


def lower(rows, k, by_school=False):
    if by_school:
        groups, seats = b.school_quota(rows, k)
        return sum(lower([rows[i] for i in ix], seats[s]) for s, ix in groups.items())
    totals = Counter(map(kind, rows))
    return totals["C"]+max(0, totals["J"]-k)


def assess(rows, labels, k, rule):
    chosen = select(rows, k, rule)
    cap_mass, positive, gaps = [], [], []
    active = Counter()
    changed = prospective = 0
    for i, (t, y) in enumerate(zip(rows, labels, strict=True)):
        x = t.dual if i in chosen else t.p
        if i in chosen:
            active[t.site] += 1
        changed += abs(x-t.p) > 1e-14
        gaps.append((x-y)**2-(t.p-y)**2)
        possible = excess(t, x)
        prospective += possible > b.TOL
        cap_mass.append(possible)
        positive.append(max(0., b.gap(t.p, t.q, x, y)-b.B))
    site_n = Counter(r.site for r in rows)
    n = len(rows)
    bound = lower(rows, k, rule == "by_school_repair")
    admitted = sum(rows[i].impossible for i in chosen)
    if (len(chosen) != k or prospective < bound or
            (rule in ("both", "repair", "by_school_repair") and prospective != bound) or
            (rule == "both" and admitted != b.seats_bound(rows, k))):
        raise ValueError("coverage certificate failed")
    return dict(minimum=bound, exposed=prospective, conflict_seats=admitted, moved=changed,
                breaches=sum(d > b.TOL for d in positive),
                worst_mean_excess=fmean(cap_mass), mean_excess=fmean(positive),
                cvar_excess=_tail(positive), harmed_p=sum(d > 1e-14 for d in gaps),
                charged_gap_p=(fsum(gaps)+k*b.FEE)/n,
                site_mad=fsum(abs(active[s]-m*k/n) for s, m in site_n.items())/n)


def report(rows, labels):
    result = {}
    for percent in (50, 75, 90):
        k = len(rows)*percent//100
        arms = {name: assess(rows, labels, k, name) for name in
                ("both", "repair", "by_school_repair", "severity_only", "minimax", "random")}
        if any(v["worst_mean_excess"] < arms["severity_only"]["worst_mean_excess"]-b.TOL
               for v in arms.values()):
            raise ValueError("worst-label severity lower bound broken")
        result[str(percent)] = dict(seats=k, variants=arms)
    return dict(groups=dict(C=0, J=0, S=0) | dict(Counter(map(kind, rows))), curves=result)
