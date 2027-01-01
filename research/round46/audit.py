"""Exploratory only, after inspecting the frozen R46 outcomes. No target writes."""
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path
from statistics import fmean
import sys

from dmpm.activation_cost import encode
from dmpm.person_risk import cvar95
from dmpm.quiz_trust import score as reference
from dmpm.sparse_exit import priors, score
from research.round42.evaluate import EPS
from research.round43.evaluate import measure_rows
from . import correction
from .cost import load, validate

BASE = ("item", "clock", "equal", "sparse")
RULES = ("no_expand", "pause", "damp")
MIXES = ("clock50", "clock90", "clock_dynamic", "equal50", "equal90")
ARMS = BASE+RULES+MIXES


def alternatives(item, clock, equal, sparse, active):
    if not active:
        return clock, equal, equal
    # In the active range clock equals half. Outside it damp returns to equal.
    return max(min(item, clock), min(max(item, clock), sparse)), item, clock


def means(rows):
    return [fmean(col) for col in zip(*rows)]


def losses(h, fit, known, counts):
    traces = {}
    for arm in BASE:
        traces[arm] = []
        score(h, arm, fit, trace=traces[arm])
    for arm in ("clock", "equal", "bounded"):
        other = []
        reference(h, arm, fit, trace=other)
        if arm != "bounded" and other != traces[arm]:
            raise ValueError("joint implementation drift")
        if arm == "bounded":
            bounded = other
    all_minutes, middle, decomposition = [], [], []
    for i, targets in enumerate(t for t, _ in h if t):
        rows, effects = [], []
        for j, (part, y) in enumerate(targets):
            counts["unseen_topic"] += part not in known
            p, n, m, _, _ = traces["sparse"][i][j]
            active = 5 <= n < 15 and m < 2
            b, c, e, s = (traces[k][i][j][0] for k in BASE)
            if active and p != bounded[i][j][0]:
                raise ValueError("bounded reference drift")
            predictions = b, c, e, s, *alternatives(b, c, e, s, active)
            predictions += (.5*(b+c), .1*b+.9*c, .5*(b+c) if active else c,
                            .5*(b+e), .1*b+.9*e)
            rows.append([(q-y)**2 for q in predictions])
            delta = (s-y)**2-(c-y)**2
            larger = abs(s-b) > abs(c-b)+EPS
            if active:
                counts["expanded_m"+str(m)] += int(larger)
                counts["damp_not_postclip"] += int(abs(c-.5*(b+e)) > EPS)
            effects.append([delta if larger else 0., 0. if larger else delta])
        all_minutes.append(means(rows))
        if 5 <= n < 15:
            middle.append(all_minutes[-1])
            decomposition.append(means(effects))
    return means(all_minutes), means(middle) if middle else None, decomposition, traces["sparse"]


def panel(entries):
    rows = [r for _, r in entries]
    out = measure_rows(rows, ARMS)
    out["pools"] = {s: measure_rows([r for side, r in entries if side == s], ARMS) for s in "AB"}
    out["relative_clock"] = {}
    for k, name in enumerate(ARMS):
        out["relative_clock"][name] = dict(
            new=sum(r[k]-r[0] > EPS >= r[1]-r[0] for r in rows),
            spared=sum(r[1]-r[0] > EPS >= r[k]-r[0] for r in rows),
            paired_cvar95=float(cvar95([r[k]-r[1] for r in rows])))
    out["relative_equal"] = {}
    for k, name in enumerate(ARMS):
        out["relative_equal"][name] = dict(
            new=sum(r[k]-r[0] > EPS >= r[2]-r[0] for r in rows),
            spared=sum(r[2]-r[0] > EPS >= r[k]-r[0] for r in rows),
            paired_cvar95=float(cvar95([r[k]-r[2] for r in rows])))
    return out


def directional(t, f, mu, eps):
    """Independent of orientation labels. A sensitivity penalty, not a guarantee."""
    if eps < 0 or not t:
        raise ValueError("invalid sensitivity")
    d = [x-y for x, y in zip(t, f, strict=True)]
    advantage = fmean(z*(2*m-x-y) for z, m, x, y in zip(d, mu, t, f, strict=True))
    price = correction.COST+2*eps*fmean(map(abs, d))
    return advantage > price, -advantage > price


def proposal(h, fit, trace, side, r):
    seen = Counter()
    source = topic = None
    i = 0
    for targets, updates in h:
        if targets:
            if trace[i][0][1] >= 5:
                break
            i += 1
        for b, k, _ in updates:
            if source is None:
                source, topic = b, k
            seen[b] += 1
    else:
        raise ValueError("no decision")
    # Keep exactly the same decision minute even if removing a source crosses n=5.
    excluded = [[t, [v for v in u if v[0] != source]] for t, u in h]
    alt, external = [], []
    score(correction.flip(h), "sparse", fit, trace=alt)
    score(excluded, "sparse", fit, trace=external)
    t, f, mu = [[p[0] for p in tr[i]] for tr in (trace, alt, external)]
    if external[i][0][1] != len(seen)-1:
        raise ValueError("incomplete exclusion")
    size = seen[source]
    cell = (side, any(k == topic for k, _ in targets),
            0 if size < 5 else 1 if size == 5 else 2 if size < 15 else 3)
    take = r["predicted"] > 0
    return dict(cell=cell, sources=len(seen), take=take, repair=r["repair"], corrupt=r["corrupt"],
                current=r["current"], gain=.75*r["repair"]+.25*r["corrupt"],
                drop=directional(t, f, mu, 0.),
                cautious=directional(t, f, mu, .01))


def allocation(rows):
    n = len(rows)
    def expected(key):
        groups = defaultdict(list)
        for r in rows:
            groups[key(r)].append(r)
        total = variance = eligible = mixed = 0
        for members in groups.values():
            k = sum(x["take"] for x in members)
            size = len(members)
            average = fmean(x["gain"] for x in members)
            total += k*average
            if 0 < k < size:
                eligible += size
                mixed += 1
                ss = sum((x["gain"]-average)**2 for x in members)
                variance += k*(size-k)*ss/(size*(size-1))
        return dict(mean=total/n, randomization_sd=sqrt(variance)/n, exchangeable=eligible,
                    mixed_cells=mixed, cells=len(groups))
    out = dict(random=expected(lambda r: 0), matched=expected(lambda r: r["cell"]),
               plus_count=expected(lambda r: (r["cell"], r["sources"])),
               selected=fmean(r["take"]*r["gain"] for r in rows))
    for key in ("drop", "cautious"):
        gains = [.75*r[key][0]*r["repair"]+.25*r[key][1]*r["corrupt"] for r in rows]
        now = [2*(r["current"]+correction.COST) for r in rows]
        immediate = [.75*r[key][0]*(v-correction.COST)-.25*r[key][1]*(v+correction.COST)
                     for v, r in zip(now, rows)]
        out[key] = dict(current=fmean(immediate), repair_accept=sum(r[key][0] for r in rows),
                        corrupt_accept=sum(r[key][1] for r in rows), gain=fmean(gains),
                        hurt=sum(x < 0 for x in gains),
                        pools={s: fmean(g for g, r in zip(gains, rows) if r["cell"][0] == s)
                               for s in "AB"})
    return out


def break_even(budget):
    """Price sensitivity only. Hold RSS and OS write charges fixed."""
    from dmpm.sparse_exit import GATE
    from research.round43.evaluate import budget_check
    from dmpm.sparse_exit import ARMS as primary
    budget_check(budget, primary, GATE)
    out = {}
    for phase in ("serve", "full"):
        arms = budget[phase]["arms"]
        p = arms["sparse"]
        bounds = []
        for name in GATE:
            ref = arms[name]
            bounds.append((ref["median_cpu_ns"]/p["median_cpu_ns"], name, "cpu"))
            for i, (r, s) in enumerate(zip(p["runs"], ref["runs"], strict=True)):
                fixed = r["write_bytes"]/2**30
                bounds.append(((s["units"]-fixed)/(r["units"]-fixed), name, "trial_"+str(i)))
        limit, control, term = min(bounds)
        out[phase] = dict(factor=limit, control=control, term=term,
                          zero_fit_cpu=sum(r["load_or_fit_cpu_ns"] == 0
                                           for a in arms.values() for r in a["runs"]))
    return out


def run(folder):
    meta = validate(folder)
    training = load(folder, "fit")
    fit = priors(training)
    known = {k for k, _ in training}
    full, middle, crossed, effects, revisions = [], [], [], [], []
    counts = Counter()
    for i, h in enumerate(load(folder, "test")):
        side = "A" if i < meta["flow"]["A"] else "B"
        all_loss, mid, parts, trace = losses(h, fit, known, counts)
        full.append((side, all_loss))
        if mid:
            middle.append((side, mid))
            if mid[3]-mid[0] > EPS >= mid[1]-mid[0]:
                counts["new_"+side] += 1
                crossed.append(mid)
                effects.append(means(parts))
        r = correction.contrast(h, fit, trace)
        if r:
            revisions.append(proposal(h, fit, trace, side, r))
    import json
    price = break_even(json.loads(Path(__file__).with_name("budget.json").read_bytes()))
    return dict(break_even=price, status="PARTIAL", release="BLOCKED", exploratory=True, counts=counts,
                full=panel(full), middle=panel(middle), new=measure_rows(crossed, ARMS),
                expanded_and_other=means(effects) if effects else None,
                allocation=allocation(revisions))


if __name__ == "__main__":
    body = encode(run(sys.argv[1]))+b"\n"
    dest = Path(sys.argv[2])
    if sys.argv[3:] == ["--replay"]:
        if dest.read_bytes() != body:
            raise ValueError("mismatch")
    elif len(sys.argv) == 3:
        with dest.open("xb") as f:
            f.write(body)
    else:
        raise ValueError("unexpected options")
