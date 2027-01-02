"""R101 fixed-roster synthetic comparison, with literal paired bookkeeping."""
from collections import Counter
import argparse
from hashlib import sha256
from math import fsum
from pathlib import Path
from statistics import fmean

from dmpm.activation_cost import encode
from research.round50.diagnostic import _tail
from . import engine as m, replay

ORIGIN = "6d0e6e1b76d33e5e7fd9550d0f4d0a70432db9edf019c139317fbdc5880cf53c"
EXPECTED = ((157, 9), (51, 34), (5, 8), (2, 30))
BASE = m.BASE/1e6
D = m.T*m.N
EPS = 1e-14


def check_fit():
    raw = Path(m.parent.__file__).read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != ORIGIN or m.fit() != EXPECTED:
        raise ValueError("R99 dependence or development evidence drift")
    for counts in EXPECTED:
        for acc in (50, 80, 94, 100):
            if m.gain(counts, acc) != replay.enum_gain(counts, acc):
                raise ValueError("wrong value of information")
    return EXPECTED


def contrast(a, b):
    pairs = [x-y for x, y in zip(a, b, strict=True)]
    n = len(pairs)
    if n < 8 or n%4:
        raise ValueError("need multiple complete seeds")
    total = fsum(pairs)
    return dict(gap=total/n, harmed=sum(v > EPS for v in pairs),
                helped=sum(v < -EPS for v in pairs), over=sum(v > .008+1e-12 for v in pairs),
                cvar=_tail(pairs), worst_drop=max((total-fsum(pairs[j:j+4]))/(n-4)
                                                for j in range(0, n, 4)))


def summary(values, tickets, telemetry):
    raw = {k: [v/(D*100) for v in vals] for k, vals in values.items()}
    priced, output = {}, {}
    for name, scores in raw.items():
        bill = tickets[name]
        price = bill["total"]/1e6/len(scores)/D
        priced[name] = [x+price for x in scores]
        output[name] = dict(mean=fmean(scores), paid=fmean(scores)+price,
                            raw_vs_hold=contrast(scores, raw["hold"]),
                            bill=dict(bill), marks=dict(telemetry[name]))
    for name in ("hold", "cheap", "prior"):
        # Counterfactual: same outputs without purchased receipts or slot administration.
        priced["free_"+name] = [v+BASE/D for v in raw[name]]
    delta = {k: contrast(priced["route"], y) for k, y in priced.items() if k != "route"}
    for name in m.COMMON:
        if (tickets[name]["total"] != tickets["route"]["total"] or
                tickets[name]["bytes"] != tickets["route"]["bytes"]):
            raise ValueError("paired price drift")
    core = ("free_hold", "free_cheap", "free_prior", "blind", "product", "swap", "locked", "copy")
    tests = {key: dict(mean=delta[key]["gap"] < -EPS,
                       seed=delta[key]["worst_drop"] < -EPS,
                       harm=4*delta[key]["harmed"] <= len(raw["route"]),
                       tail=delta[key]["cvar"] <= .008+1e-12) for key in core}
    return dict(arms=output, route_vs=delta, tests=tests,
                success=all(all(check.values()) for check in tests.values()))


def panel(world, seeds, bins):
    values = {k: [] for k in m.ARMS}
    bills = {k: Counter() for k in m.ARMS}
    marks = {k: Counter() for k in m.ARMS}
    matches = Counter()
    estimated = Counter()
    checked = 0
    for seed in seeds:
        for person in range(4):
            trial = m.scene(seed, person, world)
            base, channels = m.allocate(trial.offers, bins, trial.delay, "route")
            for name in m.ARMS:
                prediction = m.run(trial, bins, name)
                seats, assigned, _, _ = prediction
                if base != seats or (name in m.ROUTED and channels != assigned):
                    raise ValueError("recipient drift")
                if name in ("route", "product", "swap", "blind", "fast_only", "late_only"):
                    estimated[name] += sum(m.benefit(trial.offers[k], bins[trial.offers[k].case], c,
                                                     trial.delay)
                                           for k, c in zip(seats, assigned, strict=True) if k is not None)
                if name == "route":
                    matches["seats"] += len(seats)
                    for k, ch in zip(seats, channels, strict=True):
                        if k is None:
                            continue
                        o = trial.offers[k]
                        matches["occupied"] += 1
                        matches["initial_errors"] += o.echo != trial.truth[k]
                        matches["zero_value"] += not m.benefit(o, bins[o.case], ch, trial.delay)
                        matches["due_after_expiry"] += ch == "L" and not (o.access >> trial.delay)
                elif name in ("blind", "product", "swap"):
                    matches["different_"+name] += channels != assigned
                billed = m.account(trial, name, prediction)
                scored = m.evaluate(trial, prediction)
                checked += replay.check(trial, bins, name, prediction, billed, scored)
                values[name].append(scored[0])
                bills[name].update(billed)
                marks[name].update(scored[2])
    if any(estimated["route"] < estimated[k] for k in ("product", "swap", "blind")):
        raise ValueError("assigned a lower assumed reporting value")
    scale = 4*len(seeds)*100*D
    estimates = {k: dict(predicted=float(v/scale), realized=(sum(values["prior"])-sum(values[k]))/scale)
                 for k, v in estimated.items()}
    return dict(**summary(values, bills, marks), matches=dict(matches), checked=checked,
                assumed_vs_realized=estimates)


def compact(x):
    if isinstance(x, dict):
        return {k: compact(v) for k, v in x.items()}
    return round(x, 10) if isinstance(x, float) else x


def report(formal=False):
    seeds = m.FRESH if formal else m.DEV
    bins = check_fit()
    panels = {w: panel(w, seeds, bins) for w in m.WORLDS}
    return compact(dict(status="PARTIAL", release="BLOCKED", type="synthetic", seeds=list(seeds),
                        n=4*len(seeds), checks=sum(p["checked"] for p in panels.values()),
                        registered_main_pass=panels["ordinary"]["success"], panels=panels))


def run(formal=False, create=False):
    path = Path(__file__).with_name("results.json")
    if create and (not formal or path.exists()):
        raise ValueError("require a new locked formal run")
    data = report(formal)
    if formal:
        body = encode(data)+b"\n"
        if create:
            with path.open("xb") as stream:
                stream.write(body)
        if path.read_bytes().replace(b"\r\n", b"\n") != body:
            raise ValueError("replay changed")
    print({k: v for k, v in data.items() if k != "panels"})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--formal", action="store_true")
    p.add_argument("--create", action="store_true")
    args = p.parse_args()
    run(args.formal, args.create)
