"""R99 paired synthetic replay and compact aggregate export. No external data."""
import argparse
from collections import Counter, defaultdict
from math import fsum
from pathlib import Path
from statistics import fmean

from dmpm.activation_cost import encode
from research.round50.diagnostic import _tail
from . import engine as m, replay

EPS = 1e-14
STATUS = {"status": "PARTIAL", "release": "BLOCKED", "type": "synthetic"}
FEE = m.SEATS*m.PRICE/(3*m.N)


def scores(v, trial):
    loss = [(x - (1+trial.answers[j%m.N])/2)**2 for j, x in enumerate(v)]
    focal = loss[trial.focal::m.N]
    if len(loss) != 36 or len(focal) != 3:
        raise ValueError("invalid history")
    return (fmean(loss), fmean(focal), (fsum(loss)-fsum(focal))/33,
            sum(v[j]*trial.answers[j%m.N] <= .5*trial.answers[j%m.N]
                for j in range(trial.focal, 36, m.N)))


def diff(a, b, index=0):
    return [left[index]-right[index] for left, right in zip(a, b, strict=True)]


def deletion_worst(delta):
    # Four people in each seed. No re-fitting or reselection after deletion.
    if not delta or len(delta)%4:
        raise ValueError("missing seed block")
    if len(delta) == 4:
        return None
    total = fsum(delta)
    return max((total-fsum(delta[j:j+4]))/(len(delta)-4) for j in range(0, len(delta), 4))


def summarize(arms):
    answer = {}
    for name, data in arms.items():
        excess = diff(data, arms["hold"])
        mean = fmean(excess)
        deleted = deletion_worst(excess)
        answer[name] = dict(
            raw=fmean(v[0] for v in data), focal=fmean(v[1] for v in data),
            other=fmean(v[2] for v in data), focal_misses=sum(v[3] for v in data),
            harmed=sum(d > EPS for d in excess), helped=sum(d < -EPS for d in excess),
            over=sum(d > .008+1e-12 for d in excess), tail=_tail(excess),
            net_gap=mean+FEE, fee_free_gap=mean, break_even=-mean*3*m.N/m.SEATS,
            deletion_gap=None if deleted is None else deleted+FEE)
    return answer


def gates(stats, n):
    g = stats["guard"]
    return dict(net=g["net_gap"] < -EPS, harm=4*g["harmed"] <= n, tail=g["tail"] <= .008+1e-12,
                focal=g["focal"] < stats["hold"]["focal"]-EPS,
                robust=g["deletion_gap"] is not None and g["deletion_gap"] < -EPS,
                local=g["raw"] < stats["local"]["raw"]-EPS,
                random=g["raw"] < stats["random_trace"]["raw"]-EPS)


def counterfactual(vectors):
    clean = vectors["clean"]
    if vectors["read"] != clean:
        raise ValueError("reading without writing leaked into the future")
    return {name: dict(overall=fmean(diff(data, clean)), focal=fmean(diff(data, clean, 1)),
                       other=fmean(diff(data, clean, 2)), focal_misses=sum(v[3] for v in data))
            for name, data in vectors.items()}


def panel(world, seeds):
    arms = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    counts = defaultdict(Counter)
    work = defaultdict(lambda: defaultdict(Counter))
    immediate = Counter()
    compared = 0
    for seed in seeds:
        for person in range(4):
            for fault in m.FAULTS:
                trial = m.fixture(seed, person, fault, world)
                immediate[fault] += trial.first[trial.focal] != trial.answers[trial.focal]
                full = fault == "loop" or world == "repeat"
                same = None
                for action in m.ARMS if full else ("hold",):
                    output = m.run(trial, action)
                    compared += replay.check(trial, action, output)
                    seats, values, repairs, ops = output
                    if same is None:
                        same = seats
                    if action != "random_trace" and seats != same:
                        raise ValueError("unmatched recipients")
                    for name in m.MEMORY:
                        arms[fault][name][action].append(scores(values[name], trial))
                        if fault == "loop":
                            work[name][action].update(ops[name])
                    if fault != "loop":
                        continue
                    c = counts[action]
                    c["seats"] += len(seats)
                    c["targeted"] += trial.focal in seats
                    c["received"] += sum(trial.receipts[j] is not None for j in seats)
                    c["cue_conflicts"] += sum(trial.tape.offer.echo[j] != trial.tape.offer.cue[j]
                                              for j in seats)
                    c["actions"] += len(repairs)
                    for key, op, val in repairs:
                        c["wrong_insert"] += val is not None and val != trial.answers[key]
                        c["false_repair"] += op != "append" and trial.tape.offer.echo[key] == trial.answers[key]
                        c["repair_target"] += key == trial.focal
    n = len(seeds)*4
    if tuple(immediate[f] for f in m.FAULTS) != (0, n, n, n):
        raise ValueError("first fault changed")
    for c in counts.values():
        if c["seats"] != n*m.SEATS:
            raise ValueError("inconsistent price")
    delta = {name: counterfactual({fault: arms[fault][name]["hold"] for fault in m.FAULTS})
             for name in m.MEMORY}
    focus = {name: summarize(mapping) for name, mapping in arms["loop"].items()}
    agreement = {name: gates(stats, n) for name, stats in focus.items()}
    # Sparse and exact-key dual share access counts but perform different arithmetic.
    for action in m.ARMS:
        if work["dual"][action] != work["sparse"][action]:
            raise ValueError("exact-key operations unequal")
    del work["dual"]
    extra = {}
    if world == "repeat":
        extra = {fault: {name: {a: x for a, x in summarize(arms[fault][name]).items()
                                if a in ("hold", "trace", "guard", "veto")}
                         for name in m.MEMORY} for fault in ("clean", "write", "read")}
    return dict(immediate=dict(immediate), counterfactual=delta, loop=focus, gates=agreement,
                selected=counts, operations=work, checks=compared, controls=extra)


def _round(value):
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    return round(value, 10) if type(value) is float else value


def report(seeds=m.DEV):
    if tuple(seeds) not in (m.DEV, m.FORMAL):
        raise ValueError("use exactly one declared panel")
    worlds = {key: panel(key, seeds) for key in m.WORLDS}
    main = worlds["repeat"]
    propagation = {name: d["loop"]["focal"] > EPS for name, d in main["counterfactual"].items()}
    passed = all(all(g.values()) for g in main["gates"].values())
    return _round(dict(**STATUS, people=4*len(seeds), seeds=list(seeds), forecasts_per_arm=144*len(seeds),
                       per_seat=m.PRICE, fee_per_forecast=FEE, checks=sum(v["checks"] for v in worlds.values()),
                       primary_pass=passed, propagation=propagation, worlds=worlds))


def run(formal=False, create=False):
    path = Path(__file__).with_name("results.json")
    if create and (not formal or path.exists()):
        raise ValueError("only a new locked formal aggregate can be written")
    obj = report(m.FORMAL if formal else m.DEV)
    if formal:
        raw = encode(obj)+b"\n"
        if create:
            with path.open("xb") as out:
                out.write(raw)
        if raw != path.read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError("R99 replay mismatch")
    print({k: v for k, v in obj.items() if k != "worlds"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--formal", action="store_true")
    cli.add_argument("--create", action="store_true")
    args = cli.parse_args()
    run(args.formal, args.create)
