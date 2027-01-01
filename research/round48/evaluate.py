"""R48 paired inference, independent references, storage and repair verification."""
from collections import Counter
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.person_risk import paired_risk
from dmpm.safe_strength import ARMS, GATE, IMPACT, MAIN, State, predict
from research.round42.evaluate import EPS, incidence
from research.round43.evaluate import budget_check, measure_rows
from . import correction, matched, opportunity, storage
from .cost import LOCK, PAIR, checkpoint, fit, histories, validate
from .reference import reference

MEASURES = ("mean_harm", "delta_cvar95", "cvar95_harm")


def verify_budget(root, budget, model, scores, state):
    if (budget["protocol"] != LOCK or budget["model"] != digest(encode(model))
            or budget["scores"] != {k: digest(v) for k, v in scores.items()}
            or budget["manifest"] != validate(root)
            or budget["status"] != "PARTIAL" or budget["release"] != "BLOCKED"):
        raise ValueError("different model, data or outcomes")
    budget_check(budget, ARMS, GATE)
    original = {p: [{k: v for k, v in r.items() if k not in ("units", "complete", "violations")}
                    for r in row["runs"]] for p, row in budget["checkpoint"]["arms"].items()}
    if set(original) != set(PAIR) or checkpoint(original) != budget["checkpoint"]:
        raise ValueError("checkpoint accounting")
    for phase in ("serve", "full", "checkpoint"):
        size = (Path(root)/"test").stat().st_size
        size += (Path(root)/"fit").stat().st_size if phase == "full" else len(encode(model))
        for p, s in budget[phase]["arms"].items():
            keys = ("trial", "position", "load_or_fit_cpu_ns", "state_bytes")
            kept = 0
            if phase == "checkpoint":
                variant = "compact" if p == MAIN else "archive"
                kept = state["end"][variant+"_bytes"]+state["accounts"]
            for r in s["runs"]:
                if (any(type(r[k]) is not int for k in keys)
                        or not 0 <= r["load_or_fit_cpu_ns"] <= r["cpu_ns"]
                        or r["state_bytes"] != kept or size != r["payload_bytes"]
                        or len(scores[p])+kept != r["persisted_bytes"]):
                    raise ValueError("byte or clock mismatch")


def compare(rows, sides):
    if len(rows) != len(sides) or set(sides) != {"A", "B"} or len(rows) < 100:
        raise ValueError("insufficient coverage")
    x = np.asarray(rows)
    risk = paired_risk(x, ARMS, seed=48001, draws=2000, alpha=.025)
    prior = x[:, ARMS.index("item")]
    for k, values in zip(ARMS, x.T, strict=True):
        risk["policies"][k]["affected"] = int((values-prior > EPS).sum())
    risk["sides"] = {s: measure_rows([r for r, b in zip(rows, sides) if b == s], ARMS) for s in "AB"}
    risk["incidence"] = {p: incidence(x[:, 0], x[:, ARMS.index(p)], prior, alpha=.025)
                         for p in IMPACT}
    if ((x[:, 0]-prior > EPS) & (x[:, ARMS.index("anchor")]-prior <= EPS)).any():
        raise ValueError("new harm against the protected anchor")
    risk["harm_pass"] = all(r["joint"][1] < 0 for r in risk["incidence"].values())
    risk["passes"] = {}
    for arm in GATE:
        c = risk["contrasts"][arm]
        same = all(r["mean"][MAIN] < r["mean"][arm] for r in risk["sides"].values())
        a, b, d = [c[k]["bootstrap_simultaneous"] for k in MEASURES]
        risk["passes"][arm] = dict(direction=same, mean=bool(a and a[1] < 0),
                                   marginal=bool(b and b[1] <= .001),
                                   paired=bool(d and d[1] <= .01))
    return risk


def audit_one(h, fit_, trace, counts):
    independently = reference(h, fit_)
    state = State()
    difference, index = 0., 0
    w = None
    for ts, cs in h:
        if ts:
            if w is None:
                w = state.w
                counts["low" if w == .72 else "high"] += 1
            if state.w != w:
                raise ValueError("coefficient drift")
            for (k, _), p, other in zip(ts, trace[index], independently[index], strict=True):
                i, a, _, _ = state.components(k, fit_)
                difference = max(difference, abs(p-other))
                if not min(i, a)-EPS <= p <= max(i, a)+EPS:
                    raise ValueError("amplification")
                for y in (0, 1):
                    if (p-y)**2 > (1-w)*(i-y)**2+w*(a-y)**2+EPS:
                        raise ValueError("two-label bound violated")
                counts["audited"] += 1
                counts["non_prior"] += abs(p-i) > EPS
            index += 1
        state.update(cs, fit_)
    if difference > 1e-12 or len(trace) != index or len(independently) != index:
        raise ValueError("independent replay failed")
    return difference


def evaluate(root, budget, arrival):
    meta = validate(root)
    if any(meta[k] != arrival[k] for k in ("support", "flow", "fit_rows", "dropped",
                                           "retained_problems", "removed_problems")):
        raise ValueError("independent metadata counts")
    model = fit(root)
    n = sum(meta["flow"][s] for s in "AB")
    coins = np.random.Generator(np.random.PCG64(48002)).random(n)
    tickets = np.random.Generator(np.random.PCG64(48003)).permutation(n)
    rows, sides, edits, first, counts = [], [], [], [], Counter()
    err = 0.
    stream = zip(histories(root), histories(root, "calendar"), strict=True)
    for j, (h, dates) in enumerate(stream):
        side = "A" if j < meta["flow"]["A"] else "B"
        sides.append(side)
        trace = []
        row = [predict(h, a, model, trace=trace if a == MAIN else None) for a in ARMS]
        rows.append(row)
        if len(dates) != len(trace) or dates != sorted(set(dates)):
            raise ValueError("calendar mismatch")
        err = max(err, audit_one(h, model, trace, counts))
        batch = next(t for t, _ in h if t)
        first.append(fmean((p-y)**2 for p, (_, y) in zip(trace[0], batch, strict=True)))
        counts["active_first"] += any(abs(p-min(.99, max(.01, model[k]))) > EPS
                                      for p, (k, _) in zip(trace[0], batch))
        edits.append(correction.trial(h, model, side, dates[0], int(tickets[j]), bool(coins[j] < .75)))
    if n != len(rows) or counts["audited"] != sum(x["steps"] for x in meta["support"].values()):
        raise ValueError("population mismatch")
    scores = {p: encode(list(col)) for p, col in zip(ARMS, zip(*rows), strict=True)}
    saved = storage.audit(histories(root), model)
    if saved["targets"] != counts["audited"] or saved["replayed_targets"] != saved["targets"]:
        raise ValueError("incomplete storage replay")
    verify_budget(root, budget, model, scores, saved)
    print("verified", counts, "replay max", err, flush=True)
    repair = correction.evaluate(edits)
    if any(repair[k] != arrival["all"]["daily"][k] for k in ("cells", "slots", "no_opportunity")):
        raise ValueError("quota mismatch")
    timing = opportunity.audit(histories(root), model)
    selection = matched.audit(histories(root), model)
    print("behavioral diagnostics validated", flush=True)
    risk = compare(rows, sides)
    mean = {p: m["mean"] for p, m in risk["policies"].items()}
    if (abs(timing["means"]["person48_gain"]-mean["person48"]+mean[MAIN]) > 1e-12
            or any(abs(selection[p]-mean[p]) > 1e-12 for p in (MAIN, "full_signal"))
            or scores[MAIN] != scores["archive"]):
        raise ValueError("unmatched comparisons")
    passes = {}
    for k in GATE:
        passes[k] = (all(risk["passes"][k].values()) and
                     all(budget[q]["paired_cost_pass"][k] for q in ("serve", "full")) and
                     (k not in IMPACT or risk["incidence"][k]["joint"][1] < 0))
    return dict(status="PARTIAL", release="BLOCKED", lock=LOCK, seeds=[48001, 48002, 48003],
                validation=dict(counts, first_day_mean=fmean(first), max_discrepancy=err),
                risk=risk, correction=repair, opportunity=timing, selection=selection, storage=saved,
                all_numeric_checks=all(passes.values()), joint=passes)


def run(root, budget, target, replay=False):
    day = Path(__file__).with_name("arrival.json")
    data = evaluate(root, json.loads(Path(budget).read_bytes()), json.loads(day.read_bytes()))
    body = encode(data)+b"\n"
    if replay:
        if Path(target).read_bytes() != body:
            raise ValueError("result mismatch")
    else:
        with Path(target).open("xb") as f:
            f.write(body)
    print("replayed" if replay else "created", digest(body))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    for field in ("root", "budget", "target"):
        parser.add_argument(field)
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
