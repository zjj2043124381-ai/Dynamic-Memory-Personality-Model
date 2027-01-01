"""R48 v1. Post-hoc synthetic replacement severity, in units of Brier per account.

Replay with python -B -m research.round48.severity ../pilot ../sealed --replay
Only pilot labels train the table. Original rankings and the main tests stay fixed.
"""
from collections import defaultdict
import json
from math import fsum
from pathlib import Path
from statistics import fmean

import numpy as np

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from . import correction, cost, repair
from .source import checksum

PILOT = "113a1ee558869f44e81ab0fc48c2e8d3a45d4d6da07deae5236fb6f473167eac"
TABLE = "fe2670a820f279225aabb81f2b3530e42f1cfde923acc3090079d4d87376ed8e"
MASS = 48


def _rows(folder, pilot):
    if pilot:
        path = Path(folder)
        if checksum(path/"manifest") != PILOT:
            raise ValueError("wrong pilot")
        meta = json.loads((path/"manifest").read_bytes())
        if not meta["pilot"] or any(checksum(path/k) != v for k, v in meta["hashes"].items()):
            raise ValueError("development drift")
    else:
        meta = cost.validate(folder)
    flow = meta["flow"]
    n = flow["P"] if pilot else flow["A"]+flow["B"]
    seed = 48004 if pilot else 48002
    truth = np.random.default_rng(seed).random(n) < .75
    tickets = np.random.default_rng(seed+1).permutation(n)
    prior = cost.fit(folder)
    stream = zip(cost.histories(folder), cost.histories(folder, "calendar"),
                 tickets, truth, strict=True)
    for j, (h, days, ticket, genuine) in enumerate(stream):
        bank = "P" if pilot else "A" if j < flow["A"] else "B"
        yield correction.trial(h, prior, bank, days[0], int(ticket), bool(genuine))


def key(score, support, changed):
    """Only first-day fields, available for both proposed histories."""
    gross = score+correction.COST
    band = 0 if gross == 0 else (1 if gross > 0 else -1)*(1+(abs(gross) > .001))
    return (band, int(support >= 6)+int(support >= 15), int(changed))


def _gross(row):
    return repair._effects(row["losses"])[2]


def learn(rows):
    # Joint probability-weighted magnitudes for positive/negative changes
    # under genuine and corrupt proposals. Include zero outcomes in each mean.
    groups = defaultdict(list)
    for r in rows:
        z = _gross(r)
        bad = int(not r["genuine"])
        groups[key(r["score"], r["support"], r["changed"])].append(
            (bad, (1-bad)*max(z, 0.), (1-bad)*max(-z, 0.), bad*max(z, 0.), bad*max(-z, 0.)))
    pooled = [v for vs in groups.values() for v in vs]
    if not pooled:
        raise ValueError("empty development")
    base = tuple(map(fmean, zip(*pooled)))
    table = {k: tuple((fsum(values)+MASS*mu)/(len(g)+MASS)
                      for values, mu in zip(zip(*g), base)) for k, g in groups.items()}
    return base, table


def table_id(model):
    base, table = model
    return digest(encode([MASS, base, sorted(table.items())]))


def estimate(model, score, support, changed):
    base, table = model
    bad, plus, minus, false_plus, false_minus = table.get(key(score, support, changed), base)
    return plus-minus+false_plus-false_minus-correction.COST, bad, false_minus


def allocate(rows, model):
    """Freeze every choice before using follow-up, hidden truth or losses."""
    weights, cells, slots, _ = repair._allocate(rows)
    pred, visible = {}, []
    for r in rows:
        t = r["ticket"]
        pred[t] = estimate(model, r["score"], r["support"], r["changed"])
        visible.append(dict(ticket=t, day=r["day"], bank=r["bank"],
                            support=r["support"], score=pred[t][0]))
    ranked = repair._allocate(visible)[0]["ranked"]
    keep = {t: 1 for t in ranked if pred[t][0] >= 0}
    # Preserve the exact reduced quota in every original stratum.
    same = {}
    for cell in cells.values():
        fraction = sum(t in keep for _, t in cell)/len(cell)
        same.update({t: fraction for _, t in cell})
    chosen = {k: weights[k] for k in ("ranked", "ticket", "uniform")}
    chosen.update(calibrated=ranked, abstain=keep, matched_uniform=same)
    return chosen, pred, slots


def describe(rows, mask, pred):
    """Uniform severity is expected total loss divided by expected count."""
    terms = []
    for r in rows:
        w = mask.get(r["ticket"], 0.)
        if w:
            gain = _gross(r)-r["fee"]
            fixed = fmean(v[0] for v in r["losses"])-fmean(r["fixed_w"])-r["fee"]
            first = r["losses"][0]
            expected, bad, burden = pred[r["ticket"]]
            terms.append(dict(weight=w, hurt=int(gain < 0), positive=max(gain, 0.),
                              burden=max(-gain, 0.), gain=gain, fixed_w=fixed,
                              genuine_gain=gain if r["genuine"] else 0.,
                              corrupt_gain=gain if not r["genuine"] else 0.,
                              forecast_first=r["score"], first=first[0]-first[3]-r["fee"],
                              added_hurt=int(gain < 0 <= fixed), avoided_hurt=int(fixed < 0 <= gain),
                              forecast=expected, expected_corrupt=bad, corrupt=int(not r["genuine"]),
                              expected_corrupt_gross_burden=burden,
                              corrupt_gross_burden=0. if r["genuine"] else max(-gain-r["fee"], 0.)))
    def total(name):
        return fsum(t["weight"]*t[name] for t in terms)
    n = fsum(t["weight"] for t in terms)
    hurt = total("hurt")
    counts = ("hurt", "added_hurt", "avoided_hurt", "expected_corrupt", "corrupt")
    metrics = ("gain", "positive", "burden", "fixed_w", "genuine_gain", "corrupt_gain",
               "forecast_first", "first", "forecast", "expected_corrupt_gross_burden",
               "corrupt_gross_burden")
    return dict(n=len(rows), accepted=n, coverage=n/len(rows),
                gain_per_accept=total("gain")/n if n else None,
                severity=total("burden")/hurt if hurt else None,
                hurt_per_accept=hurt/n if n else None,
                **{k: total(k) for k in counts}, **{k: total(k)/len(rows) for k in metrics})


def run(pilot, sealed):
    trained = list(_rows(pilot, True))
    model = learn(trained)
    if table_id(model) != TABLE:
        raise ValueError("development model drift")
    rows = list(_rows(sealed, False))
    masks, pred, slots = allocate(rows, model)
    panels = {"all": rows, **{b: [r for r in rows if r["bank"] == b] for b in "AB"}}
    result = {k: {name: describe(g, w, pred) for name, w in masks.items()}
              for k, g in panels.items()}
    return dict(version=1, status="PARTIAL", release="BLOCKED", post_hoc=True,
                synthetic=True, primary_replaced=False, deployment_cost_measured=False,
                pilot_n=len(trained), occupied_cells=len(model[1]), shrinkage=MASS,
                pilot_manifest=PILOT, table=TABLE, original_manifest=cost.MANIFEST,
                pilot_seeds=[48004, 48005], original_seeds=[48002, 48003], slots=slots,
                unit="Net Brier per panel account over up to four days. Positive is better.",
                scope="Offline daily rosters. Both calibration and original rankings use the same tickets.",
                panels=result)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("pilot")
    parser.add_argument("sealed")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_suffix(".json")
    body = encode(run(args.pilot, args.sealed))+b"\n"
    if args.replay:
        if path.read_bytes() != body:
            raise ValueError("severity mismatch")
    else:
        with path.open("xb") as f:
            f.write(body)
    print("verified" if args.replay else "created", checksum(path))
