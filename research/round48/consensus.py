"""Evaluate the amendment in FOLLOWUP.md on already-scored R48 accounts.

Compares the unmetered, uncollapsed forecast stream with the independently
metered cache. The oracle results are never read to generate a forecast.
"""
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm import consensus_strength as proposal
from dmpm.person_risk import cvar95
from dmpm.safe_strength import State, predict
from . import cache, cost

SPEC = "e9e5e1a8ed4b300da3ff75f28c8459affe8192f3"
EPS = 1e-14
CONTROLS = cache.ARMS+("item", "anchor")


def _verify(h, model, traces, counts):
    """Rebuild the action independently from three frozen control traces."""
    at = 0
    state = State()
    for ts, cs in h:
        if ts:
            for j, (k, _) in enumerate(ts):
                i, a, _, _ = state.components(k, model)
                m = traces["person48"][at][j]
                fast = traces["q"][at][j][0]
                short = traces["window"][at][j][0]
                middle = sorted((m, fast, short))[1]
                w = state.w
                low = max(min(i, a), 1-((1-w)*(1-i)**2+w*(1-a)**2)**.5)
                high = min(max(i, a), ((1-w)*i*i+w*a*a)**.5)
                if low > high+EPS:
                    raise ValueError("empty interval")
                for arm, raw in zip(proposal.ARMS, (middle, fast, short, middle), strict=True):
                    p = traces[arm][at][j]
                    bounded = arm != "unprotected"
                    expected = min(high, max(low, raw)) if bounded else raw
                    if abs(p-expected) > 1e-12:
                        raise ValueError("independent direction mismatch")
                    outside = p < low-EPS or p > high+EPS
                    if outside and bounded:
                        raise ValueError("violated personal envelope")
                    c = counts[arm]
                    c["outside"] += int(outside)
                    c["different_switch"] += int(abs(p-traces["switch"][at][j]) > EPS)
                    c["different_person48"] += int(abs(p-m) > EPS)
                    c["non_prior"] += int(abs(p-i) > EPS)
                    c["targets"] += 1
            at += 1
        state.update(cs, model)
    if not at or any(len(v) != at for v in traces.values()):
        raise ValueError("broken trace")


def describe(scores, split):
    prior = scores["item"]
    out = {}
    for arm in proposal.ARMS:
        values = scores[arm]
        affected = values > prior+EPS
        if arm != "unprotected" and np.any(affected & (scores["anchor"] <= prior+EPS)):
            raise ValueError("new crossing relative to the protected anchor")
        paired = {}
        for name in CONTROLS:
            diff = values-scores[name]
            base = scores[name] > prior+EPS
            paired[name] = dict(mean_delta=float(diff.mean()), tail_delta=float(cvar95(diff)),
                                new=int((affected & ~base).sum()), spared=int((~affected & base).sum()),
                                worse=int((diff > EPS).sum()), better=int((diff < -EPS).sum()))
        out[arm] = dict(mean=float(values.mean()), affected=int(affected.sum()),
                        A=fmean(values[:split]), B=fmean(values[split:]),
                        tail=float(cvar95(values)), against=paired)
    return out


def evaluate(root, ledger):
    manifest = cost.validate(root)
    model = cost.fit(root)
    old = json.loads(Path(__file__).with_name("budget.json").read_bytes())
    columns = {k: [] for k in (*proposal.ARMS, *CONTROLS)}
    counts = {k: dict(outside=0, different_switch=0, different_person48=0,
                      non_prior=0, targets=0) for k in proposal.ARMS}
    for h in cost.histories(root):
        traces = {k: [] for k in (*proposal.ARMS, "person48", "q", "window", "switch")}
        for arm, col in columns.items():
            fn = proposal.predict if arm in proposal.ARMS else predict
            col.append(fn(h, arm, model, trace=traces.get(arm)))
        _verify(h, model, traces, counts)
    hashes = {k: digest(encode(v)) for k, v in columns.items()}
    n = sum(manifest["flow"][s] for s in "AB")
    m = sum(manifest["support"][s]["steps"] for s in "AB")
    if (any(len(v) != n for v in columns.values()) or any(x["targets"] != m for x in counts.values())
            or any(hashes[k] != old["scores"][k] for k in CONTROLS)
            or ledger["scores"] != {k: hashes[k] for k in ("consensus", *cache.ARMS)}):
        raise ValueError("reference, cost, or support mismatch")
    return dict(status="PARTIAL", release="BLOCKED", exploratory=True, reused_panel=True,
                amendment=SPEC, accounts=n, targets=m, scores=hashes, counts=counts,
                results=describe({k: np.asarray(v) for k, v in columns.items()}, manifest["flow"]["A"]),
                cost_pass={a: all(ledger[p]["paired_cost_pass"][a] for p in ("serve", "full"))
                           for a in cache.ARMS})


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    ledger = json.loads(Path(__file__).with_name("consensus_budget.json").read_bytes())
    body = encode(evaluate(args.folder, ledger))+b"\n"
    path = Path(__file__).with_suffix(".json")
    if args.replay:
        if body != path.read_bytes():
            raise ValueError("non-identical follow-up")
    else:
        with path.open("xb") as out:
            out.write(body)
    print(digest(body))
