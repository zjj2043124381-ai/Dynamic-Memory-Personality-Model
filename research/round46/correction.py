"""Paired intervention on the first context step. No natural revision labels."""
from collections import Counter
from statistics import fmean

from dmpm.sparse_exit import score

COST = .000025


def decision(stored, proposed):
    if not stored or len(stored) != len(proposed):
        raise ValueError("unaligned offers")
    return .5*fmean((x-y)**2 for x, y in zip(stored, proposed))-COST


def flip(history):
    """Reconstruct the counterfactual prefix by substituting exactly one label."""
    for j, (targets, context) in enumerate(history):
        if context:
            src, k, y = context[0]
            altered = [[src, k, 1-y], *context[1:]]
            return [*history[:j], [targets, altered], *history[j+1:]]
    raise ValueError("no released event")


def contrast(history, fit, factual):
    start = next((i for i, row in enumerate(factual) if row[0][1] >= 5), None)
    if start is None:
        return None
    alt = []
    score(flip(history), "sparse", fit, trace=alt)
    targets = [t for t, _ in history if t]
    t = [p[0] for p in factual[start]]
    f = [p[0] for p in alt[start]]
    # This symmetric rule cannot infer the orientation of the proposed edit.
    predicted = decision(f, t)
    factual_loss, alt_loss = [], []
    for j in range(start, min(start+4, len(targets))):
        def loss(trace):
            return fmean((p[0]-y)**2 for p, (_, y) in zip(trace[j], targets[j], strict=True))
        factual_loss.append(loss(factual))
        alt_loss.append(loss(alt))
    good, bad = fmean(factual_loss), fmean(alt_loss)
    return dict(h=len(factual_loss), steps=sum(map(len, targets[start:start+4])),
                predicted=predicted, current=.5*(alt_loss[0]-factual_loss[0])-COST,
                repair=bad-good-COST, corrupt=good-bad-COST, keep=.75*bad+.25*good)


def summarize(rows):
    def policy(name):
        totals = Counter()
        for r in rows:
            take = name == "always" or (name == "selective" and r["predicted"] > 0)
            actual = .75*r["repair"]+.25*r["corrupt"]
            totals["loss"] += r["keep"]-take*actual
            if not take:
                continue
            totals["accepted"] += 1
            totals["four_minutes"] += r["h"] == 4
            totals["gain"] += actual
            totals["predicted"] += r["predicted"]
            totals["current_minus_predicted"] += r["current"]-r["predicted"]
            totals["future_minus_current"] += actual-r["current"]
            totals["hurt"] += actual < 0
            for k in ("repair", "corrupt"):
                totals[k] += r[k]
                totals[k+"_hurt"] += r[k] < 0
        n = len(rows)
        a = totals["accepted"]
        return dict(accepted=a, four_minutes=totals["four_minutes"], loss=totals["loss"]/n,
                    gain=totals["gain"]/n, predicted=totals["predicted"]/n,
                    signed_error=(totals["predicted"]-totals["gain"])/n,
                    current_minus_predicted=totals["current_minus_predicted"]/n,
                    future_minus_current=totals["future_minus_current"]/n,
                    hurt=totals["hurt"], repair_hurt=totals["repair_hurt"],
                    corrupt_hurt=totals["corrupt_hurt"],
                    repair_per_accepted=totals["repair"]/a if a else None,
                    corrupt_per_accepted=totals["corrupt"]/a if a else None)
    return dict(n=len(rows), horizon=Counter(str(r["h"]) for r in rows),
                steps=sum(r["steps"] for r in rows), minutes=sum(r["h"] for r in rows),
                policies={k: policy(k) for k in ("never", "always", "selective")})
