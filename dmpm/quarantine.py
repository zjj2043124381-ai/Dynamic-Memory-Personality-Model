"""When to quarantine or retrieve conflicting evidence in a three-action task.

All predictors see only earlier feedback. The two public CSVs stay local.
See REVERSAL.md for the fixed comparisons, provenance and limitations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import reversal as r


BLOBS = ("221334bb9b081a3f9dfdc23bc0c0e77cbfbdb9c4",
         "608b97547db8a0bee3ba2e402376652717e4837b")
MEMORY = ("full", "cut_store", "recover")
RIVALS = ("Q", "window", "dual", "shared")
FITTED = MEMORY + RIVALS + ("linked", "noL")
PAIRS = (
    ("A", "B"), ("A", "C"), ("B", "D"), ("C", "D"), ("A", "D"),
    ("A", "neutral"), ("neutral", "C"), ("C", "return"),
    ("full", "cut_store"), ("cut_store", "recover"), ("full", "recover"),
    ("noL", "linked"), ("equal", "adaptive"), ("recover", "adaptive"),
    ("pool", "adaptive"),
) + tuple((k, m) for m in ("adaptive", "linked") for k in RIVALS)
QUESTIONS = (("rate", "history"), ("history", "conflict"), ("rate", "conflict"))


def decode(responses, outcomes, people=50, slots=1000):
    """Action -1/+1 means a card, zero means no card. A probe has hint -1/+1."""
    a, b = [csv.reader(io.StringIO(data.decode("utf-8"))) for data in (responses, outcomes)]
    header = ["subject", *map(str, range(slots))]
    if next(a, None) != header+["condition"] or next(b, None) != header:
        raise ValueError("bad trial columns")
    groups = []
    rows = np.zeros((people, slots, 3))
    rows[..., 2] = 1.  # dummy layout, removed from both studies
    hints = np.zeros((people, slots))
    for i, (ra, rb) in enumerate(zip(a, b, strict=True)):
        if (i >= people or len(ra) != slots+2 or len(rb) != slots+1 or
                ra[0] != str(i) or rb[0] != str(i) or ra[-1] not in ("regular", "irregular")):
            raise ValueError("bad subject, condition or trial count")
        groups.append(ra[-1])
        for j, (x, y) in enumerate(zip(ra[1:-1], rb[1:], strict=True)):
            if x == y == "":
                continue
            if x == "2.0" and y in ("2.0", "3.0"):
                hints[i, j] = 2*float(y)-5
            elif x in ("0.0", "1.0") and y in ("0.0", "1.0"):
                rows[i, j, :2] = 2*float(x)-1, 2*float(y)-1
            else:
                raise ValueError("invalid pairing of response and observation")
    if len(groups) != people:
        raise ValueError("incomplete panel")
    return rows, hints, np.array(groups)


def cohort(responses, outcomes):
    for data, expected in zip((responses, outcomes), BLOBS):
        obj = b"blob %d\0" % len(data) + data
        if hashlib.sha1(obj, usedforsecurity=False).hexdigest() != expected:
            raise ValueError("wrong data file or line endings")
    rows, hints, groups = decode(responses, outcomes)
    if (groups == "regular").sum() != 27:
        raise ValueError("unexpected group sizes")
    return rows, hints, groups


def archive(rows, width, *, audit=False):
    """Read full, clean, reinstated, neutralized, B and D for each card.

    Pending conflict mass ages only on later feedback for that same card.
    Two such observations make it eligible. Read eligible mass of a given
    sign only while the last two outcomes both support that sign. Never move
    retrieved mass back into storage. A read at t cannot see feedback at t.
    """
    short = [[], []]
    played, losses = [0, 0], [0, 0]
    # Within each card, mass by negative / positive outcome.
    clean = [[0., 0.] for _ in range(2)]
    blocked = [[0., 0.] for _ in range(2)]
    lag = [[[0., 0.] for _ in range(2)] for _ in range(2)]
    recent = [[0., 0.] for _ in range(2)]
    for tick, (a, reward, _) in enumerate(rows):
        scores = []
        for k in (0, 1):
            s = w = un = uw = 0.
            for z in short[k]:
                mass = z.weight*z.access
                w += mass
                s += mass*z.reward
                if not z.conflicted:
                    un += mass*z.reward
                    uw += mass
            neg, pos = clean[k]
            cn, cp = blocked[k]
            signal, size = pos-neg, neg+pos
            all_s, all_w = signal+cp-cn, size+cp+cn
            admit = 0.
            direction = 0.
            if recent[k][0] == recent[k][1] != 0:
                direction = recent[k][0]
                j = int(direction > 0)
                admit = blocked[k][j]-lag[k][0][j]-lag[k][1][j]
            scores.append(((s+all_s)/(1+w+all_w), (s+signal)/(1+w+size),
                           (s+signal+admit*recent[k][0])/(1+w+size+admit),
                           (s+signal)/(1+w+all_w), (un+all_s)/(1+uw+all_w),
                           (un+signal)/(1+uw+size)))
            if audit:
                # Same recent sign, different access to old evidence.
                eligible = cn+cp-sum(lag[k][0])-sum(lag[k][1])
                def extra(v, n, strength):
                    m = strength if direction else 0.
                    return (s+v+direction*m)/(1+w+n+m)
                scores[-1] += (extra(signal, size, eligible/2),
                               extra(signal, size, 1.),
                               extra(signal, size, played[k]/8),
                               extra(0., 0., 1.), direction)
        yield np.subtract(scores[1], scores[0])
        if a:
            k = int(a > 0)
            recent[k] = [recent[k][1], reward]
            lag[k] = [lag[k][1], [0., 0.]]
        for j in (0, 1):
            if short[j] and short[j][0].tick == tick-width:
                z = short[j].pop(0)
                sign = int(z.reward > 0)
                amount = .5*z.importance
                if z.conflicted:
                    blocked[j][sign] += amount
                    lag[j][1][sign] += amount
                else:
                    clean[j][sign] += amount
        if not a:
            continue
        for z in short[k]:
            sign = z.reward*reward
            z.conflicted |= bool(sign < 0)
            z.access = 1. if sign > 0 else .25
            z.weight = max(.25, min(2., z.weight+.5*sign/(1+z.weight)))
        importance = 2 if reward < 0 and 4*(1+losses[k]) <= 2+played[k] else 1
        short[k].append(r.Trace(tick, reward, importance))
        played[k] += 1
        losses[k] += int(reward < 0)


def context(rows, hints):
    """Signals available before deciding to probe. A hint is never a reward."""
    last = prior = guide = previous_probe = previous_loss = 0.
    evidence = []
    for (a, reward, _), h in zip(rows, hints, strict=True):
        four = sum(evidence[-4:])/4
        older = sum(evidence[-16:-4])/12
        yield (1., previous_probe, previous_loss, abs(guide),
               abs(four), float(last*prior < 0), float(older*four < 0)), guide
        guide = h if h else .5*guide
        previous_probe = float(h != 0)
        previous_loss = float(reward < 0)
        evidence.append(a*reward)
        if a:
            prior, last = last, a*reward


def mix(logits, actions, learn=True):
    """Discount losses after observing each response, returning pre-choice odds."""
    z = np.stack(logits, axis=-1)
    mass = np.zeros((len(z), z.shape[-1]))
    combined = np.empty_like(actions, dtype=float)
    weights = np.empty_like(z)
    for t in range(z.shape[1]):
        w = np.exp(mass-mass.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        weights[:, t] = w
        p = np.clip((w*expit(np.clip(z[:, t], -13.8, 13.8))).sum(1), 1e-6, 1-1e-6)
        combined[:, t] = np.log(p/(1-p))
        if learn:
            a = actions[:, t, None]
            mass = .97*mass - .5*(a != 0)*r.nll(a, z[:, t])
    return combined, weights


def memory_inputs(panel, *, audit=False):
    cues, state = r.design(panel)
    cues = np.delete(cues, 1, axis=-1)
    # Check the independent implementations before any training or testing.
    values = np.array([[list(archive(x, w, audit=audit)) for w in r.WIDTHS] for x in panel])
    values = values.transpose(0, 2, 1, 3)
    for j, key in ((0, "full"), (1, "cut_store"), (4, "cut_read"), (5, "delete")):
        if not np.allclose(values[..., j], state[key], rtol=0., atol=1e-12):
            raise AssertionError("conflict history mismatch")
    state["recover"] = values[..., 2]
    if audit:
        for j, key in enumerate(("neutral", "unsigned", "one", "exposure", "short_pair")):
            state[key] = values[..., 3 if j == 0 else j+5]
    return cues, state, values[:, :, -1, :]


def predict(dev, rows, hints, *, audit=False):
    if hints.shape != rows.shape[:2] or (hints*rows[..., 0]).any():
        raise ValueError("a probe cannot be a card choice")
    cu, su, dev_fixed = memory_inputs(dev, audit=audit)
    cv, sv, fixed = memory_inputs(rows, audit=audit)
    x, guide = zip(*(zip(*context(p, h)) for p, h in zip(rows, hints, strict=True)))
    x, guide = np.array(x), np.array(guide)
    y = rows[..., 0]
    probe = np.where(hints != 0, 1, -(y != 0).astype(float))
    check, cards = {}, {}
    for name, d in (("rate", 1), ("history", 4), ("conflict", 7)):
        prior = np.zeros(d)
        prior[0] = np.log(1/9)
        check[name] = r.calibrate(x[..., :d], probe, prior)
    def calibrated(key, pair=False):
        pu = [dev_fixed[..., -1:]] if pair else []
        pv = [fixed[..., -1:]] if pair else []
        design = np.concatenate((cu, su[key], *pu), axis=-1)
        external = np.concatenate((cv, sv[key], *pv, guide[..., None]), axis=-1)
        prior = r.ridge(design, dev[..., 0], np.zeros(design.shape[-1]), 3.)
        return r.calibrate(external, y, np.r_[prior, 2.])
    for key in FITTED:
        cards[key] = calibrated(key)
    for j, name in enumerate(("A", "C", "return", "neutral", "B", "D")):
        cards[name] = 2*fixed[..., j]+.75*cv[..., 0]+2*guide
    if audit:
        for j, key in enumerate(("unsigned", "one", "exposure", "short_pair"), start=6):
            cards["fixed_"+key] = 2*fixed[..., j]+.75*cv[..., 0]+2*guide
        cards["fit_neutral"] = calibrated("neutral")
        for key in ("unsigned", "one", "exposure", "short_pair", "delete"):
            cards[key] = calibrated(key)
        for key in ("Q", "window", "dual", "shared", "recover", "delete"):
            cards[key+"_pair"] = calibrated(key, pair=True)
    experts = [cards[k] for k in MEMORY]
    cards["adaptive"], w = mix(experts, y)
    cards["equal"], _ = mix(experts, y, learn=False)
    cards["pool"], _ = mix([cards[k] for k in RIVALS], y)
    active = np.abs(fixed[..., 2]-fixed[..., 1]) > 1e-12
    return check, cards, probe, w, active


def summarize(rows, groups, predictions, *, audit=False):
    check, cards, probe, weights, active = predictions
    result = {"family": len(PAIRS)+len(QUESTIONS)}
    for name, sl in (("late", slice(800, None)), ("early", slice(80, 800))):
        y, q = rows[:, sl, 0], probe[:, sl]
        if not (y != 0).any(1).all():
            raise ValueError("empty card segment")
        obs, act = q != 0, y != 0
        queried = {k: r.means(r.nll(q, z[:, sl]), q, 0) for k, z in check.items()}
        cost = {k: np.where(act, r.nll(y, z[:, sl]), 0.) for k, z in cards.items()}
        conditional = {k: z.sum(1)/act.sum(1) for k, z in cost.items()}
        joint = {k: queried["conflict"]+z.sum(1)/obs.sum(1) for k, z in cost.items()}
        section = {}
        for group in ("all", "regular", "irregular"):
            use = np.ones(len(y), bool) if group == "all" else groups == group
            def avg(d):
                return {k: float(v[use].mean()) for k, v in d.items()}
            section[group] = dict(people=int(use.sum()), cards=int(act[use].sum()),
                                  probes=int((q[use] > 0).sum()), misses=int((~obs[use]).sum()),
                                  never_in_segment=int((~(q[use] > 0).any(1)).sum()),
                                  joint=avg(joint), probe_loss=avg(queried), card_loss=avg(conditional))
        if name == "late":
            section["differences"] = {
                a+"-"+b: r.paired(d[a]-d[b], result["family"])
                for pairs, d in ((PAIRS, joint), (QUESTIONS, queried)) for a, b in pairs}
            use = active[:, sl] & act
            diff = cost["C"]-cost["return"]
            section["restored"] = {
                "changed_cards": int(use.sum()),
                "better": int((use & (diff > 0)).sum()),
                "worse": int((use & (diff < 0)).sum()),
                "mean_gain_per_changed_card": float(diff[use].mean()) if use.any() else None}
            section["mean_weights"] = dict(zip(MEMORY, weights[:, sl][act].mean(0).tolist()))
            if audit:
                # Allow all pairwise comparisons, including ones not displayed.
                total = len(cards)*(len(cards)-1)//2+len(QUESTIONS)
                section["posthoc_family"] = total
                comparisons = [(k, "recover") for k in cards if k != "recover"]
                comparisons += [(k, "return") for k in (
                    "D", "fixed_unsigned", "fixed_one", "fixed_exposure", "fixed_short_pair")]
                comparisons += [(k+"_pair", "recover_pair") for k in (*RIVALS, "delete")]
                comparisons += [("full", "fit_neutral"), ("fit_neutral", "cut_store")]
                section["posthoc"] = {a+"-"+b: r.paired(joint[a]-joint[b], total)
                                      for a, b in comparisons}
        result[name] = section
    return result


def retention_value(matches, checks, remaining, chance, rent, fee=.01):
    """Toy option value under a uniform prior on cue reliability.

    Historical checks are independent comparisons with a separate known
    answer. They will arrive regardless of the keep decision. At most one
    later use. Acting costs fee; retaining costs rent even if never used.
    """
    import math
    if not all(type(n) is int and n >= 0 for n in (matches, checks, remaining)):
        raise ValueError("integer counts required")
    if matches > checks or remaining > 128 or not 0 <= chance <= 1:
        raise ValueError("invalid counts or probability")
    if not all(math.isfinite(z) and z >= 0 for z in (rent, fee)):
        raise ValueError("invalid costs")
    a, b = matches+1, checks-matches+1

    def choose(k, m):
        # Brier loss for 0.5 versus 0.8 in the recovered direction.
        return .60*(a+k)/(a+b+m)-.39-fee

    gain = 0.
    for k in range(remaining+1):
        prob = (math.comb(a+k-1, k)*math.comb(b+remaining-k-1, remaining-k) /
                math.comb(a+b+remaining-1, remaining))
        gain += prob*max(choose(k, remaining), 0.)
    return {"read_net": choose(0, 0), "keep_net": chance*gain-rent}


def witness():
    """Two histories indistinguishable by the specified unsigned summaries."""
    values = []
    for rewards in ((1, -1, -1, 1, 1, 1), (-1, 1, -1, 1, 1, 1)):
        trials = [(1, v, 1) for v in rewards]+[(0, 0, 1)]
        values.append(list(archive(trials, 3, audit=True))[-1])
    diff = np.abs(values[0]-values[1]) > 1e-12
    if np.flatnonzero(diff).tolist() != [2]:
        raise AssertionError("unexpected distinguishing summary")
    return {"summaries": np.array(values).tolist(),
            "value_at_half": retention_value(0, 0, 8, .5, .01),
            "value_at_quarter": retention_value(0, 0, 8, .25, .01)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("responses", type=Path)
    parser.add_argument("outcomes", type=Path)
    parser.add_argument("--audit", action="store_true", help="additional post-hoc controls")
    args = parser.parse_args()
    dev = r.load_panel(args.archive)
    rows, hints, groups = cohort(args.responses.read_bytes(), args.outcomes.read_bytes())
    pred = predict(dev, rows, hints, audit=args.audit)
    results = summarize(rows, groups, pred, audit=args.audit)
    if args.audit:
        results["toy"] = witness()
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
