"""Crossed replay. Return only pooled or eligible system aggregates."""
import numpy as np

from . import data, model, replay


def _tail(values):
    z = np.sort(values)[::-1]
    k, r = divmod(len(z), 20)
    return float((20*z[:k].sum()+r*z[k])/len(z))


def paired(left, right):
    x = np.asarray(left)-np.asarray(right)
    if not np.isfinite(x).all() or len(x) == 0:
        raise ValueError("invalid scores")
    return dict(people=len(x), difference=float(np.mean(x)),
                hurt=int(np.sum(x > 1.e-12)), helped=int(np.sum(x < -1.e-12)),
                worst=float(x.max()), paired_tail5=_tail(x),
                marginal_tail_difference=_tail(left)-_tail(right))


def _by_person(d, scores, valid):
    selected = d.people[valid]
    mass = np.bincount(selected, minlength=len(d.schools))
    keep = mass > 0
    return {a: np.bincount(selected, weights=v[valid], minlength=len(keep))[keep]/mass[keep]
            for a, v in scores.items()}, keep


def _family_instability(d, valid, per_event):
    """Paired deletion by whole family, re-average each remaining pupil."""
    ids = np.unique(d.family[valid])
    if len(ids) < 2:
        return dict(families=len(ids), supported=False)
    estimates = []
    for family in ids:
        selected = valid & (d.family != family)
        values, population = _by_person(d, {"diff": per_event}, selected)
        if population.sum() < 10:
            return dict(families=len(ids), supported=False)
        estimates.append(float(values["diff"].mean()))
    return dict(families=len(ids), supported=True,
                minimum=min(estimates), maximum=max(estimates),
                nonnegative=sum(x >= 0. for x in estimates))


def strata(d, loss, masks):
    outputs = {}
    for name, valid in masks.items():
        per, used = _by_person(d, loss, valid)
        outputs[name] = row = dict(pupils=int(used.sum()), events=int(valid.sum()))
        if row["pupils"] >= 10:
            row["mean"] = {a: float(z.mean()) for a, z in per.items()}
            row["direct_vs_amount"] = paired(per["direct"], per["amount"])
            row["direct_vs_donor"] = paired(per["direct"], per["donor"])
            row["direct_vs_neutral"] = paired(per["direct"], per["neutral"])
            row["omit_school"] = deletion(per["direct"]-per["amount"], d.schools[used])
            row["omit_family"] = _family_instability(d, valid, loss["direct"]-loss["amount"])
    if any(0 < row["pupils"] < 10 for row in outputs.values()):
        for name, row in outputs.items():
            outputs[name] = {k: row[k] for k in ("pupils", "events")}
    return outputs


def deletion(z, schools):
    """Delete each school for the pair jointly. No refit."""
    if len(np.unique(schools)) < 2:
        raise ValueError("single school")
    rest = np.array([z[schools != g].mean() for g in np.unique(schools)])
    return dict(schools=len(rest), smallest=float(rest.min()), largest=float(rest.max()),
                nonnegative=int(np.sum(rest >= 0.)))


def _profile(d, p, seen, context, support, strict, reference):
    loss = {a: (v-d.labels)**2 for a, v in p.items()}
    scores, keep = _by_person(d, loss, np.ones(len(d.labels), dtype=bool))
    if not keep.all():
        raise ValueError("dropped person")
    out = dict(support=support, seen_numeric=int(seen["numeric"].sum()),
               seen_semantic=int(seen["semantic"].sum()),
               replay=replay.replay(d, reference["graph"], p, strict),
               loss={a: float(v.mean()) for a, v in scores.items()})
    out["direct_minus"] = {}
    for a in ("amount", "own", "half", "neutral", "donor"):
        left, right = scores["direct"], scores[a]
        out["direct_minus"][a] = dict(**paired(left, right), deletion=deletion(left-right, d.schools))
    old, code, text = reference["known"], reference["numeric"], reference["semantic"]
    out["italian_support"] = strata(d, loss, {"old": old, "new": ~old})
    out["exact_support"] = strata(d, loss, {"both": code & text, "none": ~(code | text),
                                            "numeric_only": code & ~text, "text_only": text & ~code})
    # Post hoc hypothesis, authorized only as an offline support diagnostic.
    # The unpurged metadata is intentionally NOT a predictor in the main arms.
    exploratory = np.where(code & text, loss["direct"], loss["amount"])
    fallback, _ = _by_person(d, {"backoff": exploratory}, np.ones(len(d.labels), dtype=bool))
    out["posthoc_fallback"] = {a: paired(fallback["backoff"], scores[a])
                                for a in ("amount", "direct")}
    out["matched"] = strata(d, loss, {"swapped": seen["donor"], "unsupported": ~seen["donor"]})
    out["systems"] = strata(d, loss, {str(s): d.systems[d.people] == s for s in np.unique(d.systems)})
    out["short"] = strata(d, loss, {"short": context[:, 0] <= 4, "long": context[:, 0] > 4})
    costs, roster = model.contrasts(d, p, (context, reference))
    out["fixed"] = dict(**roster,
                         mean={k: float(v.mean()) for k, v in costs.items()},
                         value_vs={a: dict(**paired(costs["value"], z),
                                           deletion=deletion(costs["value"]-z, d.schools))
                                   for a, z in costs.items() if a != "value"})
    out["sign"] = {}
    move = p["direct"]-p["neutral"]
    for side, z in (("up", move > 1.e-12), ("down", move < -1.e-12)):
        mask = loss["neutral"][z]-loss["direct"][z]
        out["sign"][side] = dict(actions=len(mask), wrong=int((mask < 0).sum()),
                                 benefit=float(mask[mask > 0].sum()), damage=float(-mask[mask < 0].sum()),
                                 net=float(mask.sum()))
    return out


def report(folder, packets):
    d, graph, catalog = data.sources(folder, packets)
    result = dict(status="PARTIAL", release="BLOCKED", strict_cost=False, new_cohort=False,
                  catalog=catalog, schools=len(np.unique(d.schools)), pupils=len(d.schools),
                  histories=len(d.h_labels), targets=len(d.labels))
    reference = None
    for strict, name in ((False, "family"), (True, "purged")):
        p, seen, context, support = model.score(d, graph, strict)
        if reference is None:
            reference = dict(graph=graph, known=d.known, **seen)
        result[name] = _profile(d, p, seen, context, support, strict, reference)
    return result


if __name__ == "__main__":
    import sys
    from dmpm.activation_cost import encode
    sys.stdout.buffer.write(encode(report(*sys.argv[1:]))+b"\n")
