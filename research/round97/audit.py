"""R97. Development only. Print aggregate diagnostics, never individual arrays."""
import numpy as np

from research.round89 import data
from research.round89.audit import _by_person, _tail, paired, deletion, _family_instability
from . import model, replay


def equal_reads(d, opened):
    """Expected second-slot rate under uniform order at fixed ex-post cell totals.

    No responses, forecast probabilities, or subject-specific knowledge beyond the
    keys are needed. Membership in a scored cell is known retrospectively.
    """
    _, cell = np.unique(np.column_stack((d.folds[d.people], d.family, d.subject)),
                        axis=0, return_inverse=True)
    idx = cell.ravel()
    probs = (np.bincount(idx, weights=opened)/np.bincount(idx))[idx]
    if not np.allclose(np.bincount(idx, weights=probs), np.bincount(idx, weights=opened),
                       atol=1.e-8, rtol=0):
        raise ArithmeticError("permission mass")
    return probs


def witness():
    # Toggling the smaller coordinate flips the label. The larger coordinate
    # carries no signal. The classifier reads the smaller coordinate exclusively.
    z = np.array([[-2., -.1], [2., -.1], [2., .1], [-2., .1]])
    teacher = np.column_stack((10*z[:, 1], -10*z[:, 1]))
    y = np.array([0, 0, 1, 1])
    pre = model.pca(z, 1)
    lost = model.expit(10*model.projection(pre, z)[:, 1])
    kept = model.compressed(teacher, teacher, np.arange(4), np.zeros(4, int))[0]
    # Old and new outcomes are indistinguishable under the same retained counts.
    # Erasing family 0 when it was the sole hit or the sole miss changes the state.
    r = np.array([[0, 0, 0, 2], [0, 0, 1, 0], [1, 0, 0, 0], [1, 0, 1, 2]])
    original = model.pack(model.summarize(r, 2, set()))
    after = model.pack(model.summarize(r, 2, {0}))
    return dict(input_share=pre[-1], input_brier=float(np.mean((lost-y)**2)),
                output_brier=float(np.mean((kept-y)**2)),
                pre_equal=bool(original[0] == original[1]),
                erase_equal=bool(after[0] == after[1]))


def scores(d, loss, masks):
    roles = {}
    for name, valid in masks.items():
        items, used = _by_person(d, loss, valid)
        roles[name] = cell = dict(people=int(used.sum()), targets=int(valid.sum()))
        if used.sum() < 10:
            continue
        cell["brier"] = {k: float(v.mean()) for k, v in items.items()}
        cell["paired"] = {a: paired(items[a], items["full"])
                          for a in ("amount", "head16", "energy1", "readout1", "sparse")}
    if any(0 < v["people"] < 10 for v in roles.values()):
        return {k: {f: v[f] for f in ("people", "targets")} for k, v in roles.items()}
    return roles


def work(d, counts, opened, purged):
    # Byte references to payload lanes only, not RAM traffic or runtime estimates.
    n = len(d.labels)
    hits = int(opened.sum())
    persons = len(d.schools)
    profiles = counts["forecast_person_views"]
    every = len(np.unique(d.family))*persons
    # A scalar direct prediction needs one lane when the subject is known.
    reads = dict(word=4*n, head16=2*n, energy1=2*n, energy2=4*n,
                 readout1=2*n, sparse=2*n+2*hits, readout2=4*n)
    # Retain both subject logits or two successive output components per profile.
    # Projections differ by school fold and focal family. A single person uses one fold.
    space = dict(word=4*(every if purged else persons),
                 head16=4*every, energy1=2*every, energy2=4*every,
                 readout1=2*every, sparse=4*every, readout2=4*every)
    return dict(read_bytes=reads, second_lane_reads=hits, scored_views=profiles,
                bank_bytes_if_materialized=space, candidate_views=every,
                observed_input_rows=len(d.h_labels),
                prewrite_family_visits=counts["family_updates"],
                thresholds_and_gate_cells=counts["fits"]*15,
                gate_lookups=n, strict_meter=False)


def analyze(d, graph, purged):
    check = replay.Check(d)
    pred, lengths, gate, novel, count = model.predict(d, graph, purged, check)
    out = dict(check=check.finish(d), design=count, traffic=work(d, count, gate, purged))
    loss = {a: (u-d.labels)**2 for a, u in pred.items()}
    chance = equal_reads(d, gate)
    loss["uniform_expected"] = loss["readout1"]+chance*(loss["readout2"]-loss["readout1"])
    valid = np.ones(len(d.labels), dtype=bool)
    per, retained = _by_person(d, loss, valid)
    if not np.all(retained):
        raise ArithmeticError("dropped people")
    out["brier"] = {a: float(x.mean()) for a, x in per.items()}
    out["tail5"] = {a: _tail(x) for a, x in per.items() if a != "uniform_expected"}
    out["vs_full"] = {a: paired(per[a], per["full"])
                      for a in pred if a != "full"}
    out["calibration"] = {}
    mass = 1/np.bincount(d.people)[d.people]/len(d.schools)
    for key, p in pred.items():
        gap = p-d.labels
        b = np.bincount((10*p).astype(int), weights=mass*gap, minlength=10)
        out["calibration"][key] = dict(ece10=float(abs(b).sum()), bias=float(b.sum()),
                                        max_from_full=float(abs(pred["full"]-p).max()))
    out["sensitivity"] = {}
    for a, b in (("full", "amount"), ("head16", "full"), ("readout1", "full"),
                 ("readout1", "energy1"), ("sparse", "readout1"), ("sparse", "full"),
                 ("sparse", "uniform_expected")):
        values = per[a]-per[b]
        pair = dict(margin=float(values.mean()), school=deletion(values, d.schools),
                    family=_family_instability(d, valid, loss[a]-loss[b]))
        if b != "uniform_expected":
            pair["risk"] = paired(per[a], per[b])
        out["sensitivity"][a+"_minus_"+b] = pair
    out["histories"] = scores(d, loss, {"zero": lengths == 0, "one_four": (lengths > 0)
                                      & (lengths <= 4), "five_plus": lengths > 4})
    out["short"] = scores(d, loss, {"at_most_four": lengths <= 4, "five_plus": lengths > 4})
    out["alias"] = scores(d, loss, {"familiar": ~novel, "novel": novel})
    out["systems"] = scores(d, loss, {str(s): d.systems[d.people] == s
                                      for s in np.unique(d.systems)})
    out["permission"] = scores(d, loss, {"read": gate, "skip": ~gate})
    return out


def report(folder, packets):
    d, graph, summary = data.sources(folder, packets)
    return {"status": "PARTIAL", "release": "BLOCKED", "strict_cost": False,
            "new_data": False, "catalog": summary, "systems": len(np.unique(d.systems)),
            "schools": len(np.unique(d.schools)), "people": len(d.schools),
            "events": len(d.labels), "counterexample": witness(),
            "family": analyze(d, graph, False), "purged": analyze(d, graph, True)}


if __name__ == "__main__":
    import sys
    from dmpm.activation_cost import encode
    sys.stdout.buffer.write(encode(report(*sys.argv[1:]))+b"\n")
