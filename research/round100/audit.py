"""R100. Report paired development diagnostics without any item or pupil records."""
import numpy as np

from research.round89 import data
from research.round89.audit import _by_person, _tail, deletion, paired, _family_instability
from research.round97.audit import equal_reads
from . import engine, replay


def law(table, offset):
    prob, error, gain, harm = (float(table[offset+j]) for j in range(4))
    return dict(direction=prob, wrong=error, beneficial_mass=gain, loss_mass=harm,
                conditional_wrong=error/prob if prob else None,
                mean_harm_if_wrong=harm/error if error else None,
                net=gain-harm)


def accounting(d, result, which):
    p = result["pred"]
    active = result["chosen"][which]
    true = engine.evidence(engine.Visible(p["stop"], None, None, None), p["all"], d.labels)
    selected = true[active]
    predicted = result["estimates"][active]
    delta = (p["stop"]-d.labels)**2-(p[which]-d.labels)**2
    change = np.sum(selected[:, [2, 6]])-np.sum(selected[:, [3, 7]])
    if abs(delta.sum()-change) > 1.e-9:
        raise ArithmeticError("value decomposition")
    out = dict(reads=len(selected), readers=int(np.unique(d.people[active]).size),
               actual_better=int((delta > 1.e-12).sum()), actual_worse=int((delta < -1.e-12).sum()),
               calibrated_positive=int((engine.joint(predicted, 0.) > 0).sum()),
               whole_batch_gain=float(change))
    if not len(selected):
        return out
    for i, direction in ((0, "up"), (4, "down")):
        out[direction] = dict(forecast=law(predicted.mean(0), i), observed=law(selected.mean(0), i))
    out["net_per_selected"] = float(change/len(selected))
    out["forecast_per_selected"] = float(engine.joint(predicted, 0.).mean())
    return out


def support(d, loss, groups):
    info = {}
    for key, mask in groups.items():
        per, active = _by_person(d, loss, mask)
        info[key] = r = dict(people=int(active.sum()), queries=int(mask.sum()))
        if r["people"] >= 10:
            r["brier"] = {a: float(v.mean()) for a, v in per.items()}
            r["joint_vs_stop"] = paired(per["joint"], per["stop"])
    if any(0 < r["people"] < 10 for r in info.values()):
        return {k: {i: r[i] for i in ("people", "queries")} for k, r in info.items()}
    return info


def ledger(r):
    n = len(r["chance"])
    reads = int(r["chosen"]["joint"].sum())
    if any(take.sum() != reads for take in r["chosen"].values()):
        raise ArithmeticError("unequal gate quotas")
    # Logical read bytes per isolated policy. All share subject and row addresses.
    select = 2*n+2*reads
    lanes = dict(stop=2*n, all=4*n, head16=2*n, word=4*n,
                 lottery=select, trace=select)
    for key in ("linear", "joint", "gain", "volume", "inverted", "residual"):
        lanes[key] = select+2*n
    return dict(reads=reads, queries=n, lane_bytes=lanes, calibration_pair_rows=r["calibration_accesses"],
                full_value_cells=60, stats_per_cell=engine.COLUMNS,
                full_value_table_bytes=60*engine.COLUMNS*8*r["fits"],
                linear_table_bytes=8*8*r["fits"], rank_candidates=n, strict_cost=False)


def profile(d, graph, purge):
    verify = replay.Check(d)
    r = engine.predict(d, graph, purge, verify)
    p = r["pred"]
    loss = {key: (value-d.labels)**2 for key, value in p.items()}
    chance = equal_reads(d, r["chosen"]["joint"])
    if not np.allclose(chance, r["chance"], rtol=0., atol=1.e-12):
        raise ArithmeticError("expected read probabilities")
    loss["random_expected"] = (1-chance)*loss["stop"]+chance*loss["all"]
    mask = np.ones(len(d.people), dtype=bool)
    per, ids = _by_person(d, loss, mask)
    if not np.all(ids):
        raise ArithmeticError("population changed")
    report = {name: r[name] for name in ("fits", "minima", "maxima", "static_selection")}
    report.update(replay=verify.report(d), accounting=ledger(r),
                  brier={a: float(v.mean()) for a, v in per.items()},
                  tail5={a: _tail(per[a]) for a in p},
                  vs_stop={a: paired(per[a], per["stop"]) for a in p if a != "stop"},
                  joint_vs={a: paired(per["joint"], per[a]) for a in p if a != "joint"},
                  forecast={a: accounting(d, r, a) for a in ("joint", "gain", "linear", "residual")})
    length = r["length"]
    report["history"] = support(d, loss, {"zero": length == 0, "one_four": (length >= 1)
                                        & (length <= 4), "long": length > 4})
    report["short"] = support(d, loss, {"at_most_four": length <= 4, "long": length > 4})
    report["systems"] = support(d, loss, {str(k): d.systems[d.people] == k
                                         for k in np.unique(d.systems)})
    report["aliases"] = support(d, loss, {"novel": r["novel"], "familiar": ~r["novel"]})
    report["delete"] = {}
    for item in ("random_expected", "stop", "linear", "residual"):
        vals = per["joint"]-per[item]
        report["delete"][item] = dict(mean=float(vals.mean()), school=deletion(vals, d.schools),
                                      family=_family_instability(d, mask, loss["joint"]-loss[item]))
    return report


def witness():
    # Identical first and second forecasts, matched direction error rates and
    # displacements. Which event is wrong changes the mean utility.
    p = np.array([.5, .5])
    q = p+np.array([.1, .01])
    out = []
    for y in (np.array([1, 0]), np.array([0, 1])):
        value = (p-y)**2-(q-y)**2
        out.append(dict(wrong=float((value < 0).mean()), movement=float(abs(q-p).mean()),
                        value=float(value.mean()), harm=float(-value[value < 0].mean())))
    return out


def report(folder, packets):
    d, graph, _ = data.sources(folder, packets)
    return dict(status="PARTIAL", release="BLOCKED", new_sample=False, strict_cost=False,
                schools=len(np.unique(d.schools)), pupils=len(d.schools), targets=len(d.labels),
                example=witness(), purged=profile(d, graph, True), family=profile(d, graph, False))


if __name__ == "__main__":
    import sys
    from dmpm.activation_cost import encode
    sys.stdout.buffer.write(encode(report(*sys.argv[1:]))+b"\n")
