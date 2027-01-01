"""Post-hoc audit. Re-express the repair effect with a two-factor decomposition."""
from math import isclose
import json
from pathlib import Path
from statistics import fmean
import sys

from dmpm.activation_cost import encode
from dmpm.account_holdout import digest
from dmpm.guarded_exit import ARMS, GATE, endpoint, priors, score
from dmpm.step_exit import CHALLENGE, EXTRA, predict
from dmpm.person_risk import cvar95
from research.round43.evaluate import EPS, budget_check, measure_rows
from .cost import accounts, load, validate
from .correction import COST, flip, trial

PANEL = ("item", "equal", "raw", "guard", *EXTRA)


def split_effect(h, fit, t):
    actions, delta, _ = trial(h, fit, t)
    cutoff = 0
    for j, (targets, _) in enumerate(h):
        cutoff += bool(targets)
        if cutoff == 4:
            break
    prefix = h[:j+1]
    f = flip(prefix)
    alt, a, b = [], [], []
    score(f, "guard", fit, trace=alt)
    score(prefix, "equal", fit, trace=a)
    score(f, "equal", fit, trace=b)
    wt, wf = t[0][0][3], alt[0][0][3]
    def loss(tr, w):
        # n and m are invariant to flipping a label. Cross each record with each coefficient.
        by_minute = []
        for i, targets in enumerate(x for x, _ in prefix if x):
            by_minute.append(fmean((endpoint(min(.99, max(.01, fit[k])), offer[0],
                                            w, offer[2] >= 2)-y)**2
                                    for (k, y), offer in zip(targets, tr[i], strict=True)))
        return fmean(by_minute)
    tt, tf, ft, ff = loss(a, wt), loss(a, wf), loss(b, wt), loss(b, wf)
    if not isclose(ff-tt, fmean(delta), abs_tol=EPS):
        raise ValueError("crossed replay mismatch")
    content = .5*((ff-tf)+(ft-tt))
    (restore, _), (corrupt, _) = actions["direction"]
    q, r = .75*restore, .25*corrupt
    expense = (q+r)*COST
    d = ff-tt
    promote = .75*(wt > wf)*(d-COST)+.25*(wf > wt)*(-d-COST)
    return dict(content=(q-r)*content, coefficient=(q-r)*(d-content), cost=expense,
                direction=(q-r)*d-expense, frozen=q*(ff-tf)+r*(tt-ft)-expense,
                promote=promote, promote_hurt=int(promote < 0))


def describe(rows):
    out = measure_rows(rows, PANEL)
    for ref in ("raw", "equal"):
        a, b = PANEL.index("step_guard"), PANEL.index(ref)
        out["vs_"+ref] = dict(new=sum(x[a]-x[0] > EPS >= x[b]-x[0] for x in rows),
                              spared=sum(x[b]-x[0] > EPS >= x[a]-x[0] for x in rows),
                              tail=float(cvar95([x[a]-x[b] for x in rows])))
    if out["vs_raw"]["new"]:
        raise ValueError("step anchor violation")
    return out


def run(folder, budget, primary):
    if validate(folder) != budget["manifest"] or budget["manifest"] != primary["manifest"]:
        raise ValueError("manifest changed")
    budget_check(budget, CHALLENGE, (*GATE, "guard", "step90", "step_person"))
    for k in ARMS:
        if primary["scores"][k] != budget["scores"][k]:
            raise ValueError("control mismatch")
    fit = priors(load(folder, "fit"))
    if budget["models"] != dict.fromkeys(CHALLENGE, digest(encode(fit))):
        raise ValueError("prior mismatch")
    full, exits, effects = [], [], []
    for h in accounts(folder):
        tr = {k: [] for k in PANEL}
        full.append([predict(h, k, fit, trace=tr[k]) for k in PANEL])
        t = tr["guard"]
        effects.append(split_effect(h, fit, t))
        seen, left, exit_minutes = set(), set(), []
        for j, targets in enumerate(y for y, _ in h if y):
            first, rows = set(), []
            for i, (topic, y) in enumerate(targets):
                _, _, m, w = t[j][i]
                p = [tr[k][j][i] if k in EXTRA else tr[k][j][i][0] for k in PANEL]
                if abs(endpoint(p[0], p[2], w, m >= 2)-p[4]) > EPS:
                    raise ValueError("compressed state mismatch")
                if m < 2:
                    seen.add(topic)
                elif topic in seen and topic not in left:
                    first.add(topic)
                    rows.append([(x-y)**2 for x in p])
            if rows:
                left.update(first)
                exit_minutes.append([fmean(values) for values in zip(*rows)])
        if exit_minutes:
            exits.append([fmean(values) for values in zip(*exit_minutes)])
    for k, values in zip(PANEL, zip(*full)):
        if budget["scores"][k] != digest(encode(values)):
            raise ValueError("ledger mismatch")
    summary = {k: fmean(row[k] for row in effects) for k in effects[0]}
    summary["promote_hurt"] = sum(r["promote_hurt"] for r in effects)
    return dict(status="PARTIAL", release="BLOCKED", exploratory=True,
                full=describe(full), first_exit=describe(exits), attribution=summary)


if __name__ == "__main__":
    folder, dest = sys.argv[1:3]
    root = Path(__file__).parent
    result = run(folder, *(json.loads((root/k).read_bytes()) for k in
                           ("challenge.json", "budget.json")))
    raw = encode(result)+b"\n"
    if sys.argv[3:] == ["--replay"]:
        if Path(dest).read_bytes() != raw:
            raise ValueError("replay failed")
    elif len(sys.argv) == 3:
        with Path(dest).open("xb") as f:
            f.write(raw)
    else:
        raise ValueError("unknown options")
