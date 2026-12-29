"""Can a cost-sensitive one-block pause beat immediate restoration?"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import stopping as st

STARTS = st.STARTS
MARGIN = 1.25
FOLDS = 5
LOGIT_TIE = 1.e-12  # a theoretical tie at log(1.25) defaults to restoration


def features(info, columns):
    """Four alternative prefixes per visit, not four independent people."""
    x = info[:, STARTS][:, :, columns]
    time = np.broadcast_to(np.eye(len(STARTS)), (*x.shape[:2], len(STARTS)))
    return np.concatenate((x, time), axis=-1)


def logistic(x, d, query, *, weighted):
    """Log-odds of a beneficial pause. The weighted score is not a probability."""
    weight = np.abs(d) if weighted else (d != 0).astype(float)
    label = d > 0
    shape = query.shape[:-1]
    if not np.any(weight):
        return np.zeros(shape)
    if not label.any() or np.all(d >= 0):
        return np.full(shape, np.inf if label.any() else -np.inf)
    weight = weight / weight.sum()
    center, scale = x.mean(0), x.std(0).clip(1.e-7)

    def design(z):
        ones = np.ones((*z.shape[:-1], 1))
        return np.concatenate((ones, ((z-center)/scale).clip(-3., 3.)), axis=-1)

    X = design(x)
    penalty = np.eye(X.shape[1])
    penalty[0, 0] = 0.
    coef = np.zeros(X.shape[1])
    coef[0] = np.log(weight[label].sum()/weight[~label].sum())
    for _ in range(60):
        p = expit(X @ coef)
        grad = X.T @ (weight*(p-label)) + penalty @ coef
        if np.max(np.abs(grad)) < 1.e-11:
            return design(query) @ coef
        hess = (X.T*(weight*p*(1-p))) @ X + penalty
        coef -= np.linalg.solve(hess, grad)
    raise ArithmeticError("logistic comparator did not converge")


def votes(train, info):
    """Choose before accessing test outcomes. Fit both harm heads on development."""
    if len(train.info) < 2*FOLDS or len(info) == 0:
        raise ValueError("empty test or too few development people")
    # local_values is the full-path cost of one extra pause, so positive d favours waiting.
    d = -st.r.local_values(train)[:, STARTS]/st.r.B
    groups = np.arange(len(train.info)) % FOLDS
    if not np.isfinite(d).all():
        raise ValueError("invalid targets")
    evidence = {}
    for name, columns in (("gate", st.ALL), ("public", st.PUBLIC)):
        X, Z = features(train.info, columns), features(info, columns)
        if not np.isfinite(X).all() or not np.isfinite(Z).all():
            raise ValueError("invalid observations")
        heads, weighted, sign = [], [], []
        for fold in range(FOLDS):
            keep = groups != fold
            x, y = X[keep].reshape(-1, X.shape[-1]), d[keep].ravel()
            heads.append(st.r.value_net(x, y[:, None], Z)[..., 0, :])
            if name == "gate":
                weighted.append(logistic(x, y, Z, weighted=True))
                sign.append(logistic(x, y, Z, weighted=False))
        a, m = np.moveaxis(np.stack(heads), -1, 0)
        evidence[name] = (a > MARGIN*m).all(0)
        if name == "gate":
            evidence["no_margin"] = (a > m).all(0)
            evidence["weighted"] = (np.stack(weighted) > np.log(MARGIN)+LOGIT_TIE).all(0)
            evidence["sign"] = (np.stack(sign) > np.log(MARGIN)+LOGIT_TIE).all(0)
            pooled = st.r.value_net(X.reshape(-1, X.shape[-1]), d.reshape(-1, 1), Z)
            evidence["single_fit"] = pooled[..., 0, 0] > MARGIN*pooled[..., 0, 1]
    evidence["ridge"] = np.column_stack([
        st.decide(train, info, st.chain(j), once=True)[0] == 1 for j in STARTS])
    evidence["uniform"] = np.broadcast_to(d.mean(0) > 0, evidence["gate"].shape)
    evidence["restore"] = np.zeros_like(evidence["gate"])
    return evidence


def ledger(d, wait, fee):
    """Signed gain from deviating from restoration. Charge even on fallback."""
    if wait.dtype != bool or wait.shape != d.shape or not np.isfinite(d).all():
        raise ValueError("misaligned decision ledger")
    avoided = wait*d.clip(min=0)
    missed = wait*(-d).clip(min=0)
    return avoided, missed, avoided-missed-fee


def replay(train, test, visits):
    if visits < 1 or len(test.info) % visits:
        raise ValueError("incomplete participants")
    rules = votes(train, test.info)
    branches = np.stack([st.paths(test, st.chain(j))[:, :2] for j in STARTS], axis=1)
    now, later = branches[..., 0], branches[..., 1]
    d = now-later

    def person(rows):
        return rows.reshape(-1, visits, len(STARTS)).mean((1, 2))

    losses, audit = {}, {}
    for name, wait in rules.items():
        fee = 0. if name in ("restore", "uniform") else st.COST
        avoided, missed, gain = ledger(d, wait, fee)
        losses[name] = person(np.where(wait, later, now)+fee)
        if not np.allclose(person(now)-losses[name], person(gain), rtol=0, atol=1.e-12):
            raise ArithmeticError("unbalanced fee ledger")
        audit[name] = dict(decisions=wait.size, pauses=int(wait.sum()),
                           missed_count=int(((d < 0) & wait).sum()),
                           avoided=float(avoided.mean()), missed=float(missed.mean()),
                           fee=fee, net=float(gain.mean()), loss=float(losses[name].mean()))
    # Match the realised number of pauses separately for every visit and start.
    rate = rules["gate"].reshape(-1, visits, len(STARTS)).mean(0)
    losses["shuffle"] = person(now-d*np.tile(rate, (len(now)//visits, 1))+st.COST)
    # Exploratory attribution. Compare the same opportunities with the same fee.
    changed = {}
    for key in ("gate", "ridge"):
        only = rules[key] & ~rules["ridge" if key == "gate" else "gate"]
        saved, forgone, _ = ledger(d, only, 0.)
        changed[key] = dict(count=int(only.sum()), avoided=float(saved.mean()),
                            missed=float(forgone.mean()))
    # Additional, post-hoc comparison. Two opinions can pay two decision fees.
    # Include both price endpoints instead of giving the combination a free vote.
    for operator, wait in (("either", rules["gate"] | rules["ridge"]),
                           ("both", rules["gate"] & rules["ridge"])):
        branch = person(np.where(wait, later, now))
        losses[operator+"_shared"] = branch + st.COST
        losses[operator+"_separate"] = branch + 2*st.COST
    never = ~rules["gate"].reshape(-1, visits*len(STARTS)).any(1)
    change = losses["restore"]-losses["gate"]
    audit["switches"] = dict(only=changed, both=int((rules["gate"] & rules["ridge"]).sum()),
                             no_pause_people=int(never.sum()),
                             improved_if_free=int((change+st.COST > 1.e-12).sum()),
                             net_if_free=float(change.mean()+st.COST))
    return losses, audit


def contrast(delta, bootstrap):
    if delta.ndim != 1 or not np.isfinite(delta).all():
        raise ValueError("invalid comparison")
    return dict(mean=float(delta.mean()), improved=int((delta > 1.e-12).sum()),
                tied=int((np.abs(delta) <= 1.e-12).sum()), worst=float(delta.min()),
                bottom=float(np.sort(delta)[:(len(delta)+3)//4].mean()),
                lower=float(np.quantile(delta[bootstrap].mean(1), .05/6)))


def report(models):
    base = "linked" if "linked" in models else "condition"
    reference = models[base][0]
    n = len(reference["gate"])
    if not n or any(v.shape != (n,) for loss, _ in models.values() for v in loss.values()):
        raise ValueError("incomplete or unmatched participants")
    index = np.random.default_rng(40123).integers(n, size=(30000, n))
    comparisons = {k: reference[k] for k in ("restore", "uniform", "ridge")}
    if base == "linked":
        comparisons.update({k: models[k][0]["gate"] for k in st.BASES[1:]})
    over = {k: contrast(v-reference["gate"], index) for k, v in comparisons.items()}
    joint = {}
    for name, values in models.items():
        losses = values[0]
        extra = losses["ridge"]-losses["either_shared"]
        joint[name] = dict(
            price_vs_ridge=float(extra.mean()), price_vs_gate=float(
                (losses["gate"]-losses["either_shared"]).mean()),
            either_vs_base=contrast(losses["restore"]-losses["either_separate"], index),
            either_loss=float(losses["either_separate"].mean()))
    diagnostic = {k: contrast(reference["restore"]-v, index)
                  for k, v in reference.items() if k not in ("restore", "shuffle")}
    passed = (all(c["lower"] > 0 and c["bottom"] >= 0 for c in over.values())
              if base == "linked" else None)
    return dict(n=n, passed=passed, over=over, joint=joint, over_shuffle=contrast(
        reference["shuffle"]-reference["gate"], index), over_restore=diagnostic,
        bases={k: dict(audit=a, own=contrast(v["restore"]-v["gate"], index))
               for k, (v, a) in models.items()})


def study(archive, table):
    groups = {}
    for name, base, train, test, visits in st.cohorts(archive, table):
        groups.setdefault(name, {})[base] = replay(train, test, visits)
    return {k: report(v) for k, v in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("table", type=Path)
    args = parser.parse_args()
    print(json.dumps(study(args.archive.read_bytes(), args.table.read_bytes()),
                     sort_keys=True, allow_nan=False))
