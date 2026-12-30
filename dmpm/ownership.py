"""Archive ownership and tail risk on a common current-task forecast.

Rows are people being predicted. Columns are people providing the old
session. Return aggregate results only, never the matching matrix.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from . import nspn
from . import review

g = review.r.g


def mix_gain(total, length, prior=.5):
    """Bayes mixture of the complete public and personal online paths."""
    if not 0 < prior < 1 or length < 1 or not np.isfinite(total).all():
        raise ValueError("invalid mixture")
    return np.logaddexp(np.log1p(-prior), np.log(prior)+total) / length


def overlay(context, personal, public):
    """Move the log-odds *change* from one predictor onto another."""
    if any(not np.all((a > 0) & (a < 1)) for a in (context, personal, public)):
        raise ValueError("probabilities must be interior")
    return expit(logit(context)+(logit(personal)-logit(public))).clip(1.e-6, 1.-1.e-6)


def attribution(gains):
    """Pair effects with delete-one-person (both roles) uncertainty."""
    if (gains.ndim != 2 or len(gains) < 3 or gains.shape[0] != gains.shape[1]
            or not np.isfinite(gains).all()):
        raise ValueError("expected a finite square array of at least three people")
    n = len(gains)
    own = gains.diagonal()
    off = gains.copy()
    np.fill_diagonal(off, 0.)
    mismatched = off.sum(1)/(n-1)
    difference = own-mismatched
    left = ((own.sum()-own)/(n-1)
            - (off.sum()-off.sum(1)-off.sum(0))/((n-1)*(n-2)))
    se = np.sqrt((n-1)*np.mean((left-left.mean())**2))

    def summary(x):
        return dict(mean=float(x.mean()), better=int((x > 1.e-12).sum()),
                    worse=int((x < -1.e-12).sum()), worst=float(x.min()),
                    tail=float(np.sort(x)[:(n+3)//4].mean()))

    return dict(n=n, own=summary(own), other=summary(mismatched), effect=summary(difference),
                jackknife_se=float(se), leave_min=float(left.min()), leave_max=float(left.max()))


def strength(dev, prior, name):
    prob, y, _ = g.widened(dev, prior, name)[0]
    loss = -np.log(np.where(y[..., None], prob, 1.-prob)).mean((0, 1))
    cost = np.array([0.] + [g.a.READ]*(len(loss)-1))
    return g.STRENGTHS[int(np.argmin(loss+cost))]


def common(pairs, prior):
    """Predictions conditioned on the current visit only, with a shared prior."""
    return np.stack([g.v.ts.forecast(g.v.l.designs(now, ("state_window",))["state_window"],
                                     now[:, 0], prior[None, :])[0] for _, now in pairs])


def profile(old, prior, name):
    x = g.v.l.designs(old, (name,))[name]
    return g.v.b.profiles(prior, x, old[:, 0])[3]-prior


def crossed(pairs, name, prior, scale, reference):
    """Evaluate every historical owner, retaining the target's actual visit."""
    if (reference.shape != (len(pairs), g.T) or not np.isfinite(scale)
            or scale < 0 or not pairs):
        raise ValueError("invalid crossing")
    delta = np.stack([profile(old, prior, name) for old, _ in pairs])
    priors = np.vstack([prior, prior+scale*delta])
    rows = []
    for context, (_, now) in zip(reference, pairs):
        design = g.v.l.designs(now, (name,))[name]
        pred = g.v.ts.forecast(design, now[:, 0], priors)
        prob = overlay(context, pred[1:], pred[0])
        yes = now[:, 0] == 1.
        personal = np.where(yes, prob, 1.-prob)
        base = np.where(yes, context, 1.-context)
        rows.append(np.log(personal/base).sum(1))
    return np.stack(rows)


def study(archive, data):
    pairs = nspn.cohort(data)
    dev, _, priors = g.action_samples(archive)
    ref = common(pairs, priors["state_window"])
    results = {}
    for name in review.st.BASES:
        scale = strength(dev, priors[name], name)
        total = crossed(pairs, name, priors[name], scale, ref)
        direct = total/g.T - g.a.READ*(scale > 0)
        dynamic = mix_gain(total, g.T) - (g.a.READ+g.a.CHECK)*(scale > 0)
        results[name] = dict(strength=scale, direct=attribution(direct),
                             dynamic=attribution(dynamic))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("table", type=Path)
    args = parser.parse_args()
    print(json.dumps(study(args.archive.read_bytes(), args.table.read_bytes()),
                     sort_keys=True, allow_nan=False))
