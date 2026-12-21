"""Can later turns in a negotiation reweight earlier ones?

One event = one observed utterance. The proposal and the final response never
write to this history. This is a test of conditional choice within a dialogue,
not of long-term changes to the speaker.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np

from .negotiation import SEED, contrast, crossfit, folds, matrix, predict, read_release

FIXED = (-1, 0, 1)
ZERO = (0, 0, 0)
# Enumerate simple three-unit response functions. Break exact ties by complexity.
GRID = tuple(sorted(product((-1, 0, 1), repeat=3), key=lambda q: (sum(map(abs, q)), q)))


def response(a, heights=FIXED):
    """A hinge network evaluated at all active traces; no extrapolation."""
    a = np.asarray(a, dtype=float)
    h = np.asarray(heights, dtype=float)
    if h.shape != (3,) or not np.all(np.abs(h) <= 1):
        raise ValueError("need three bounded response heights")
    if not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
        raise ValueError("activation must be in [0,1]")
    return np.interp(a, [.20, .45, .70, .95], [0., *h])


def encode(rows, trim=0):
    """Ten fixed lexical flags. Two untagged turns have zero similarity."""
    if type(trim) is not int or trim < 0 or not rows:
        raise ValueError("invalid sample or trim")
    speech = [r[-1][:-trim] if trim else r[-1] for r in rows]
    size = max(1, max(map(len, speech)))
    who = np.full((len(rows), size), -1, dtype=int)
    code = np.zeros_like(who)
    for i, log in enumerate(speech):
        for j, (role, _, flags) in enumerate(log):
            if role not in (0, 1) or not 0 <= flags < 1024:
                raise ValueError("bad turn encoding")
            who[i, j], code[i, j] = role, flags
    tokens = ((code[..., None] >> np.arange(10)) & 1).astype(float)
    # Length-normalized binary intersections. Zero diagonal excludes self links.
    counts = tokens.sum(axis=2)
    gram = tokens @ tokens.swapaxes(1, 2)
    gram /= np.sqrt(np.maximum(1., counts[..., None] * counts[:, None, :]))
    diag = np.arange(size)
    gram[:, diag, diag] = 0
    return who, tokens, gram


def rewrite(encoded, heights=FIXED, mode="full", *, rate=.385):
    """Vectorized zero-valence specialization of State.observe, one turn per tick."""
    if mode not in ("full", "direct", "fixed") or not 0 <= rate <= 1:
        raise ValueError("unknown update or invalid rate")
    who, _, sim = encoded
    w = np.where(who >= 0, .6, 0.)
    for k in range(1, w.shape[1]):
        # Every message uses a snapshot. Later and padded slots cannot enter B.
        prior = w[:, :k]
        d = sim[:, :k, k]
        memory = np.full_like(prior, .5) if mode == "fixed" else prior
        if mode == "direct":
            related = d
        else:
            bridge = np.einsum("bij,bj->bi", sim[:, :k, :k], d * memory)
            related = d + (1 - d) * (bridge / (bridge + .125))
        g = rate * response(np.clip(related * (.5 + .5*memory), 0., 1.), heights)
        prior += g * np.where(g > 0, 1 - prior, prior)
    return w


def pool(encoded, w, rotate=False):
    """Read the turns before each party's latest message, which stays in controls."""
    who, flags, _ = encoded
    if w.shape != who.shape or not np.all((w >= 0) & (w <= 1)):
        raise ValueError("invalid per-turn weights")
    columns = []
    for role in (0, 1):
        position = np.where(who == role, np.arange(who.shape[1]), -1)
        keep = (position >= 0) & (position < position.max(axis=1, keepdims=True))
        mass = keep * w
        if rotate:
            # Cycle final strengths among this party's *earlier* utterances.
            # The same strength multiset is kept, with one-slot misbinding.
            row, col = np.nonzero(keep)
            if len(row):
                count = keep.sum(axis=1)
                idx = np.arange(len(row)) - 1
                first = np.r_[True, row[1:] != row[:-1]]
                idx[first] += count[row[first]]
                mass[row, col] = mass[row[idx], col[idx]]
        z = mass.sum(axis=1, keepdims=True)
        columns.append(np.einsum("bi,bij->bj", mass, flags)/np.where(z > 0, z, 1.))
    return np.column_stack(columns)


def clock_pool(encoded, heights):
    """A matched three-parameter age kernel independent of word meanings.

    The final turn is in controls. Give its immediate predecessor weight one,
    then apply three fitted log masses at lags two, three, and four or more.
    """
    who = encoded[0]
    if len(heights) != 3:
        raise ValueError("need three clock parameters")
    weights = np.zeros_like(who, dtype=float)
    for role in (0, 1):
        selected = who == role
        age = selected[:, ::-1].cumsum(axis=1)[:, ::-1] - 1
        mass = np.exp(np.asarray((0., 0., *heights)))[np.clip(age, 0, 4)]
        weights[selected] = mass[selected]
    return pool(encoded, weights / np.e)


def choose(candidates, people, y, train, *, seed, penalty):
    """Use only the training speakers and their responses, even for choosing knots."""
    if not candidates:
        raise ValueError("empty candidate set")
    sample, labels = people[train], y[train]
    scores = []
    for _, design in candidates:
        logits = crossfit(design[train], labels, sample, seed=seed, penalty=penalty)
        scores.append(float(np.logaddexp(0, (1-2*labels)*logits).mean()))
    return int(np.argmin(scores))


def nested(candidates, people, y, *, seed=SEED, penalty=20):
    """Inner and outer test dialogues never share either speaker with their own fit."""
    logits = np.full(len(y), np.nan)
    selected = Counter()
    for j, (train, test) in enumerate(folds(people, seed)):
        best = choose(candidates, people, y, train, seed=seed+700+j, penalty=penalty)
        key, design = candidates[best]
        selected[str(key)] += 1
        if np.isfinite(logits[test]).any():
            raise ArithmeticError("repeated test record")
        logits[test] = predict(design, y, train, test, penalty)
    if not np.isfinite(logits).all():
        raise ArithmeticError("unscored cases")
    return logits, dict(selected)


def study(rows, *, seed=SEED, trim=0, penalty=20., tune=False):
    """Fixed mechanisms plus optional, budget-matched fits of two response shapes."""
    speakers = np.array([r[:2] for r in rows])
    y = np.array([r[2] for r in rows], dtype=float)
    if not np.isin(y, [0,1]).all() or (speakers[:, 0] == speakers[:, 1]).any():
        raise ValueError("invalid endpoint or pair")
    encoded = encode(rows, trim)
    controls = matrix(rows, trim=trim)
    base = controls["last"]

    def design(mass, rotate=False):
        return np.column_stack((base, pool(encoded, mass, rotate)))

    w = rewrite(encoded)
    fixed = {"offer_last":base, "append":controls["last_and_older_mean"],
             "recent":controls["last_and_older_recent"],
             "direct":design(rewrite(encoded, mode="direct")),
             "fixed_prior":design(rewrite(encoded, mode="fixed")),
             "monotone":design(rewrite(encoded, (1/3,2/3,1))),
             "rotate":design(w, True), "write":design(w)}
    z = {name:crossfit(x, y, speakers, seed, penalty) for name, x in fixed.items()}
    chosen = {}
    if tune:
        for family in ("learned", "clock"):
            choices = []
            for key in GRID:
                if family == "learned":
                    x = design(rewrite(encoded, key))
                else:
                    x = np.column_stack((base, clock_pool(encoded, key)))
                choices.append((key, x))
            z[family], chosen[family] = nested(choices, speakers, y, seed=seed, penalty=penalty)
    loss = {k:np.logaddexp(0, (1-2*y)*v) for k,v in z.items()}
    metrics = {k:dict(mean=float(v.mean()), accepted=float(v[y==1].mean()),
                      declined_or_left=float(v[y==0].mean())) for k,v in loss.items()}
    comparisons = {}
    for target in ("write", "learned") if tune else ("write",):
        for name, values in loss.items():
            if name == target:
                continue
            d = values - loss[target]
            comparisons[name+" minus "+target] = dict(contrast(d, speakers),
                                                       worse=int((d < 0).sum()))
    real = encoded[0] >= 0
    delta = w[real] - .6
    return dict(n=len(y), speakers=len(np.unique(speakers)), accepted=int(y.sum()),
                trim=trim, seed=seed, penalty=penalty, features=base.shape[1]+20,
                weights=dict(weaker=int((delta<0).sum()), same=int((delta==0).sum()),
                             stronger=int((delta>0).sum())),
                log_loss=metrics, conditional=comparisons, training_selections=chosen)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--trim", type=int, default=0)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--penalty", type=float, default=20)
    p.add_argument("--tune", action="store_true", help="Nested, speaker-isolated model selection.")
    args = p.parse_args()
    rows = read_release(args.archive.read_bytes())
    result = study(rows, seed=args.seed, penalty=args.penalty, trim=args.trim, tune=args.tune)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
