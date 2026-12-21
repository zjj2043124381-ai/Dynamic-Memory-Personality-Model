"""Choice without feedback: read old associations or modify their influence?

Aggregate-only analysis of LLuettgau/revaluation, experiments 1-4 plus optional 5.
Requires NumPy and SciPy. No raw data, subject keys or fitted models are saved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import wilcoxon

from .plasticity import Rule

REVISION = "b2b72fc787c456f042d6745f01b6d4ff1c875dfd"
FINGERPRINTS = (
    "709e262985fd84a9c3ff8d45dc33e095b65b2cf0f5f8b20ca50d06482684753d",
    "94a76f48d112f90dc288ef6d425fa6374f18844ecbf522d4f006c141baa0c09a",
    "5c4b4f84cb9305fb343c7accb80803a4d456df5732492341c5998cbf3d53f022",
    "2fbd97c74b10fa5f9080098ad95e54f823a10b13afa73830db5dd844ffa071f7",
)
POST_HASH = "9342bb822200fab1f88e3405f16b5211f54c07ad2ec96ee9cd7db868a5a52f3d"
EXCLUSION_HASH = "edc88e3d9df5d95033496923b223d8e71fec50358ad64317dbaacee1ae6e624a"
ROOT_KEYS = ("candyman", "candyman2", "candyman3", "candyman_control")


@dataclass(frozen=True)
class Person:
    experiment: int
    rating: np.ndarray       # pre-conditioning CS rating
    outcome: np.ndarray      # pre-conditioning US rating
    pairing: np.ndarray      # proportion of FOC trials with US presented
    related: np.ndarray      # shared US identity, off diagonal only
    choices: np.ndarray      # revaluation: chosen and rejected CS, no outcomes
    probe: np.ndarray        # columns left, right and choice of left
    high: float              # fraction choosing the higher ranked CS in revaluation
    engaged: bool
    lures: int
    missed: int
    included: bool | None = None
    minutes: float | None = None


def fingerprint(paths):
    h = hashlib.sha256()
    for f in sorted(paths):
        h.update(f.name.encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def _valid(x):
    if x.ndim != 2 or x.shape[1] < 12 or not np.all(np.diff(x[:, 0]) > 0):
        raise ValueError("trial matrix shape or order")
    y = x[~np.isnan(x[:, 11])]
    if not np.isin(y[:, 11], (1, 2)).all():
        raise ValueError("response must be left/right/missing")
    return y


def parse(data: dict, experiment: int) -> Person:
    """Use CS texture identity across phases: local stimulus numbers change."""
    if experiment not in (1, 2, 3, 4, 5):
        raise ValueError("unknown experiment")
    foc = data["FOC"]
    if foc.ndim != 2 or foc.shape[1] < 14 or not np.isfinite(foc[:, 4]).all():
        raise ValueError("invalid conditioning table")
    identity, rating, outcome, pairing, us = {}, [], [], [], []
    # Stable, arbitrary within-participant order. Independent of probe responses.
    for k in sorted(set(foc[:, 4])):
        block = foc[foc[:, 4] == k]
        row = block[0, 5:8]
        if not np.isfinite(row).all() or not (block[:, 5:8] == row).all():
            raise ValueError("inconsistent CS-US pairing")
        if not np.isin(block[:, 13], (0, 1)).all():
            raise ValueError("unknown presentation")
        identity[k] = len(identity)
        rating.append(row[0] / 100)
        outcome.append(row[2] / 100)
        us.append(row[1])
        pairing.append(block[:, 13].mean())
    if len(identity) != (4 if experiment == 4 else 6):
        raise ValueError("unexpected number of conditioned cues")
    relation = np.equal.outer(us, us)
    np.fill_diagonal(relation, False)
    if not (relation.sum(axis=1) == 1).all():
        raise ValueError("outcomes must occur in pairs")
    choices, high, probe = [], [], []
    lures = 0
    first = _valid(data["devaluation"])
    last = _valid(data["forcedchoicekanjis"])
    for phase, rows in enumerate((first, last)):
        for row in rows:
            a = identity.get(row[3])
            b = identity.get(row[7])
            if a is None and b is None:
                if phase == 1:
                    lures += 1
                continue
            if a is None or b is None or a == b:
                raise ValueError("unknown or degenerate pair")
            left = row[11] == 1
            if phase:
                probe.append((a, b, int(left)))
            else:
                choices.append((a, b) if left else (b, a))
                high.append(left == (row[1] > row[2]))
    if not choices or not probe:
        raise ValueError("missing revaluation or test")
    return Person(experiment, np.array(rating), np.array(outcome), np.array(pairing),
                  relation, np.asarray(choices, dtype=int), np.asarray(probe, dtype=int),
                  float(np.mean(high)), experiment == 4 or float(np.mean(foc[:, 2] == 0)) <= .90, lures, len(data["forcedchoicekanjis"]) - len(last))


def load(folder: Path) -> list[Person]:
    people = []
    for experiment, key in enumerate(ROOT_KEYS, 1):
        paths = sorted((folder / f"exp{experiment}").glob("*.mat"))
        if fingerprint(paths) != FINGERPRINTS[experiment-1]:
            raise ValueError(f"check source revision or file set for exp{experiment}")
        for f in paths:
            people.append(parse(loadmat(f, variable_names=[key], simplify_cells=True)[key],
                                experiment))
    return people


def load_post(folder: Path) -> list[Person]:
    """An additional scanning-session behavioural transfer set.

    Neither author inclusion decisions nor time to probe enter the forecast.
    The pre-session FOC table has CS and US ratings. The 12-row in-session
    FOC has different column semantics. No imaging or post-rating feature.
    """
    import openpyxl

    path = folder / "fmri"
    if fingerprint(path.glob("*.mat")) != POST_HASH:
        raise ValueError("check the behavioural log release")
    workbook = folder / "exclusions.xlsx"
    if hashlib.sha256(workbook.read_bytes()).hexdigest() != EXCLUSION_HASH:
        raise ValueError("check exclusions workbook revision")
    book = openpyxl.load_workbook(workbook, read_only=True, data_only=True)
    try:
        column = [r[0] for r in book["Sheet1"].values]
        exclude = {i for i in column[column.index("fMRI"):column.index("Exp4")]
                   if isinstance(i, int)}
    finally:
        book.close()
    sample = []
    for f in sorted(path.glob("candyman_fmriLOG_*.mat")):
        pre = f.with_name(f.name.replace("fmriLOG", "fmri_preLOG"))
        data = loadmat(f, simplify_cells=True)["candyman_fmri"]
        before = loadmat(pre, simplify_cells=True)["candyman_fmri_pre"]
        if len(data["postrepsup"]) != 360:
            raise ValueError("unexpected intervening exposure")
        key = int(f.stem.split("_")[-1])
        gap = (data["forcedchoicekanjis"][0, 13] - data["devaluation"][-1, 13]) / 60
        if not np.isfinite(gap) or gap < 0:
            raise ValueError("invalid time order")
        row = parse(dict(data, FOC=before["FOC"]), 5)
        sample.append(replace(row, included=key not in exclude, minutes=float(gap)))
    return sample


def eligible(p):
    if p.experiment == 5:
        if p.included is None:
            raise ValueError("missing study 5 screen")
        return p.included
    return p.high >= .5 and p.engaged


def unoffered(people):
    """Count gated changes in cues never offered for a valid critical choice.

    A cue sharing an outcome is distinct from a cue in an untouched pair.
    This measures a property of the feature generator, not a person.
    """
    result = {}
    for kind in ("linked", "untouched"):
        counts = np.zeros(3, int)
        for p in people:
            offered = np.isin(np.arange(len(p.pairing)), p.choices)
            linked = p.related[:, offered].any(axis=1)
            mask = ~offered & (linked if kind == "linked" else ~linked)
            d = write_feature(p)[mask]
            counts += [sum(d < 0), sum(d == 0), sum(d > 0)]
        result[kind] = dict(zip(("weaker", "same", "stronger"), counts.tolist()))
    return result


def paper_check(people: list[Person], screen=True) -> dict:
    """A vs B within outcome category. Positive means a preference for A.

    In 1-3 and 5, A was offered during revaluation. In 4, A has 80% vs B's 20%
    conditioning schedule. A and B are task assignments, not chosen labels.
    """
    out = {}
    for e in sorted({p.experiment for p in people}):
        sample = [p for p in people if p.experiment == e and (not screen or eligible(p))]
        rows = []
        for p in sample:
            offered = np.unique(p.choices)
            target = (np.flatnonzero(p.pairing > .5) if e == 4 else offered)
            target = target[np.argsort(p.outcome[target])]
            a, b, y = p.probe.T
            rates = []
            for item in target:
                other = np.flatnonzero(p.related[item]).item()
                valid = ((a == item) & (b == other)) | ((a == other) & (b == item))
                if not valid.any():
                    raise ValueError("no matching within-category trial")
                rates.append(np.mean((a[valid] == item) == y[valid]))
            rows.append(rates)
        x = np.asarray(rows)
        out[e] = {"n": len(x), "mean": x.mean(axis=0).tolist(),
                  "median": np.median(x, axis=0).tolist(),
                  "p_approx": [float(wilcoxon(col - .5, method="approx", correction=False).pvalue)
                               for col in x.T]}
        if e == 5:
            out[e]["median_gap_minutes"] = float(np.median([p.minutes for p in sample]))
    return out


def _matrix(w, p, mode):
    """Two action paths: actual association or a fixed wrong pairing."""
    related = p.related
    if mode == "misbound":
        # Derange outcome pairs without using the held-out responses.
        order = np.argsort(p.outcome, kind="stable")
        twin = np.roll(order, -2)
        related = np.zeros_like(related)
        related[order[::2], twin[1::2]] = True
        related |= related.T.copy()
    transfer = related * np.sqrt(np.outer(p.pairing, p.pairing))
    if mode == "direct":
        transfer.fill(0)
    if mode == "fixed":
        w = np.full_like(w, .5)
    return transfer * w[None, :]


def write_feature(p: Person, mode: str = "full", *, rate: float = .12,
                  reverse=False) -> np.ndarray:
    """A small recurrent gate over option traces. No probe label is accessible.

    This task has no reward during revaluation. Activation, chosen/rejected
    coding and learning rate are modeling assumptions. The hinge response
    is shared with the more general event model; the feature encoder differs.
    """
    if mode not in ("full", "direct", "fixed", "misbound", "monotone", "append"):
        raise ValueError("unknown mode")
    if mode == "append":
        return np.zeros_like(p.pairing)
    r = Rule(rate=rate, mode="monotone" if mode == "monotone" else "full")
    w = p.pairing.copy()
    for win, lose in p.choices[::-1] if reverse else p.choices:
        signal = np.zeros_like(w)
        signal[win], signal[lose] = 1.0, .55
        # An untouched option can be linked through a common conditioned US.
        assoc = _matrix(w, p, mode)
        relevance = signal + (1 - signal) * (assoc @ signal)
        activation = relevance * (.75 if mode == "fixed" else .5 + .5 * w)
        drive = np.asarray([r.response(float(a)) for a in activation]) * rate
        w = w + drive * np.where(drive > 0, 1 - w, w)
    return w - p.pairing


def item_features(p: Person) -> dict[str, np.ndarray]:
    """All inputs stop before the first probe. Match controls by data access."""
    fixed = np.column_stack((p.rating, p.outcome, p.pairing, p.outcome * p.pairing))
    signed = np.zeros_like(p.rating)
    exposure = np.zeros_like(p.rating)
    last = np.zeros_like(p.rating)
    learned = np.column_stack([p.outcome * p.pairing] * 3)
    for win, lose in p.choices:
        signed[win] += 1
        signed[lose] -= 1
        exposure[[win, lose]] += 1
        last *= .75
        last[win] += 1
        last[lose] -= 1
        # Choice reinforcement (chosen=1, rejected=0), never a food reward.
        rates = np.array([.05, .2, .6])
        learned[win] += rates * (1 - learned[win])
        learned[lose] -= rates * learned[lose]
    freq = np.divide(signed, exposure, out=np.zeros_like(signed), where=exposure > 0)
    strength = np.column_stack((signed / len(p.choices), exposure / len(p.choices),
                                freq, last / 4, learned))
    base = np.column_stack((fixed, strength, p.related @ strength))
    out = {"conditioning": fixed, "history": base}
    for mode in ("direct", "fixed", "monotone", "misbound", "full", "reverse"):
        f = write_feature(p, "full" if mode == "reverse" else mode, reverse=mode == "reverse")
        out[mode] = np.column_stack((base, f))
    return out


def _block(p, features, first_only=False):
    a, b, y = p.probe.T
    if first_only:
        a, b, y = a[:1], b[:1], y[:1]
    # Group identical ordered pairs for exact likelihood compression.
    pairs, ix = np.unique(np.column_stack((a, b)), axis=0, return_inverse=True)
    counts = np.bincount(ix.ravel())
    z = np.bincount(ix.ravel(), weights=y) / counts
    return (np.column_stack((np.ones(len(z)), features[pairs[:, 0]] - features[pairs[:, 1]])),
            z, counts / len(y))


def _fit(blocks: list, penalty: float):
    x, y, weight = map(np.concatenate, zip(*blocks))
    return _optimize(x, y, weight / len(blocks), penalty, np.zeros(x.shape[1]))


def _optimize(x, y, weight, penalty, initial):
    def objective(b):
        logits = x @ b
        cost = weight @ (np.logaddexp(0, logits) - y * logits)
        gradient = x.T @ (weight * (expit(logits) - y))
        return cost + .5 * penalty * (b @ b), gradient + penalty * b

    result = minimize(objective, initial, method="L-BFGS-B", jac=True,
                      options=dict(ftol=1e-13, gtol=1e-9, maxiter=400))
    if not result.success or np.max(np.abs(result.jac)) > 1e-5:
        raise ArithmeticError("fit did not converge")
    return result.x


def _loss(block, b):
    x, y, mass = block
    t = x @ b
    return float(mass @ (np.logaddexp(0, t) - y*t))


def shift_diagnostic(blocks, history, full):
    """Evaluate a *fixed* path in log-odds, never fit on held-out choices.

    The last column is new. All preceding columns, including the intercept,
    have the same definition in both models. At scale 0 the derivative of
    log-score gain equals residual alignment. Curvature can only cost score.
    """
    if len(full) != len(history) + 1 or not blocks:
        raise ValueError("need nested fits and held-out blocks")
    rows = []
    for x, y, mass in blocks:
        base = x[:, :-1] @ history
        refit = x[:, :-1] @ (full[:-1] - history)
        added = x[:, -1] * full[-1]
        move = refit + added
        p = expit(base)
        residual = mass * (y - p)
        slope = residual @ move

        def cost(scale):
            # KL(p || sigmoid(base + scale * move)), stable in both tails.
            d = scale * move
            return mass @ (np.logaddexp(0., base + d) - np.logaddexp(0., base) - p*d)

        rows.append((slope, residual @ added, residual @ refit, cost(1.),
                     .25*slope - cost(.25), .5*slope - cost(.5)))
    data = np.asarray(rows)
    slope, gate, refit, kl, quarter, half = map(float, data.mean(axis=0))
    return dict(alignment=slope, added_alignment=gate, refit_alignment=refit,
                kl_cost=kl, gain=slope-kl, quarter_gain=quarter, half_gain=half,
                nonpositive_slope=int(np.count_nonzero(data[:, 0] <= 0)),
                positive_slope_but_worse=int(np.count_nonzero(
                    (data[:, 0] > 0) & (data[:, 0] < data[:, 3]))))


def _resample(people, blocks, train, held, params, penalty, draws, seed):
    """Pair both models in every draw; preserve training study composition.

    Each training person has unit mass before resampling. Repeated selections
    get integer multiplicity. Test participants are independent of the fit.
    These are intervals conditional on the studies, not new-study intervals.
    """
    rng = np.random.default_rng(seed)
    strata = [np.array([j for j in train if people[j].experiment == study])
              for study in sorted({people[j].experiment for j in train})]
    study_ix = [[train.index(j) for j in group] for group in strata]
    packed = {}
    for name in params:
        row_ids = np.repeat(np.arange(len(train)), [len(blocks[name][j][1]) for j in train])
        x, y, wt = map(np.concatenate, zip(*(blocks[name][j] for j in train)))
        packed[name] = (row_ids, x, y, wt / len(train))

    gains, slopes = [], []
    for _ in range(draws):
        ix = np.concatenate([rng.choice(g, len(g)) for g in study_ix])
        count = np.bincount(ix, minlength=len(train))
        test = rng.choice(held, len(held))
        means = {}
        for name, initial in params.items():
            rows, x, y, wt = packed[name]
            coef = _optimize(x, y, wt * count[rows], penalty, initial)
            if name == "full":
                slopes.append(float(coef[-1]))
            means[name] = np.mean([_loss(blocks[name][j], coef) for j in test])
        gains.append(means["history"] - means["full"])
    return {"refits":draws, "seed":seed,
            "gain_interval":np.quantile(gains, [.025, .975]).tolist(),
            "gate_interval":np.quantile(slopes, [.025, .975]).tolist()}


def transfer(people, *, penalty=.001, n=4999, seed=2403, first_only=False, refits=0):
    """Train on two experiments, test the entire third. 4 and 5 are transfer-only."""
    if type(refits) is not int or refits < 0 or n < 1 or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("positive draws and penalty required")
    inputs = [item_features(p) for p in people]
    studies = {p.experiment for p in people}
    if studies not in ({1, 2, 3, 4}, {1, 2, 3, 4, 5}):
        raise ValueError("all four experiments required")
    report = {}
    for test in sorted(studies):
        train = [j for j, p in enumerate(people) if p.experiment not in (test, 4, 5)]
        held = [j for j, p in enumerate(people) if p.experiment == test]
        scores, params = {}, {}
        for name in inputs[0]:
            b = _fit([_block(people[j], inputs[j][name]) for j in train], penalty)
            scores[name] = np.array([_loss(_block(people[j], inputs[j][name], first_only), b)
                                     for j in held])
            params[name] = b
        diff = scores["history"] - scores["full"]
        rng = np.random.default_rng(seed + test)
        ci = np.quantile(rng.choice(diff, size=(n, len(diff))).mean(axis=1), [.025, .975])
        report[test] = dict(train=len(train), test=len(held), gain=float(diff.mean()),
                            interval=ci.tolist(), helped=int((diff > 0).sum()),
                            worse=int((diff < 0).sum()), lower_decile=float(np.quantile(diff,.1)),
                            gate_coefficient=float(params["full"][-1]),
                            loss={k:float(v.mean()) for k,v in scores.items()})
        check = shift_diagnostic(
            [_block(people[j], inputs[j]["full"], first_only) for j in held],
            params["history"], params["full"])
        if abs(check["gain"] - report[test]["gain"]) > 1e-10:
            raise ArithmeticError("held-out score decomposition failed")
        report[test]["logit_shift"] = check
        if refits:
            pair = {name:params[name] for name in ("history", "full")}
            blocks = {name:[_block(p, f[name], first_only and p.experiment == test)
                           for p, f in zip(people, inputs)] for name in pair}
            report[test]["paired_refit"] = _resample(
                people, blocks, train, held, pair, penalty, refits, seed + 1000 + test)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--post", action="store_true", help="Include study 5 as transfer-only.")
    p.add_argument("--penalty", type=float, default=.001)
    p.add_argument("--bootstrap", type=int, default=4999)
    p.add_argument("--seed", type=int, default=2403)
    p.add_argument("--refits", type=int, default=0, help="Resample and refit both models per split.")
    p.add_argument("--first-only", action="store_true", help="Score only the first valid conditioned probe")
    p.add_argument("--screened", action="store_true",
                   help="Apply the paper inclusion filter to transfer training and testing only.")
    args = p.parse_args()
    people = load(args.folder)
    if args.post:
        people.extend(load_post(args.folder))
    sizes = {j: {"records": len(ps), "choices": sum(len(p.choices) for p in ps),
                 "probe": sum(len(p.probe) for p in ps), "lures": sum(p.lures for p in ps),
                 "missed": sum(p.missed for p in ps), "unoffered": unoffered(ps)}
             for j in sorted({p.experiment for p in people}) for ps in [[p for p in people if p.experiment == j]]}
    print(json.dumps(dict(revision=REVISION, counts=sizes, screen=paper_check(people),
                          all_people=paper_check(people, False), seed=args.seed,
                          bootstrap=args.bootstrap, penalty=args.penalty,
                          first_only=args.first_only, transfer_screened=args.screened,
                          transfer=transfer(
                              [p for p in people if eligible(p)] if args.screened else people,
                              penalty=args.penalty, n=args.bootstrap, seed=args.seed,
                              first_only=args.first_only, refits=args.refits)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
