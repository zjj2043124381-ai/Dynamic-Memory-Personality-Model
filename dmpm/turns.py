"""Learn which turns to retain when predicting the first response to a deal."""

import argparse
import json
from pathlib import Path
from typing import NamedTuple
from zipfile import BadZipFile

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .negotiation import SEED, contrast, crossfit, folds, matrix, read_release


# d = fraction on the slow timescale. Counts refer to the same speaker only.
MODES = ("mean", "recent", "neutral", "role", "message", "rotated", "salience")


class Turns(NamedTuple):
    base: np.ndarray
    group: np.ndarray
    flags: np.ndarray
    rotated: np.ndarray
    age: np.ndarray

    def take(self, mask):
        if mask.shape != (len(self.base),) or mask.dtype != np.bool_:
            raise ValueError("expected a boolean dialogue mask")
        keep = mask[self.group//2]
        g = self.group[keep]
        new = 2*(mask.cumsum()[g//2]-1) + g % 2
        return Turns(self.base[mask], new, self.flags[keep], self.rotated[keep], self.age[keep])


def turns(rows, separate_last=False, trim=0):
    """Ignore outcomes and private priorities. At most the pre-offer prefix is visible."""
    if not rows or type(trim) is not int or trim < 0:
        raise ValueError("need a nonempty sample and a nonnegative trim")
    base = matrix(rows, trim=trim)["last" if separate_last else "controls"]
    groups, flags, shifted, ages = [], [], [], []
    for i, row in enumerate(rows):
        speech = row[-1][:-trim] if trim else row[-1]
        for role in (0, 1):
            seq = [v for who, size, v in speech if who == role]
            n = len(seq)
            if separate_last:
                seq = seq[:-1]
            groups.extend([2*i+role]*len(seq))
            flags.extend(seq)
            shifted.extend(seq[-1:]+seq[:-1])
            ages.extend(n-j-1 for j in range(len(seq)))

    def unpack(values):
        codes = np.asarray(values, dtype=int)
        if np.any((codes < 0) | (codes >= 1024)):
            raise ValueError("expected ten binary turn features")
        return ((codes[:, None] >> np.arange(10)) & 1).astype(float)

    return Turns(base, np.array(groups, int), unpack(flags), unpack(shifted), np.array(ages, float))


class Pool:
    """Normalized means per role and their derivative with respect to the gate scores."""

    def __init__(self, data, mode):
        if mode not in MODES:
            raise ValueError("unknown pooling rule")
        self.mode = mode
        self.data = data
        role = np.eye(2)[data.group % 2]
        if mode in ("message", "rotated", "salience"):
            self.z = np.column_stack((role, data.rotated if mode == "rotated" else data.flags))
        elif mode == "role":
            self.z = role
        else:
            self.z = role[:, :0]
        self.fast = np.exp2(-data.age)
        self.span = np.exp2(-data.age/6)-self.fast
        self.row, col = np.nonzero(data.flags)
        self.indices = data.group[self.row]*10+col

    def read(self, gate):
        d = self.data
        if self.mode == "recent":
            w = np.exp2(-d.age/2)
            dw = np.zeros_like(w)
        elif self.mode == "mean":
            w = np.ones_like(d.age)
            dw = np.zeros_like(w)
        else:
            slow = expit(self.z@gate)
            dw = slow*(1-slow)
            if self.mode == "salience":
                w = slow
            else:
                w = self.fast + self.span*slow
                dw *= self.span
        m = 2*len(d.base)
        mass = np.bincount(d.group, weights=w, minlength=m)
        if np.any(mass[d.group] <= 0):
            raise ValueError("no positive mass within a nonempty group")
        weight = w/mass[d.group]
        total = np.bincount(self.indices, weights=weight[self.row], minlength=10*m)
        return total.reshape(m//2, 20), dw/mass[d.group]


class Fold:
    """Use the same training-only scaling for all variants, frozen at d = 1/2."""

    def __init__(self, train, y, weight=None):
        n = len(train.base)
        if not n or y.shape != (n,) or not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("expected both outcomes on the training fold")
        self.y = y.astype(float)
        weight = np.ones(n) if weight is None else np.asarray(weight)
        if weight.shape != (n,) or not np.isfinite(weight).all() or np.any(weight <= 0):
            raise ValueError("invalid dialogue weights")
        self.weight = weight/weight.mean()
        self.train = train
        neutral = Pool(train, "neutral").read(np.empty(0))[0]
        x = np.column_stack((train.base, neutral))
        self.center = np.average(x, 0, weights=self.weight)
        std = np.sqrt(np.average((x-self.center)**2, 0, weights=self.weight))
        self.scale = np.where(std > 1e-12, std, 1.)
        self.n_beta = x.shape[1]+1

    def logits(self, pool, params):
        w = params[1:self.n_beta]
        pooled, slope = pool.read(params[self.n_beta:])
        vals = (np.column_stack((pool.data.base, pooled))-self.center)/self.scale
        return params[0]+vals@w, vals, pooled, slope

    def objective(self, params, pool, penalty):
        logits, x, pooled, slope = self.logits(pool, params)
        err = self.weight*(expit(logits)-self.y)
        b, gate = params[1:self.n_beta], params[self.n_beta:]
        loss = self.weight @ np.logaddexp(0, (1-2*self.y)*logits)
        loss += (20*(b@b)+penalty*(gate@gate))/2
        grad = np.empty_like(params)
        grad[0] = err.sum()
        grad[1:self.n_beta] = x.T@err+20*b
        if len(gate):
            d = pool.data
            coef = (b/self.scale)[-20:].reshape(2, 10)
            # Each turn's effect is relative to the mean of that speaker's turns.
            ref = np.einsum("nki,ki->nk", pooled.reshape(-1, 2, 10), coef).ravel()
            dot = (d.flags @ coef.T)[np.arange(len(d.flags)), d.group % 2]
            effect = slope*(dot-ref[d.group])*err[d.group//2]
            grad[self.n_beta:] = pool.z.T@effect+penalty*gate
        return loss, grad

    def fit(self, mode, penalty=1., start=0.):
        pool = Pool(self.train, mode)
        if not np.isfinite(penalty) or penalty <= 0 or not np.isfinite(start):
            raise ValueError("invalid gate penalty or starting value")
        p = np.average(self.y, weights=self.weight)
        init = np.zeros(self.n_beta+pool.z.shape[1])
        init[0] = np.log(p/(1-p))
        init[self.n_beta:self.n_beta+2] = start
        sol = minimize(self.objective, init, args=(pool, penalty), method="BFGS", jac=True,
                       options={"gtol": 1e-6, "maxiter": 300})
        if (not np.isfinite(sol.fun) or not np.isfinite(sol.jac).all()
                or np.max(np.abs(sol.jac)) > 1e-5):
            raise RuntimeError("joint fit failed the gradient check")
        return sol.x


def forecast(d, y, people, modes=MODES, *, seed=SEED, penalty=1., start=0.,
             weight=None, interventions=False):
    """Refit in each pair of held-out speaker groups. Only test-time controls share a fit."""
    if not modes or len(set(modes)) != len(modes) or (interventions and "message" not in modes):
        raise ValueError("invalid list of models")
    scores = {m: np.full(len(y), np.nan) for m in modes}
    if interventions:
        scores.update({name: np.full(len(y), np.nan) for name in ("shift_only", "remove_only")})
    for train, test in folds(people, seed=seed):
        if np.isfinite(scores[modes[0]][test]).any():
            raise RuntimeError("overlapping test sets")
        f = Fold(d.take(train), y[train], None if weight is None else weight[train])
        held = d.take(test)
        for m in modes:
            params = f.fit(m, penalty=penalty, start=start)
            scores[m][test] = f.logits(Pool(held, m), params)[0]
            if m == "message" and interventions:
                scores["shift_only"][test] = f.logits(Pool(held, "rotated"), params)[0]
                no_content = params.copy()
                no_content[-10:] = 0
                scores["remove_only"][test] = f.logits(Pool(held, "message"), no_content)[0]
    if not all(np.isfinite(z).all() for z in scores.values()):
        raise RuntimeError("incomplete forecasts")
    return scores


def _gains(x, y, people, **kwargs):
    z = forecast(x, y, people, ("role", "message"), **kwargs)
    loss = {k: np.logaddexp(0, v*(1-2*y)) for k, v in z.items()}
    return loss["role"]-loss["message"]


def stress(d, y, people, draws):
    """Crossed person multipliers, refitting all main models. Not a calibrated interval."""
    rng = np.random.default_rng(630528)
    _, ids = np.unique(people.ravel(), return_inverse=True)
    ids = ids.reshape(people.shape)
    samples = []
    for _ in range(draws):
        w = rng.exponential(size=ids.max()+1)[ids].prod(axis=1)
        gain = _gains(d, y, people, weight=w)
        samples.append(np.average(gain, weights=w))
    return dict(draws=draws, positive=int(np.count_nonzero(np.asarray(samples) > 0)),
                quantiles=np.quantile(samples, [.025, .5, .975]).tolist())


def study(rows, draws=0):
    if type(draws) is not int or draws == 1 or draws < 0:
        raise ValueError("draws must be zero or an integer above one")
    y = np.asarray([row[2] for row in rows], float)
    people = np.asarray([row[:2] for row in rows])
    full = turns(rows)
    z = forecast(full, y, people, interventions=True)
    z["last"] = crossfit(matrix(rows)["last"], y, people)
    z["controls"] = crossfit(full.base, y, people)
    loss = {k: np.logaddexp(0, v*(1-2*y)) for k, v in z.items()}
    gain = loss["role"]-loss["message"]
    delta = {k: contrast(v-loss["message"], people) for k, v in loss.items() if k != "message"}
    result = dict(dialogues=len(y), turns=len(full.age),
                  loss={k: float(v.mean()) for k, v in loss.items()},
                  brier={k: float(((expit(v)-y)**2).mean()) for k, v in z.items()},
                  differences=delta, accepted=float(gain[y == 1].mean()),
                  other=float(gain[y == 0].mean()), positive=int((gain > 0).sum()),
                  shifts={k: float(np.mean(np.abs(expit(z[k])-expit(z["message"]))))
                          for k in ("shift_only", "remove_only")})
    minimal = narrow_forecasts(full, people, y[:, None])
    result["narrow"] = {k: float(np.logaddexp(0, v[:, 0]*(1-2*y)).mean()) for k, v in minimal.items()}
    result["narrow_gain"] = {
        k: contrast(np.logaddexp(0, minimal["equal_mix"][:, 0]*(1-2*y))
                    - np.logaddexp(0, v[:, 0]*(1-2*y)), people)
        for k, v in minimal.items() if k != "equal_mix"
    }
    result["simplicity"] = simplicity(full, y, people, rows, z)
    result["older"] = contrast(_gains(turns(rows, separate_last=True), y, people), people)
    result["trim_two"] = contrast(_gains(turns(rows, trim=2), y, people), people)
    result["other_starts"] = [float(_gains(full, y, people, start=s).mean()) for s in (-2., 2.)]
    result["other_penalties"] = {str(a): float(_gains(full, y, people, penalty=a).mean())
                                 for a in (.25, 4.)}
    result["other_splits"] = [float(_gains(full, y, people, seed=SEED+i).mean())
                              for i in range(1, 10)]
    if draws:
        result["stress"] = stress(full, y, people, draws)
    return result


def worlds(data, rate, strength):
    """Two known probability maps, using the same pre-offer covariates. No response labels."""
    if not 0 < rate < 1 or not np.isfinite(strength) or not 0 <= strength <= 32:
        raise ValueError("expected an interior rate and a strength in [0, 32]")
    result = []
    for code in (0., 3.):
        gate = np.zeros(12)
        gate[:2] = -code
        gate[2+7] = 2*code
        x = Pool(data, "message").read(gate)[0]
        z = .6*(data.base[:, :3].sum(axis=1)-4.5)+strength*(x[:, 11]-x[:, 12])
        lo, hi = -80., 80.
        for _ in range(90):
            mid = (lo+hi)/2
            if expit(z+mid).mean() < rate:
                lo = mid
            else:
                hi = mid
        logits = z+(lo+hi)/2
        if not np.isclose(expit(logits).mean(), rate, rtol=0, atol=1e-12):
            raise ValueError("could not match the target rate")
        result.append(logits)
    return np.asarray(result)


def known(logits, rounds=16384):
    """Simple-vs-simple log likelihood ratio with equal prior probabilities."""
    rng = np.random.default_rng(719284)
    prob = expit(logits)
    difference = logits[1]-logits[0]
    constant = np.diff(np.logaddexp(0, logits), axis=0).sum()
    half = np.logaddexp(0, logits.mean(axis=0)) - np.logaddexp(0, logits).mean(axis=0)
    affinity = min(1., float(np.exp(half.sum())))
    # TV <= sqrt(1-affinity**2), so these simple alternatives bound any decision rule.
    bound = (1+(1-affinity**2)**.5)/2
    values = []
    for i in range(0, rounds, 128):
        u = rng.random((min(128, rounds-i), prob.shape[1]))
        ratio = np.stack([(u < p) @ difference-constant for p in prob], axis=1)
        values.append((ratio > 0)+.5*(ratio == 0))
    mid = np.vstack(values)
    success = .5*(1-mid[:, 0]+mid[:, 1])
    expected = (prob @ difference-constant)*np.array([-1, 1])/len(difference)
    return dict(draws=rounds, expected_kl=expected.tolist(), ceiling=bound,
                choose_content=mid.mean(axis=0).tolist(), balanced=float(success.mean()),
                mcse=float(success.std(ddof=1)/np.sqrt(rounds)))


def narrow_features(d, feature):
    """Two slopes. Candidate curves fixed before fitting coefficients."""
    gate = np.zeros(12)
    if feature is not None:
        gate[:2] = -3.
        gate[feature+2] = 6.
    h = Pool(d, "message").read(gate)[0]
    return np.column_stack((np.ones(len(d.base)), d.base[:, :3].sum(axis=1)-4.5,
                            h[:, 11]-h[:, 12]))


def ridge_fit(x, targets, ridge=1., *, weight=None, offset=None):
    """Vectorized Newton steps. One independent fit per column of binary labels."""
    targets = np.asarray(targets, float)
    if (x.ndim != 2 or x.shape[1] < 1 or targets.ndim != 2 or len(x) != len(targets)
            or not targets.size or not np.all(x[:, 0] == 1.)
            or not np.isfinite(ridge) or ridge <= 0
            or not np.isfinite(x).all() or not np.isin(targets, [0, 1]).all()
            or np.any(np.ptp(targets, axis=0) == 0)):
        raise ValueError("check intercept, ridge, inputs and both labels for every fit")
    if weight is not None:
        weight = np.asarray(weight, float)
        if weight.shape != (len(x),) or not np.isfinite(weight).all() or np.any(weight <= 0):
            raise ValueError("expected positive row weights")
        weight = weight[:, None]/weight.mean()
    else:
        weight = 1.
    fixed = offset is not None
    if fixed:
        offset = np.asarray(offset, float)
        if offset.shape != targets.shape or not np.isfinite(offset).all():
            raise ValueError("expected one fixed logit per label")
    else:
        offset = 0.
    dim = x.shape[1]
    b = np.zeros((dim, targets.shape[1]))
    if fixed:
        b[0] = -np.mean(weight*offset, axis=0)
    outer = (x[:, :, None]*x[:, None, :]).reshape(len(x), dim*dim)
    penalty = np.diag([0.] + [ridge]*(dim-1))
    for _ in range(40):
        p = expit(x@b+offset)
        g = x.T@(weight*(p-targets))+penalty@b
        if np.max(abs(g)) < 1e-8:
            return b
        hess = ((weight*p*(1-p)).T@outer).reshape(-1, dim, dim)+penalty
        delta = np.linalg.solve(hess, g.T[..., None])[..., 0].T
        # With a fixed external score, bound the change in each fitted logit.
        # Clipping only coefficient steps can alternate between saturated solutions.
        change = x@delta if fixed else delta
        b -= delta/np.maximum(1., np.max(np.abs(change), axis=0)/2)
    raise RuntimeError("narrow fit did not converge")


def raw_forecast(x, y, people, ridge=1., seed=SEED):
    """Fit on the original units. The intercept must already be the first column."""
    z = np.full(len(y), np.nan)
    for train, test in folds(people, seed):
        coef = ridge_fit(x[train], y[train, None], ridge)
        z[test] = (x[test]@coef)[:, 0]
    if not np.isfinite(z).all():
        raise RuntimeError("incomplete raw forecasts")
    return z


def simplicity(d, y, people, rows, full):
    """Post-hoc controls. Cross two input sets with two scalings and two penalties."""
    small = narrow_features(d, None)
    text = Pool(d, "neutral").read(np.empty(0))[0]

    def nll(z):
        return np.logaddexp(0, z*(1-2*y))

    grid = {}
    for c, controls in (("count", small[:, 1:2]), ("full", d.base)):
        for m, speech in (("polarity", small[:, 2:3]), ("all", text)):
            x = np.column_stack((controls, speech))
            item = {}
            for penalty in (1, 20):
                raw = raw_forecast(np.column_stack((np.ones(len(y)), x)), y, people, penalty)
                std = crossfit(x, y, people, penalty=penalty)
                item["raw_"+str(penalty)] = float(nll(raw).mean())
                item["std_"+str(penalty)] = float(nll(std).mean())
            grid[c+"_"+m] = item
    variants = {"amount": small[:, :2], "polarity": small[:, [0, 2]], "neutral": small}
    for mode in ("mean", "recent"):
        z = Pool(d, mode).read(np.empty(0))[0]
        variants[mode] = np.column_stack((small[:, :2], z[:, 11]-z[:, 12]))
    variants["trim_two"] = narrow_features(turns(rows, trim=2), None)
    last = matrix(rows)["last"][:, -10:]
    variants["last"] = np.column_stack((small[:, :2], last[:, 1]-last[:, 2]))
    scores = {name: raw_forecast(x, y, people) for name, x in variants.items()}
    scores.update({key: full[key] for key in ("role", "message")})
    losses = {name: nll(z) for name, z in scores.items()}
    return dict(grid=grid, losses={k: float(z.mean()) for k, z in losses.items()},
                brier={k: float(((expit(z)-y)**2).mean()) for k, z in scores.items()},
                differences={k: contrast(z-losses["neutral"], people)
                             for k, z in losses.items() if k != "neutral"})


def narrow_forecasts(d, people, targets):
    result = {}
    cuts = list(folds(people))
    for name, item in (("equal_mix", None), ("quantity", 7), ("trade", 9)):
        x = narrow_features(d, item)
        score = np.full(targets.shape, np.nan)
        for train, test in cuts:
            score[test] = x[test]@ridge_fit(x[train], targets[train])
        if not np.isfinite(score).all():
            raise RuntimeError("incomplete narrow predictions")
        result[name] = score
    return result


def narrow_recovery(d, people, logits, runs):
    # Same uniforms as the joint fits, with bounded memory even for many draws.
    samples = {"quantity": [], "trade": []}
    p = expit(logits)
    for start in range(0, runs, 32):
        u = np.array([np.random.default_rng(544321+i).random(len(people))
                      for i in range(start, min(runs, start+32))])
        y = (u[:, None, :] < p[None, :, :]).astype(float)
        forecasts = narrow_forecasts(d, people, y.reshape(-1, len(people)).T)
        a = forecasts["equal_mix"].T.reshape(y.shape)
        for key, chunks in samples.items():
            b = forecasts[key].T.reshape(y.shape)
            offset = np.logaddexp(0, a)-np.logaddexp(0, b)
            chunks.append(np.stack([(offset-v*(a-b)).mean(axis=2) for v in (y, p)], axis=2))
    return {k: summarize(np.concatenate(chunks)) for k, chunks in samples.items()}


def replay(d, people, logits, runs):
    """Paired simulation. Return sampled and conditional gains on the held-out cases."""
    out = []
    for i in range(runs):
        u = np.random.default_rng(544321+i).random(len(people))
        pair = []
        for p in expit(logits):
            y = (u < p).astype(float)
            forecasts = forecast(d, y, people, ("role", "message"))
            a, b = forecasts["role"], forecasts["message"]
            offset = np.logaddexp(0, a)-np.logaddexp(0, b)
            pair.append([(offset-y*(a-b)).mean(), (offset-p*(a-b)).mean()])
        out.append(pair)
    return np.array(out)


def summarize(values):
    """Last axis is loss gain for sampled then expected choices. Positive selects message."""
    n = len(values)
    gain = values[:, :, 0]
    win = (gain > 0)+.5*(gain == 0)
    success = .5*(1-win[:, 0]+win[:, 1])
    return dict(draws=n, choose_content=win.mean(axis=0).tolist(),
                balanced=float(success.mean()), mcse=float(success.std(ddof=1)/np.sqrt(n)),
                gains=gain.mean(axis=0).tolist(),
                gain_mcse=(gain.std(axis=0, ddof=1)/np.sqrt(n)).tolist(),
                expected_gains=values[:, :, 1].mean(axis=0).tolist())


SCENARIOS = {"high": (.9075, 2.), "balanced": (.5, 2.), "strong": (.9075, 6.)}


def recovery(rows, runs=0):
    if type(runs) is not int or runs == 1 or runs < 0:
        raise ValueError("recovery count must be zero or an integer above one")
    data = turns(rows)
    people = np.asarray([row[:2] for row in rows])
    result = {}
    for name, (rate, strength) in SCENARIOS.items():
        z = worlds(data, rate, strength)
        result[name] = dict(rate=rate, strength=strength, known=known(z))
        if runs:
            result[name]["refitted"] = summarize(replay(data, people, z, runs))
            result[name]["narrow"] = narrow_recovery(data, people, z, runs)
    return result


def probe_rows(layout, n=13):
    """Four diagnostic prefixes. Positions count backwards within the responder."""
    a, b, c, e = layout
    if (not (1 <= a < b < n and 1 <= c < e < n)
            or min(abs(i-j) for i in (a, b) for j in (c, e)) < 3):
        raise ValueError("expected distinct older positions with separated swaps")
    result = []
    for first, second in ((a, b), (b, a)):
        for count in (c, e):
            tags = {first: 1 << 1, second: 1 << 2, count: 1 << 7}
            turns_in_order = []
            for age in reversed(range(n)):
                turns_in_order.extend(((0, 1, 0), (1, 1, tags.get(age, 0))))
            # Fixed placeholder label and priorities. Only the offer and prefix are used.
            result.append((0, 1, 0, [2, 1, 1], [1, 2, 2], [3, 4, 5], [3, 4, 5], turns_in_order))
    return result


def interaction(logits):
    return float(logits[0]-logits[1]-logits[2]+logits[3])


def probe_design(n=13):
    """Maximize an absolute log-odds interaction for one prespecified artificial rule."""
    from itertools import combinations

    if type(n) is not int or n < 7 or n > 32:
        raise ValueError("use 7 to 32 messages per role")
    fast = np.exp2(-np.arange(n, dtype=float))
    gap = np.exp2(-np.arange(n)/6)-fast
    w = fast+expit(-3.)*gap
    total = w.sum()+(expit(3.)-expit(-3.))*gap
    candidates = []
    for a, b in combinations(range(1, n), 2):
        for c, e in combinations(range(1, n), 2):
            if min(abs(i-j) for i in (a, b) for j in (c, e)) >= 3:
                value = 4*(w[a]-w[b])*(1/total[c]-1/total[e])
                candidates.append((abs(value), (a, b, c, e)))
    _, layout = max(candidates, key=lambda v: v[0])
    data = turns(probe_rows(layout, n))
    regular, dynamic = worlds(data, .5, 2.)
    return dict(candidates=len(candidates), positions=layout, fixed=interaction(regular),
                dynamic=interaction(dynamic), probabilities=expit(dynamic).tolist())


def probe_models(rows):
    """Probe fitted models with the synthetic inputs. Never fit on those inputs."""
    design = probe_design()
    diagnostic = turns(probe_rows(design["positions"]))
    x = turns(rows)
    y = np.array([r[2] for r in rows], float)
    people = np.array([r[:2] for r in rows])
    fitted = {}
    for mode in ("role", "message", "salience"):
        effects = []
        for tr, _ in folds(people):
            fold = Fold(x.take(tr), y[tr])
            w = fold.fit(mode)
            effects.append(interaction(fold.logits(Pool(diagnostic, mode), w)[0]))
        fitted[mode] = dict(low=min(effects), median=float(np.median(effects)),
                            high=max(effects), above_tol=sum(t > 1e-9 for t in effects),
                            below_tol=sum(t < -1e-9 for t in effects))
    return dict(design=design, fitted=fitted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="ConvoKit casino-corpus.zip")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--probe", action="store_true", help="evaluate four synthetic prefixes")
    choice.add_argument("--recovery", type=int, help="paired runs per scenario, 0 for known rules")
    choice.add_argument("--reweight", type=int, default=0, help="refits using person weights")
    args = parser.parse_args()
    try:
        rows = read_release(args.archive.read_bytes())
        if args.probe:
            result = probe_models(rows)
        elif args.recovery is not None:
            result = recovery(rows, args.recovery)
        else:
            result = study(rows, args.reweight)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, RuntimeError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
