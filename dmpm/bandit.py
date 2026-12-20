"""Two-block prediction from chosen rewards only. NumPy is required for this study.

Rows must stay aligned by person. Each block starts with an empty history.
Only aggregate results leave study(). No identifiers or trial records are emitted.
"""

from math import sqrt
from typing import NamedTuple

import numpy as np

GRID = (.5, 1., 2., 4., 8., 16.)
ALPHAS = (.05, .1, .2, .4, .6, .8)
_TIME = (("equal", None),) + tuple(
    (name, h) for name in ("single", "dual", "hyperbolic") for h in GRID
)
_EXTRA = _TIME + tuple(("q", alpha) for alpha in ALPHAS)
_COLS = {("static", None): (), ("action", None): (0,), ("strong", None): (0, 1)}
_COLS.update({key: (0, 1, i + 2) for i, key in enumerate(_EXTRA)})
_METRICS = ("log_loss", "brier")
_PERSONAL = {k: np.array([_COLS[k, h][-1] for h in grid])
             for k, grid in (("single", GRID), ("dual", GRID), ("q", ALPHAS))}


def _kernel(name, h, age):
    if name == "equal":
        return np.ones_like(age)
    if name == "single":
        return 2 ** (-age / h)
    if name == "dual":
        return (2 ** (-age / (h / 4)) + 2 ** (-age / (45 * h / 8))) / 2
    return 1 / (1 + age / h)


def _features(actions, rewards):
    """Yield trial t features before consuming action and chosen reward at t."""
    # Normalize in float64 even for half-precision arrays in the refit path.
    rewards = np.asarray(rewards, dtype=float)
    n, trials = actions.shape
    ages = np.arange(1, trials + 1, dtype=float)
    weights = np.array([_kernel(k, h, ages) for k, h in _TIME])
    signals = np.empty((n, trials))
    previous = np.zeros((n, 2))
    q = np.zeros((n, 2, len(ALPHAS)))
    people = np.arange(n)
    for t in range(trials):
        w = weights[:, :t][:, ::-1]
        evidence = np.einsum("nt,kt->nk", signals[:, :t], w) / (1 + w.sum(axis=1))
        yield np.column_stack((previous, evidence, q[:, 1] - q[:, 0]))
        choice = (actions[:, t] == 2).astype(int)
        reward = (rewards[:, t] - 50.) / 49
        previous[:, 0] = 2 * choice - 1
        previous[:, 1] = signals[:, t] = previous[:, 0] * reward
        q[people, choice] += ALPHAS * (reward[:, None] - q[people, choice])


def _prob(z):
    return .5 + .5 * np.tanh(.5 * z)


def _solve(x, y, *, intercepts=True):
    """Unit ridge on fitted coefficients. Optionally fix all intercepts at zero."""
    n, _, k = x.shape
    b, beta = np.zeros(n), np.zeros(k)
    signs = 1 - 2 * y

    def objective(a, w):
        z = a[:, None] + np.einsum("ntk,k->nt", x, w)
        return np.logaddexp(0, signs * z).sum() + (a @ a + w @ w) / 2, z

    cost, logits = objective(b, beta)
    for _ in range(50):
        p = _prob(logits)
        error, weight = y - p, p * (1 - p)
        g = error.sum(axis=1) - b
        if not intercepts:
            g.fill(0.)
        r = np.einsum("nt,ntk->k", error, x) - beta
        norm = float(max(abs(g).max(), abs(r).max(initial=0.)))
        if norm <= 1e-8:
            return float(cost), b, beta, norm

        # Eliminate the diagonal person block, solving for shared slopes.
        diag = 1 + weight.sum(axis=1)
        cross = np.einsum("nt,ntk->nk", weight, x)
        if not intercepts:
            cross.fill(0.)
        hess = np.eye(k) + np.einsum("nt,nti,ntj->ij", weight, x, x)
        reduced = hess - cross.T @ (cross / diag[:, None])
        dw = np.linalg.solve(reduced, r - cross.T @ (g / diag)) if k else beta
        db = (g - cross @ dw) / diag
        descent = g @ db + r @ dw
        for j in range(30):
            step = .5 ** j
            a, w = b + step * db, beta + step * dw
            value, z = objective(a, w)
            if value <= cost - .0001 * step * descent + 1e-14 * (1 + cost):
                b, beta, cost, logits = a, w, value, z
                break
        else:
            raise RuntimeError("bandit line search failed")
    raise RuntimeError("bandit fit did not converge")


class _Fit(NamedTuple):
    scale: float | None
    cols: tuple[int, ...]
    intercepts: np.ndarray
    slopes: np.ndarray


def _reselect(fit, cols, x, y, *, audit=None):
    """Only the feature column varies. All coefficients and ridge terms stay fixed."""
    _, selected, b, beta = fit
    cols = np.asarray(cols)
    y = np.asarray(y, dtype=float)
    if (cols.ndim != 1 or cols.dtype.kind not in "iu" or not len(cols)
            or np.any(cols < 2) or np.any(cols >= x.shape[-1])
            or not any(selected[-1] in grid and np.isin(cols, grid).all()
                       for grid in _PERSONAL.values())):
        raise ValueError("invalid candidate columns for shared fit")
    base = b[:, None] + np.einsum("ntk,k->nt", x[:, :, :2], beta[:2])
    losses = [np.logaddexp(0, (1 - 2 * y) * (base + beta[2] * x[:, :, j])).sum(axis=1)
              for j in cols]
    chosen = cols[np.argmin(losses, axis=0)]
    if audit is not None:
        near = np.asarray(losses) <= np.min(losses, axis=0) + 1e-12
        audit["multiple"] = near.sum(axis=0) > 1
        audit["fallback"] = near[cols == selected[-1]].any(axis=0) & (chosen != selected[-1])
    chosen.flags.writeable = False
    return chosen


def _fit(actions, rewards):
    """Block one only. Strict improvement retains the first candidate on ties."""
    n, trials = actions.shape
    x = np.empty((n, trials, 2 + len(_EXTRA)))
    for t, row in enumerate(_features(actions, rewards)):
        x[:, t] = row
    y = (actions == 2).astype(float)
    fits, costs, worst = {}, {}, 0.
    for (name, scale), cols in _COLS.items():
        cost, b, beta, norm = _solve(np.take(x, cols, axis=2), y)
        worst = max(worst, norm)
        if name not in costs or cost < costs[name]:
            fits[name] = _Fit(scale, cols, b, beta)
            costs[name] = cost

    for fit in fits.values():
        fit.intercepts.flags.writeable = fit.slopes.flags.writeable = False
    personal = {k: _reselect(fits[k], cols, x, y) for k, cols in _PERSONAL.items()}
    return fits, personal, worst


def _mismatch(losses, chosen):
    """Mean excess log loss for all other donors, including duplicate scales."""
    n = len(chosen)
    if n < 2:
        return None
    own = chosen[:, None] == _PERSONAL["single"]
    counts = own.sum(axis=0) - own
    return float(((losses - losses[own][:, None]) * counts).sum() / (n * (n - 1)))


def _allocation(diff, chosen, switches, eligible, observed, draws=9999):
    """Reference randomization of labels within training-switch strata.

    A participant can keep their own label. Within a stratum, permuting the
    columns of a doubly centered loss table preserves the row and column totals.
    Only the association of scales with recipients changes.
    """
    seed = 43039
    rng = np.random.default_rng(seed)
    n = int(eligible.sum())
    sim = np.zeros(draws)
    groups = np.unique(switches[eligible])
    variance = changes = score = 0.
    active = 0
    for s in groups:
        ix = np.flatnonzero(switches == s)
        m = len(ix)
        d = diff[np.ix_(ix, ix)]
        h = chosen[ix]
        changes += np.count_nonzero(h[:, None] != h[None, :]) / m
        z = (d.mean(axis=1, keepdims=True) - d) * (m / ((m - 1) * n))
        z -= z.mean(axis=0)
        if abs(z).max() <= 64 * np.finfo(float).eps * abs(d).max() / n:
            continue
        active += 1
        score += float(z.trace())
        variance += float((z * z).sum()) / (m - 1)
        j = np.arange(m)
        permutations = rng.permuted(np.broadcast_to(j, (draws, m)), axis=1)
        sim += z[j, permutations].sum(axis=1)
    if not np.isclose(score, observed, rtol=1e-12, atol=1e-14):
        raise ArithmeticError("identity permutation differs from observed match score")
    tolerance = 128 * np.finfo(float).eps * max(1., abs(score))
    ge = int(np.count_nonzero(sim >= score - tolerance))
    return dict(draws=draws, seed=seed, variable_strata=active,
                self_rate=len(groups) / n, change_rate=float(changes / n),
                sd=sqrt(variance), ge=ge, upper=(ge + 1) / (draws + 1))


def _matched(losses, chosen, train_actions):
    """Restrict donors by exact switch counts in the first block, never by test outcomes."""
    switches = (train_actions[:, 1:] != train_actions[:, :-1]).sum(axis=1)
    allowed = switches[:, None] == switches[None, :]
    np.fill_diagonal(allowed, False)
    own = chosen[:, None] == _PERSONAL["single"]
    n = len(chosen)
    other = np.logical_not(np.eye(n, dtype=bool))
    eligible = allowed.any(axis=1)
    # For each recipient, take the mean across other people, not unique scales.
    diff = losses[:, own.argmax(axis=1)] - losses[own][:, None]
    count = int(eligible.sum())
    out = dict(eligible=count, total=n, strata=int(len(np.unique(switches[eligible]))),
               unrestricted=None, matched=None, different_scale_rate=None, allocation=None)
    if count:
        def mean(a, mask):
            return float(((a * mask).sum(axis=1)[eligible] / mask.sum(axis=1)[eligible]).mean())

        out.update(unrestricted=mean(diff, other), matched=mean(diff, allowed),
                   different_scale_rate=mean(chosen[:, None] != chosen[None, :], allowed))
        out["allocation"] = _allocation(diff, chosen, switches, eligible, out["matched"])
    return out


def _score(actions, rewards, fits, personal, *, train_actions=None):
    """Roll forward on a fresh block. Read outcomes only after computing the logits."""
    n, trials = actions.shape
    people = np.arange(n)
    models = dict(fits)
    models.update({f"personal_{k}": fits[k] for k in personal})
    scores = {key: np.zeros((n, 2)) for key in models}
    single = fits["single"]
    grid_losses = np.zeros((n, len(GRID)))
    for t, row in enumerate(_features(actions, rewards)):
        logits = {}
        for key, (_, cols, b, beta) in models.items():
            x = np.take(row, cols, axis=1)
            if key.startswith("personal_"):
                x[:, -1] = row[people, personal[key.removeprefix("personal_")]]
            logits[key] = b + x @ beta
        grid_logits = np.column_stack([
            single.intercepts + np.take(row, (0, 1, j), axis=1) @ single.slopes
            for j in _PERSONAL["single"]
        ])
        y = (actions[:, t] == 2).astype(float)
        grid_losses += np.logaddexp(0, (1 - 2 * y[:, None]) * grid_logits)
        for key, z in logits.items():
            scores[key][:, 0] += np.logaddexp(0, (1 - 2 * y) * z)
            scores[key][:, 1] += (_prob(z) - y) ** 2
    grid_losses /= trials
    scores = {key: value / trials for key, value in scores.items()}
    penalty = _mismatch(grid_losses, personal["single"])
    if train_actions is None:
        return scores, penalty
    return scores, penalty, _matched(grid_losses, personal["single"], train_actions)


def _paired(diff):
    out = {}
    for k, values in zip(_METRICS, diff.T):
        mean = float(values.mean())
        se = float(values.std(ddof=1) / sqrt(len(values))) if len(values) > 1 else None
        ci = [mean - 1.96 * se, mean + 1.96 * se] if se is not None else None
        out[k] = dict(mean=mean, se=se, ci95=ci, positive=int((values > 0).sum()))
    return out


def _orientation(actions, rewards, fits, personal, natural):
    """Flip only test-block labels, with and without mirroring the intercepts."""
    flipped = {k: v._replace(intercepts=-v.intercepts) for k, v in fits.items()}
    equivalent, _ = _score(3 - actions, rewards, flipped, personal)
    maximum = max(float(abs(natural[k] - equivalent[k]).max()) for k in natural)
    if maximum > 1e-12:
        raise ArithmeticError("label recoding changed an equivalent score")
    wrong, _ = _score(3 - actions, rewards, fits, personal)
    return dict(max_abs_equivalent=maximum,
                single_minus_dual=_paired(wrong["single"] - wrong["dual"]),
                single_minus_personal_single=_paired(wrong["single"] - wrong["personal_single"]))


def study(actions, rewards) -> dict:
    """Anonymous aligned arrays of shape (people, 2, 72). Rewards are chosen outcomes."""
    a, r = np.asarray(actions), np.asarray(rewards)
    if a.ndim != 3 or not len(a) or a.shape[1:] != (2, 72) or r.shape != a.shape:
        raise ValueError("expected matching nonempty (people, 2, 72) arrays")
    if (a.dtype.kind not in "iuf" or r.dtype.kind not in "iuf"
            or not np.all((a == 1) | (a == 2)) or not np.all((r >= 1) & (r <= 99))):
        raise ValueError("actions must be 1 or 2 and chosen rewards in [1, 99]")
    r = r.astype(float, copy=False)
    fits, personal, worst = _fit(a[:, 0], r[:, 0])
    scores, penalty, match = _score(a[:, 1], r[:, 1], fits, personal, train_actions=a[:, 0])
    models = {k: dict(zip(_METRICS, map(float, v.mean(axis=0)))) for k, v in scores.items()}
    for key, fit in fits.items():
        if fit.scale is not None:
            models[key]["alpha" if key == "q" else "h"] = fit.scale
    gain = scores["single"] - scores["personal_single"]
    paired_gain = _paired(gain)
    for metric, values in zip(_METRICS, gain.T):
        paired_gain[metric]["ties"] = int((values == 0).sum())
    same = personal["single"] == fits["single"].cols[-1]
    contrasts = [("personal_single", "personal_dual"), ("personal_single", "personal_q"),
                 ("dual", "personal_dual"), ("q", "personal_q")]
    same_exact = bool((gain[same] == 0).all()) if same.any() else None
    return dict(
        design=dict(people=len(a), train_block=1, test_block=2, trials_per_block=72,
                    grid=list(GRID), alphas=list(ALPHAS), ridge=1.,
                    history="reset each block, predict action 2 before reading chosen reward",
                    strong="person intercept, previous signed action and signed reward",
                    personal="reselect single h in block one with all coefficients frozen",
                    posthoc="repeat for dual and q, compare to all other single scale donors",
                    paired="model minus dual, conditional on frozen fits, one pair per person",
                    primary="single minus dual log loss",
                    personal_gain="single minus personal_single"),
        diagnostics=dict(fits=len(_COLS), max_abs_gradient=worst, same_single_h=int(same.sum()),
                         same_single_h_exact=same_exact),
        models=models, paired={k: _paired(v - scores["dual"]) for k, v in scores.items()},
        personal_gain=paired_gain,
        posthoc=dict(
            counts={k: (personal[k][:, None] == cols).sum(axis=0).tolist()
                    for k, cols in _PERSONAL.items()},
            paired={f"{left}_minus_{right}": _paired(scores[left] - scores[right])
                    for left, right in contrasts},
            single_mismatch_penalty=penalty,
            matched_switches=match,
            label_flip=_orientation(a[:, 1], r[:, 1], fits, personal, scores),
        ),
    )


def _refit_intervals(actions, rewards, draws):
    """Resample whole people. Keep both blocks together and refit every candidate."""
    from collections import Counter
    from random import Random

    n, seed = len(actions), 724091
    rng = Random(seed)
    grids = {k: Counter() for k in ("single", "dual", "hyperbolic", "q")}

    def compute(a, r):
        fits, personal, _ = _fit(a[:, 0], r[:, 0])
        scores, _ = _score(a[:, 1], r[:, 1], fits, personal)
        pairs = (("single", "dual"), ("single", "personal_single"), ("q", "dual"),
                 ("personal_single", "personal_dual"), ("personal_single", "personal_q"))
        return fits, {f"{i}_minus_{j}": scores[i] - scores[j] for i, j in pairs}

    _, original = compute(actions, rewards)
    # Keep a separate intercept and one penalty per copy, even for duplicates.
    samples = {k: [] for k in original}
    for _ in range(draws):
        ids = [rng.randrange(n) for _ in range(n)]
        fits, refit = compute(actions[ids], rewards[ids])
        for name, counts in grids.items():
            counts[str(fits[name].scale)] += 1
        for label in original:
            samples[label].append([original[label][ids].mean(axis=0), refit[label].mean(axis=0)])
    results = {}
    for label, values in samples.items():
        fixed, refit = np.array(values).transpose(1, 2, 0)
        results[label] = {
            k: dict(fixed=np.quantile(x, [.025, .975]).tolist(),
                    refit=np.quantile(y, [.025, .975]).tolist(),
                    opposite_sign=int((x * y < 0).sum()))
            for k, x, y in zip(_METRICS, fixed, refit)
        }
    return dict(draws=draws, seed=seed, unit="person including both blocks",
                grid_counts=grids, percentile_ci95=results)


# The optional external study accepts only the unmodified, published v1 ZIP.
# Never extract it to disk or run the accompanying scripts.
ARCHIVE_SHA256 = "6671d8401e89862139d472f596266f2078c5b5c9e2a802d1f4c52e26c86c4481"


def _observed(row):
    """Return only the chosen payoff, in original order, for each block."""
    actions = np.asarray(row["actions"]).reshape(-1)
    blocks = np.asarray(row["blocks"]).reshape(-1)
    if not np.array_equal(blocks, np.repeat([1, 2], 72)):
        raise ValueError("expected the two original blocks in chronological order")
    if actions.size != 144 or not np.isin(actions, [1, 2]).all():
        raise ValueError("expected arm codes 1 and 2")
    arms = [np.ravel(row[key]) for key in ("reward_1", "reward_2")]
    if any(len(v) != 144 for v in arms):
        raise ValueError("expected 144 payoffs per arm")
    chosen = np.where(actions == 1, *arms)
    if not (np.isfinite(chosen).all() and np.all((1 <= chosen) & (chosen <= 99))):
        raise ValueError("invalid observed points")
    return actions.reshape(2, 72), chosen.reshape(2, 72)


def load_public(source):
    """Read Wyart v1 (CC BY 4.0), partial feedback, without exporting identifiers."""
    import hashlib
    import io
    import zipfile

    # Bound the read at one byte beyond the size of the original archive.
    raw = source.read(1_626_498)
    if hashlib.sha256(raw).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("expected the original NoisyRNN_fulldata_behavior.zip from Zenodo 12532395")
    from scipy.io import loadmat

    with zipfile.ZipFile(io.BytesIO(raw)) as data:
        members = [name for name in data.namelist()
                   if name.startswith("fulldata/fulldata_complete0_") and name.endswith(".mat")]
        if len(set(members)) != 230 or len(members) != 230:
            raise ValueError("partial-feedback sample does not match the archived study")
        fields = ("actions", "blocks", "reward_1", "reward_2")
        rows = [_observed(loadmat(io.BytesIO(data.read(name)), variable_names=fields))
                for name in members]
    return tuple(np.stack(items) for items in zip(*rows))


def _checks(actions, rewards):
    """Post-hoc clock ablations and seed sensitivity on the same participants."""
    from . import clocks, older, transfer

    wide = older.WIDE
    clock_reports = {name: clocks.study(actions, rewards, alphas=grid)
                     for name, grid in (("original", ALPHAS), ("wide", wide))}
    summaries = []
    for seed in range(transfer.SEED, transfer.SEED + 10):
        result = transfer.study(actions, rewards, seed=seed, readout=(seed == transfer.SEED))
        if not summaries:
            first = result
        split_scores = {}
        for label in ("intercept_only", "with_inertia"):
            row = result[label]
            mixture = result["probability_mixture"][label]["single"]
            for key, name in (("personal_single", "single"), ("personal_q", "q")):
                gain = row["paired"][f"{name}_minus_{key}"]["log_loss"]["mean"]
                split_scores[f"{label}_{name}_gain"] = gain
            split_scores[f"{label}_personal_q_minus_personal_single"] = row["paired"][
                "personal_single_minus_personal_q"]["log_loss"]["mean"] * -1
            split_scores[f"{label}_quarter_gain"] = mixture["primary"]["log_loss"]["gain"]
        split_scores.update({"online_"+k: v for k, v in result["online_gains"].items()})
        summaries.append(dict(seed=seed, **split_scores))
    ranges = {k: [min(r[k] for r in summaries), max(r[k] for r in summaries)]
              for k in split_scores}
    matched = clocks.transfer_check(actions, rewards, seed=transfer.SEED, wide=wide, traces=True)
    tails = older.study(actions, rewards, seed=transfer.SEED)
    # With raw columns and the original reference the arm model must be Q.
    raw = matched["raw_50"]["models"]["arm_raw"]
    q = first["with_inertia"]["models"]["personal_q"]
    if any(abs(raw[key] - q[key]) > 1e-10 for key in _METRICS):
        raise ArithmeticError("matched arm-clock result disagrees with personal Q")
    return dict(clocks=clock_reports, matched=matched, older=tails, transfer=dict(
        first=first, split_scores=summaries, ranges=ranges,
        notes="The same people in ten partitions. No independent-seed inference. "
              "Gains subtract personal or mixed loss from shared loss. "
              "q_minus_single compares both personal selectors.",
    ))


def public_study(source, draws=0, *, checks=False):
    if type(draws) is not int or draws < 0:
        raise ValueError("draws must be a nonnegative integer")
    if type(checks) is not bool:
        raise ValueError("checks must be a boolean")
    actions, rewards = load_public(source)
    report = study(actions, rewards)
    if draws:
        report["bootstrap"] = _refit_intervals(actions, rewards, draws)
    if checks:
        report["checks"] = _checks(actions, rewards)
        if draws:
            from .transfer import _online_refit
            report["checks"]["online_bootstrap"] = _online_refit(actions, rewards, draws)
    report.update(
        synthetic=False,
        source=dict(author="Valentin Wyart", year=2024, version=1,
                    title="Computation noise promotes zero-shot adaptation to uncertainty "
                          "during decision-making in artificial neural networks",
                    doi="https://doi.org/10.5281/zenodo.12532395",
                    license="https://creativecommons.org/licenses/by/4.0/",
                    sha256=ARCHIVE_SHA256,
                    selection="Partial feedback only, all 230 participants. No score exclusions.",
                    changes="Selected rewards only. Added features, fits and paired forecasts."),
    )
    return report
