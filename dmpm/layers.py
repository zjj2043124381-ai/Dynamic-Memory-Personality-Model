"""Three optional memory routes and six forecasters on early two-step sessions.

Fit on separate people. Scores for every possible block decision are used for
offline evaluation. The deployed choice sees only summaries of completed rows.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.special import expit

from . import block_value as b, twostep as ts

MODELS = ("linked", "Q", "window", "MB", "state_window", "hybrid")
BITS = (1, 2, 4)
MASKS = np.arange(8)
FEE = np.array([.0005*bool(i & 1)+.0005*bool(i & 2)+.00025*bool(i & 4)
                for i in MASKS])
B, N, W = b.B, b.STEPS, b.BLOCK
FAMILY = len(MODELS)-1+3


def early(raw, *, ny_pair=False):
    """The one long log in each Lisbon task is included without padding."""
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        fixed = ts.verified_members(z, ts.ENTRY, ts.CONTENT)
        changing = ts.verified_members(z, ts.SWITCH_ENTRY, ts.SWITCH_CONTENT)
        slow = ts.verified_members(z, b.PATTERN, b.SLOW)

        def read(keys, counts, sessions):
            out = []
            for group, count in counts:
                people = sorted({k[-2] for k in keys if k[:-2] == group}, key=int)
                if len(people) != count:
                    raise ValueError("unexpected people")
                for p in people:
                    pair = []
                    for j in sessions:
                        data = z.read(keys[group+(p, j)])
                        n = data.count(b" :trial-")
                        if n not in ((N,) if keys is slow else (300, 310)):
                            raise ValueError("unexpected session length")
                        rows = ts.decode(data, n)
                        pair.append(rows[-N:] if j == "1" else rows[:N])
                    out.append(pair)
            return np.stack(out)

        ny = read(fixed, [(("debrief_NY",), 27)], "12" if ny_pair else "1")
        if not ny_pair:
            ny = ny[:, 0]
        dev = read(changing, [(("-task_debrief",), 16), (("_no-debrief",), 26)], "12")
        test = read(fixed, [(("debrief_LS",), 17), (("no-debrief_LS",), 23)], "12")
        paced = read(slow, [((), 20)], "12")
    return ny, dev, test, paced


def planning(rows):
    """Learn P(left | each action) and V(state) from observed visits only.

    Six transition/reward step sizes. The other family replaces V by a
    zero-shrunk mean of observed rewards by state in a trailing trial window,
    using a cumulative Beta(1,1) transition estimate for each action.
    """
    if rows.ndim != 2 or rows.shape[1] != 3 or not np.isin(rows, [-1, 1]).all():
        raise ValueError("expected signed triples")
    widths = np.array(ts.r.WIDTHS)
    alpha = 2./(widths+2.)
    trans = np.full((2, len(widths)), .5)
    value = np.zeros_like(trans)
    left, visited = np.ones(2), np.full(2, 2.)
    mb = np.empty((len(rows), len(widths)))
    window = np.empty_like(mb)
    s, r = rows[:, 1:].T
    indicators = np.column_stack((s < 0, s > 0))
    counts = np.vstack((np.zeros(2), indicators.cumsum(0)))
    sums = np.vstack((np.zeros(2), (indicators*r[:, None]).cumsum(0)))
    for j, (a, state, reward) in enumerate(rows):
        mb[j] = (trans[1]-trans[0])*(value[1]-value[0])
        i = np.maximum(0, j-widths)
        means = (sums[j]-sums[i])/(1.+counts[j]-counts[i])
        mapping = left/visited
        window[j] = (mapping[1]-mapping[0])*(means[:, 1]-means[:, 0])
        k, h = int(a > 0), int(state > 0)
        trans[k] += alpha*(h-trans[k])
        value[h] += alpha*(reward-value[h])
        left[k] += h
        visited[k] += 1.
    return mb, window


def designs(rows, models=MODELS):
    basic = b.designs(rows)
    out = {k: basic[k] for k in models if k in basic}
    if set(models)-set(out):
        mb, sw = planning(rows)
        q = basic["Q"]
        for k, val in {"MB": mb, "state_window": sw,
                       "hybrid": (mb+q[:, 7:])/2.}.items():
            if k in models:
                out[k] = np.column_stack((q[:, :7], val))
    return out


def common_coefficients(ny):
    data = [designs(rows) for rows in ny]
    return {k: ts.r.ridge(np.stack([d[k] for d in data]), ny[..., 0],
                          np.zeros(data[0][k].shape[-1]), 3.) for k in MODELS}


def forecasts(x, y, priors):
    """H and E adjust the prior. R mixes in a recently calibrated expert.

    The full-prefix forecast is always available. A fresh recent readout is
    fitted at the boundary, centered on the common prior only. The mixture
    is a deliberate reweighting of observed trials, not independent evidence.
    """
    if (len(x) != N or priors.ndim not in (2, 3) or
            priors.shape[-2:] != (4, x.shape[-1])):
        raise ValueError("four priors per owner and a full target required")
    profiles = priors.reshape(-1, x.shape[-1])
    if not np.all(profiles[::4] == profiles[0]):
        raise ValueError("all owners must share the common prior")
    base = ts.forecast(x, y, profiles)
    mix = base.copy()
    for t in range(W, N, W):
        beta = ts.r.ridge(x[t-W:t], y[t-W:t], profiles[0], 5.)
        recent = expit(x[t:t+W] @ beta)
        mix[:, t:t+W] = .5*(base[:, t:t+W]+recent)
    shape = (*priors.shape[:-1], N)
    return np.concatenate((base.reshape(shape), mix.reshape(shape)), axis=-2)


def panel(priors, old, future, models=MODELS):
    if old.shape != future.shape or old.shape[1:] != (N, 3):
        raise ValueError("unpaired sessions")
    info = []
    data = {k: [] for k in models}
    for a, c in zip(old, future):
        info.append(b.information(a, c))
        h, x = designs(a, models), designs(c, models)
        for k in models:
            p = b.profiles(priors[k], h[k], a[:, 0])
            prob = forecasts(x[k], c[:, 0], p)
            data[k].append(b.protected(prob, c[:, 0]))
    return np.stack(info), {k: (np.array([v[0] for v in rows]),
                                np.stack([v[1] for v in rows])) for k, rows in data.items()}


def choose(pred, allowed=7):
    """Reconsider all permitted routes each time, no irreversible erasure."""
    if (pred.shape[-2:] != (B, 8) or not np.isfinite(pred).all()
            or allowed not in range(8)):
        raise ValueError("incomplete route values")
    valid = np.tile((MASKS & allowed) == MASKS, (B, 1))
    valid[0, 4:] = False
    return np.where(valid, pred-FEE, -np.inf).argmax(-1)


def policies(x, fitted):
    scores = b.predict(x, fitted, "n128")
    a = choose(scores)
    schedule = np.broadcast_to(fitted[1], a.shape)
    return scores, {"net": (a, b.METER), "clock": (schedule, 0.),
                    "noH": (choose(scores, 6), b.METER), "noE": (choose(scores, 5), b.METER),
                    "noR": (choose(scores, 3), b.METER),
                    "linear": (choose(b.predict(x, fitted, "linear")), b.METER),
                    "both": (np.full_like(a, 3), 0.), "common": (np.zeros_like(a), 0.)}


def gains(g, a, meter):
    raw = b.pick(g, a)
    if np.any(a[:, 0] & 4):
        raise ValueError("recent route unavailable at start")
    return raw-FEE[a]-meter


def activity(a):
    rows = {}
    for bit, name in zip(BITS, "HER"):
        active = (a & bit) != 0
        earlier = np.maximum.accumulate(active, axis=1)
        rows[name] = dict(used=int(active.sum()),
                          drops=int((active[:, :-1] & ~active[:, 1:]).sum()),
                          returns=int((earlier[:, :-1] & ~active[:, :-1] & active[:, 1:]).sum()))
    return rows


def human(sample, priors, fits):
    x, outputs = panel(priors, sample[:, 0], sample[:, 1])
    base, raw = outputs["linked"]
    scores, actions = policies(x, fits["linked"])
    a, meter = actions["net"]
    net = gains(raw, a, meter)
    incremental = net.mean(1)
    result = {}
    for k, (shared, g) in outputs.items():
        p = b.predict(x, fits[k], "n128")
        selected = choose(p)
        personal = gains(g, selected, b.METER).mean(1)
        diff = shared-personal-(base-incremental)
        result[k] = dict(common=float(shared.mean()), loss=float((shared-personal).mean()),
                         delta=b.contrast(diff, FAMILY), wins=int((diff > 0).sum()),
                         structure=float((shared-base).mean()),
                         routing=float((incremental-personal).mean()))
    rivals = {}
    for k, (arm, cost) in actions.items():
        gain = gains(raw, arm, cost).mean(1)
        rivals[k] = dict(net=float(gain.mean()), delta=b.contrast(incremental-gain, FAMILY))
    fixed = b.pick(raw, a)
    full_price = .001*((a & 3) != 0)+.00025*((a & 4) != 0)
    return dict(n=len(a), models=result, policies=rivals, routes=activity(a),
                masks=np.bincount(a.ravel(), minlength=8).tolist(),
                predicted=float(gains(scores, a, meter).mean()),
                realized=float(net.mean()), positive=int((incremental > 0).sum()),
                worst=float(incremental.min()), gross=float(fixed.mean()),
                full_price=float((fixed-full_price-meter).mean()),
                both_gross=float(raw[:, :, 3].mean()),
                phases=net.mean(0).tolist(),
                slope=[float(s[3]["n128"][1]) for s in fits["linked"][0]])


def probes(priors, fitted):
    """Same random draws across four interventions. No simulated refitting of the gate."""
    history, streams = b.synthetic(48, 291227)
    out = {}
    for name, stream in streams.items():
        x, y = panel(priors, history, stream, ("linked",))
        raw = y["linked"][1]
        scores, actions = policies(x, fitted)
        if name == "same":
            ref = scores
            observed = raw
        np.testing.assert_allclose(scores[:, :3], ref[:, :3], atol=1.e-11, rtol=0.)
        def marginals(v):
            # H added to E, E added to H, R added to H+E, after first evidence.
            return (v[:, 3:, 3]-v[:, 3:, 2], v[:, 3:, 3]-v[:, 3:, 1],
                    v[:, 3:, 7]-v[:, 3:, 3])
        val = {k: gains(raw, arm, fee).mean(1) for k, (arm, fee) in actions.items()}
        out[name] = dict(net=float(val["net"].mean()),
                         noR=b.contrast(val["net"]-val["noR"], 4),
                         clock=b.contrast(val["net"]-val["clock"], 4),
                         routes=activity(actions["net"][0]),
                         expected_change=[float(d.mean()) for d in marginals(scores-ref)],
                         observed_change=[float(d.mean()) for d in marginals(raw-observed)])
    return out


def study(raw, *, stress=False):
    ny, dev, test, paced = early(raw)
    prior = common_coefficients(ny)
    x, outputs = panel(prior, dev[:, 0], dev[:, 1])
    calibration = np.arange(len(dev)) % 4 == 3
    fits = {k: b.estimate(x, g, calibration, fee=FEE) for k, (_, g) in outputs.items()}
    out = dict(primary=human(test, prior, fits), slower=human(paced, prior, fits))
    if stress:
        out["stress"] = probes(prior, fits["linked"])
    return out


# Separate site-transfer experiment designed after the Lisbon replay.
ORDER = np.array([3, 0, 1, 2, 4, 5, 6, 7])


def confirms(x):
    """Two consecutive finished blocks must disagree along the SAME axis."""
    if x.ndim != 3 or x.shape[1:] != (B, 26) or not np.isfinite(x).all():
        raise ValueError("expected block summaries")
    # information() = time, start flag, archive, past, recent, absolute gap.
    gap = x[:, :, 14:20]-x[:, :, 2:8]
    a, c = gap[:, 1:-1], gap[:, 2:]
    disagree = ((a >= .4) & (c >= .4)) | ((a <= -.4) & (c <= -.4))
    flags = np.zeros(gap.shape[:2], int)
    flags[:, 2:] = disagree[:, :, :2].any(-1).astype(int)+2*disagree[:, :, 3]
    return flags


def paired_values(x, g, cal, z):
    """Regress each action's advantage relative to always opening H and E."""
    centered = g[..., ORDER]-g[..., 3:4]
    fit = b.estimate(x, centered, cal, fee=FEE[ORDER])
    return b.predict(z, fit, "n128")[..., np.argsort(ORDER)]


def responsive(x, paired):
    fl = confirms(x)
    if paired.shape != (*fl.shape, 8) or not np.isfinite(paired).all():
        raise ValueError("unmatched advantage scores")
    keep = 3-fl
    useful = b.pick(paired, keep+4)-b.pick(paired, keep) > FEE[4]
    meter = b.METER*(np.arange(B) >= 2)
    return {"confirmed": (keep+4*((fl != 0) & useful), meter),
            "banR": (keep, meter), "forceR": (keep+4*(fl != 0), meter),
            "relative": (choose(paired), b.METER),
            "expire": (np.broadcast_to([3, 3, 0, 0, 0, 0], keep.shape), 0.)}


def switches(g, a, fee):
    """Charge, replace the selected R bit only, or handle every H/E read at full price."""
    net = gains(g, a, fee).mean(1)
    no_r = gains(g, a & 3, fee).mean(1)
    full = net-.0005*np.mean(((a & 3) == 1) | ((a & 3) == 2), axis=1)
    return dict(net=float(net.mean()), full=float(full.mean()), matched_R=float((net-no_r).mean()),
                positive=int((net > 0).sum()), worst=float(net.min()), routes=activity(a))


def transfer(raw, *, stress=False):
    """NY session 2 is not a training label. Never train on NY for this direction."""
    test, dev, lisbon, _ = early(raw, ny_pair=True)
    prior = common_coefficients(lisbon[:, 0])
    x, train = panel(prior, dev[:, 0], dev[:, 1])
    cal = np.arange(len(dev)) % 4 == 3
    z, outcomes = panel(prior, test[:, 0], test[:, 1])
    net_losses = {}
    for k, (shared, observed) in outcomes.items():
        paired = paired_values(x, train[k][1], cal, z)
        a, m = responsive(z, paired)["confirmed"]
        net_losses[k] = shared-gains(observed, a, m).mean(1)
    fit = b.estimate(x, train["linked"][1], cal, fee=FEE)

    def score(z, observed):
        _, methods = policies(z, fit)
        paired = paired_values(x, train["linked"][1], cal, z)
        methods.update(responsive(z, paired))
        net = {k: gains(observed, a, m).mean(1) for k, (a, m) in methods.items()}
        stats = {k: switches(observed, a, m) for k, (a, m) in methods.items()
                 if k in ("net", "confirmed", "banR", "forceR", "expire", "both", "relative", "clock")}
        for k, r in stats.items():
            r["delta"] = b.contrast(net["confirmed"]-net[k], 9)
        return dict(flags=np.bincount(confirms(z).ravel(), minlength=4).tolist(),
                    policies=stats), methods["confirmed"][0], net["confirmed"]

    site, _, inc = score(z, outcomes["linked"][1])
    np.testing.assert_allclose(outcomes["linked"][0]-inc, net_losses["linked"], atol=1e-12)
    site["models"] = {k: {"loss": float(v.mean()),
                           "delta": b.contrast(v-net_losses["linked"], 9)}
                      for k, v in net_losses.items()}
    result = dict(n=len(test), transfer=site)
    if stress:
        history, streams = b.synthetic(64, 291229)
        sims = {}
        for k, stream in streams.items():
            sx, data = panel(prior, history, stream, ("linked",))
            row, actions, _ = score(sx, data["linked"][1])
            if k == "same":
                start = actions[:, :3].copy()
            np.testing.assert_array_equal(start, actions[:, :3])
            sims[k] = row
        result["stress"] = sims
    return result


def owner_test(sample, groups, prior, train_info, train_gain, cal, method):
    """Offline identity control. The owner's archive summary moves with the prior."""
    n = len(groups)
    if (sample.shape != (n, 2, N, 3) or method not in ("net", "confirmed") or
            any((groups == k).sum() < 2 for k in np.unique(groups))):
        raise ValueError("need non-singleton strata and aligned pairs")
    priors = np.stack([b.profiles(prior, b.designs(a)["linked"], a[:, 0])
                       for a in sample[:, 0]])
    fit = b.estimate(train_info, train_gain, cal, fee=FEE)
    matrices = {k: np.full((n, n), np.nan) for k in ("policy", "H", "E", "HE")}
    fixed_r = []
    for i, (_, rows) in enumerate(sample):
        donors = np.flatnonzero(groups == groups[i])
        x = np.stack([b.information(sample[j, 0], rows) for j in donors])
        y = rows[:, 0]
        p = forecasts(b.designs(rows)["linked"], y, priors[donors])
        g = np.stack([b.protected(row, y)[1] for row in p])
        # R alone does not use a donor. Swapping donors cannot change these scores.
        np.testing.assert_allclose(g[..., 4], np.repeat(g[:1, :, 4], len(donors), 0),
                                   rtol=0., atol=1.e-10)
        if method == "net":
            arm, fee = policies(x, fit)[1]["net"]
        else:
            v = paired_values(train_info, train_gain, cal, x)
            arm, fee = responsive(x, v)["confirmed"]
        gain = gains(g, arm, fee).mean(1)
        own = np.flatnonzero(donors == i).item()
        fixed_r.append(gain[own]-gains(g, arm & 3, fee)[own].mean())
        matrices["policy"][i, donors] = -gain
        for mask, name in enumerate(("H", "E", "HE"), 1):
            matrices[name][i, donors] = FEE[mask]-g[:, :, mask].mean(1)
    out = {}
    for k, m in matrices.items():
        stat = ts.pairing(m, groups)
        own = float(-m.diagonal().mean())
        out[k] = dict(own=own, other=own-stat["mean"], advantage=stat["mean"],
                      positive=stat["improved"], p=stat["p"], p12=min(1., 12*stat["p"]))
    return dict(n=n, pairs=int(np.isfinite(matrices["policy"]).sum()),
                fixed_R=float(np.mean(fixed_r)), comparison=out)


def identity(raw):
    """No pooling of the two site directions. No identity appears in the output."""
    ny, dev, fixed, paced = early(raw, ny_pair=True)
    cal = np.arange(len(dev)) % 4 == 3
    out = {}
    for source, targets in (
            (ny, [("primary", fixed, np.repeat([0, 1], [17, 23]), "net"),
                  ("slower", paced, np.zeros(20), "net")]),
            (fixed, [("transfer", ny, np.zeros(27), "confirmed")])):
        prior = common_coefficients(source[:, 0])
        x, y = panel(prior, dev[:, 0], dev[:, 1], ("linked",))
        for name, sample, groups, method in targets:
            out[name] = owner_test(sample, groups, prior["linked"], x,
                                   y["linked"][1], cal, method)
    return out


def expert_cells(x, y, p, priors, actions):
    """Cross the fit horizon and prior of the second half of the mixture.

    All readouts are frozen at the start of a block, even for full history.
    The first half of each forecast continues online. Rows never move across
    time, and no new actions are selected from these counterfactual scores.
    """
    if (p.shape != (4, N) or actions.shape != (B,) or actions[0] & 4
            or not np.isin(actions, MASKS).all()):
        raise ValueError("invalid locked decisions")
    chosen = p[(actions & 3).repeat(W), np.arange(N)]
    cells = np.tile(chosen, (4, 1))
    for j in np.flatnonzero(actions & 4):
        t = j*W
        arm = actions[j] & 3
        for cell, (start, center) in enumerate(((t-W, 0), (t-W, arm), (0, 0), (0, arm))):
            beta = ts.r.ridge(x[start:t], y[start:t], priors[center], 5.)
            cells[cell, t:t+W] = .5*(chosen[t:t+W]+expit(x[t:t+W] @ beta))
    # Row 0 is always the protected common reference, row 1 has no extra read.
    prob = np.vstack((p[0], chosen, cells))
    return b.protected(prob, y)[1][:, 1:]


def factorial(raw):
    """Exploratory matched-price analysis on the two Lisbon groups only."""
    ny, dev, fixed, paced = early(raw)
    prior = common_coefficients(ny)
    x, labels = panel(prior, dev[:, 0], dev[:, 1], ("linked",))
    fit = b.estimate(x, labels["linked"][1], np.arange(len(dev)) % 4 == 3, fee=FEE)
    out = {}
    for name, sample in (("primary", fixed), ("slower", paced)):
        z = np.stack([b.information(a, c) for a, c in sample])
        a, fee = policies(z, fit)[1]["net"]
        effects = []
        for (old, cur), arm in zip(sample, a):
            x0 = b.designs(old)["linked"]
            x1 = b.designs(cur)["linked"]
            ps = b.profiles(prior["linked"], x0, old[:, 0])
            y = cur[:, 0]
            p = forecasts(x1, y, ps)
            g = expert_cells(x1, y, p[:4], ps, arm)
            original = b.protected(p, y)[1]
            np.testing.assert_allclose(g[:, 1], b.pick(original, arm), rtol=0., atol=1e-12)
            np.testing.assert_allclose(g[:, 0], b.pick(original, arm & 3), rtol=0., atol=1e-12)
            prices = np.tile(FEE[arm, None]+fee, (1, 5))
            prices[:, 0] = FEE[arm & 3]+fee
            effects.append((g-prices).mean(0))
        none, sc, sp, fc, fp = np.stack(effects).T
        out[name] = dict(blocks=int(np.count_nonzero(a & 4)),
                         people=int(np.any(a & 4, axis=1).sum()),
                         means=[float(v.mean()) for v in (none, sc, sp, fc, fp)],
                         short_minus_full=b.contrast((sc+sp-fc-fp)/2, 8),
                         profile_minus_common=b.contrast((sp+fp-sc-fc)/2, 8),
                         interaction=b.contrast((sp-sc)-(fp-fc), 8),
                         short_profile_minus_none=b.contrast(sp-none, 8))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--stress", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--factorial", action="store_true", help="hold the access decisions fixed")
    mode.add_argument("--identity", action="store_true", help="all within-group archive pairings")
    mode.add_argument("--transfer", action="store_true", help="run the separate New York experiment")
    args = p.parse_args()
    if args.identity or args.factorial:
        if args.stress:
            p.error("archive and mixture controls only use human choices")
        control = identity if args.identity else factorial
        print(json.dumps(control(args.archive.read_bytes()), sort_keys=True, allow_nan=False))
        return
    experiment = transfer if args.transfer else study
    print(json.dumps(experiment(args.archive.read_bytes(), stress=args.stress),
                     sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
