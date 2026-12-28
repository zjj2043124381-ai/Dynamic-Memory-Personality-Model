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


def early(raw):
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

        ny = read(fixed, [(("debrief_NY",), 27)], "1")[:, 0]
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
    if len(x) != N or priors.shape != (4, x.shape[-1]):
        raise ValueError("four priors and a full target required")
    base = ts.forecast(x, y, priors)
    mix = base.copy()
    for t in range(W, N, W):
        beta = ts.r.ridge(x[t-W:t], y[t-W:t], priors[0], 5.)
        recent = expit(x[t:t+W] @ beta)
        mix[:, t:t+W] = .5*(base[:, t:t+W]+recent)
    return np.vstack((base, mix))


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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--stress", action="store_true")
    args = p.parse_args()
    print(json.dumps(study(args.archive.read_bytes(), stress=args.stress),
                     sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
