"""School-cross-fitted binary correction values. Development only. PARTIAL / BLOCKED.

Each Query is constructed from the current anonymous key and the history.
The price is a hypothetical Brier charge, not a computer meter.
"""
from hashlib import sha256
from math import isfinite
from typing import NamedTuple

import numpy as np

from research.round78 import gate

SYSTEMS = ("CHL", "FIN", "JPN")
FEE = .00003
BUDGET = .008
DOSE = .002
ARMS = ("same", "half", "full", "logit", "bias", "calibrate", "own", "direct",
        "always", "error", "net", "joint", "unprotected", "protected", "hybrid")
ALIASES = ("same", "half", "full", "logit")
PRICED = ARMS[8:]


class Query(NamedTuple):
    school: tuple
    pupil: tuple
    key: tuple
    known: bool
    q: float
    t: float
    logit: float
    local: tuple
    extra: tuple


class Bank(NamedTuple):
    queries: tuple
    labels: np.ndarray
    unit: np.ndarray
    folds: np.ndarray
    ends: np.ndarray


def fold(system, school):
    """Countries have separate school namespaces. Group affiliation is audit-only."""
    h = sha256(f"r87|{system}|{school}".encode()).digest()
    return int.from_bytes(h[:8], "big") % 5


def inputs(history, keys, heads, aliases):
    """No ID, future count, future key or answer in any probability input."""
    base, logistic = heads
    state = gate.State(gate.partition(history), base)
    for raw in keys:
        s = gate.old._subject(raw)
        key = tuple(raw)
        q = state.initial(s)[0]
        t = state.additional(s) if state.mass[1-s] else q
        p = next(gate.forecasts([None, None, None, history, [(raw, None)]], logistic))
        bucket = state.data[s].get(key, ())
        n = len(bucket)
        residual = sum(int(e[1])-q for e in bucket)/(4+n)
        own = (1., s, q-.5, s*(q-.5), state.mass[s]/(4+state.mass[s]),
               (q-.5)**2, n/(4+n), residual, int(key in aliases))
        inc = (t-q, p-q, state.mass[1-s]/(4+state.mass[1-s]), s*(t-q), s*(p-q))
        yield key, key in aliases, q, t, p, own, inc


def prepare(panels, models):
    """Anonymous R66 projected packets. Membership labels supplied after feature creation."""
    heads = (models["same"]["base"], gate.compile_model(models, "logit"))
    aliases = {tuple(k) for k, _ in models["known"]["offsets"]}
    seen = set()
    queries, labels, folds, ends, weights = [], [], [], [], []
    for system, packet in sorted(panels.items()):
        for school, code, _, history, targets in gate.old.m._packet(packet, False)["rows"]:
            subject = (system, code)
            if subject in seen or not targets:
                raise ValueError("duplicate pupil or empty evaluation")
            seen.add(subject)
            values = inputs(history, (e[0] for e in targets), heads, aliases)
            for row in values:
                queries.append(Query((system, school), subject, *row))
            labels.extend(gate.old.m._binary(e[1]) for e in targets)
            weights.extend([1./len(targets)]*len(targets))
            folds.extend([fold(system, school)]*len(targets))
            ends.append(len(queries))
    if not ends:
        raise ValueError("empty panel")
    return Bank(tuple(queries), np.array(labels, float), np.array(weights),
                np.array(folds), np.array(ends))


def design(queries, keys):
    """Training vocabulary only. An unsupported alias cannot receive a new intercept."""
    index = {tuple(k): i for i, k in enumerate(keys)}
    x = np.zeros((len(queries), 9+len(keys)+5))
    for i, r in enumerate(queries):
        x[i, :9] = r.local
        x[i, -5:] = r.extra
        if r.key in index:
            x[i, 9+index[r.key]] = 1.
    return x


def _solve(x, target, unit, penalty=2.):
    a = x.T*unit
    reg = np.eye(x.shape[1])*penalty
    reg[0, 0] = .01
    return np.linalg.solve(a@x+reg, a@target)


def _origin(x, q, beta):
    return np.clip(q+x[:, :-5]@beta, .01, .99)


def _features(x, b, displacement):
    direction = np.sign(displacement)
    # d near zero is neutral for numerical stability. No in-sample scoring labels.
    magnitude = np.minimum(abs(displacement), .15)
    signed = direction*magnitude
    block = np.column_stack((x, b-.5, signed, magnitude))
    return np.column_stack((block, direction[:, None]*block)), signed


def fit(bank, keep=(0, 1, 2, 3, 4)):
    """Train one outer-fold policy. Predecessor calibration is itself cross-fitted."""
    take = np.isin(bank.folds, keep)
    idx = np.flatnonzero(take)
    folds = bank.folds[idx]
    if len(set(folds)) != len(keep) or len(keep) < 2:
        raise ValueError("missing or insufficient development folds")
    items = [bank.queries[j] for j in idx]
    keys = sorted({r.key for r in items})
    x = design(items, keys)
    q = np.array([r.q for r in items])
    t = np.array([r.t for r in items])
    y, w = bank.labels[idx], bank.unit[idx]
    own = x[:, :-5]
    b = np.empty(len(q))
    for group in keep:
        train = folds != group
        coeff = _solve(own[train], (y-q)[train], w[train])
        b[~train] = _origin(x[~train], q[~train], coeff)
    z, d = _features(x, b, np.clip(t-q, .01-b, .99-b))
    use = abs(d) > 1.e-10
    if not np.any(use):
        raise ValueError("no cross-subject proposal")
    z, d, b = z[use], d[use], b[use]
    r = y[use]-b
    # Gain and harm are actual Brier mass at the offered dose. Scale by the
    # dose for stable generalization across different action sizes.
    change = d*(2*r-d)
    good, bad = np.maximum(change, 0)/abs(d), np.maximum(-change, 0)/abs(d)
    error = (change < 0).astype(float)
    value = _solve(z, np.column_stack((good, bad, error)), w[use], 4.)
    return dict(version="r87-v1", keys=[list(k) for k in keys],
                training=dict(pupils=len({r.pupil for r in items}),
                              schools=len({r.school for r in items}), events=len(q),
                              opportunity=int(use.sum()), mass=float(w.sum())),
                bias=float(np.average(y-q, weights=w)),
                calibrate=_solve(x[:, :4], y-q, w).tolist(),
                own=_solve(own, y-q, w).tolist(),
                direct=_solve(x, y-q, w).tolist(), value=value.tolist())


def allocate(origin, direction, edge, ends):
    """Immutable nonrefundable debit at both possible answers. No test feedback."""
    n = len(origin)
    step = np.zeros(n)
    entered = (edge > FEE) & (abs(direction) > 1.e-10)
    consumed = np.zeros(n)
    start = 0
    for stop in ends:
        credit = BUDGET
        for j in range(start, stop):
            if not entered[j]:
                continue
            offer = DOSE if direction[j] > 0 else -DOSE
            b = origin[j]
            cost = max(2*b*offer, 2*(b-1)*offer)+offer**2+FEE
            if cost <= credit:
                step[j] = offer
                consumed[j] = cost
                credit -= cost
        start = stop
    return step, consumed


def serve(items, ends, model):
    """A vectorized batch of independent per-prefix decisions. No instrument labels."""
    if (model.get("version") != "r87-v1" or len(ends) == 0 or ends[-1] != len(items)
            or min(np.diff(np.r_[0, ends])) <= 0):
        raise ValueError("bad episode segmentation")
    q = np.array([r.q for r in items])
    t = np.array([r.t for r in items])
    x = design(items, model["keys"])
    b = _origin(x, q, model["own"])
    direct = np.clip(q+x@model["direct"], .01, .99)
    z, d = _features(x, b, np.clip(t-q, .01-b, .99-b))
    ok = abs(d) > 1.e-10
    good, bad, error = np.maximum(0, z@model["value"]).T
    error = np.minimum(1., error)
    gain = np.where(ok, good-bad+abs(d), 0.)
    sign = np.sign(d)
    fixed = DOSE*sign*ok
    # Compare a fixed dose to the expected gain per dose reconstructed from
    # the full offer. Include a linear fee and the exact quadratic correction.
    margin = DOSE*(gain-DOSE)
    shift = np.where(ok, sign*np.clip(gain/2., 0., abs(d)), 0.)
    shift = np.where(abs(shift)*(gain-abs(shift)) > FEE, shift, 0.)
    step, reserve = allocate(b, d, margin, ends)
    # Second account is relative to direct calibration. The offer can be
    # on either side of it. The two protections do not compound.
    proposal = b+shift-direct
    alt, account = allocate(direct, proposal, DOSE*(2*abs(proposal)-DOSE), ends)
    predictions = dict(same=q, half=(q+t)/2, full=t, logit=np.array([r.logit for r in items]),
                       bias=np.clip(q+model["bias"], .01, .99),
                       calibrate=np.clip(q+x[:, :4]@model["calibrate"], .01, .99),
                       own=b, direct=direct, always=b+fixed,
                       error=b+fixed*(error < .5), net=b+fixed*(margin > FEE),
                       joint=b+shift, unprotected=b+fixed*(sign*(direct-b)*2*DOSE-DOSE**2 > FEE),
                       protected=b+step, hybrid=direct+alt)
    if any(not np.all(np.isfinite(p) & (p > 0) & (p < 1)) for p in predictions.values()):
        raise ValueError("invalid probability")
    details = dict(reserve=reserve, direction=d, error=error, gain=gain,
                   net_margin=margin, good=good, bad=bad, direct_reserve=account)
    return predictions, details


def binary_witness(q, move, prob):
    if (not all(isfinite(x) for x in (q, move, prob))
            or not 0 <= q <= 1 or not 0 <= prob <= 1 or not 0 <= q+move <= 1 or move == 0):
        raise ValueError("inadmissible witness")
    gain = move*(2*(prob-q)-move)-FEE
    threshold = q+.5*move+FEE/(2*move)
    return dict(error=1-prob if move > 0 else prob, threshold=threshold, expected=gain)
