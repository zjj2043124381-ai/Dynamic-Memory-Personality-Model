"""R48 descriptive headroom under the locked two-label Brier constraint.

Gain is reference loss minus switch loss. The ceilings vary only sealed
target labels, keeping topics, released context and the fitted model fixed.
They are sharp algebraic maxima, not attainable gains or sampling bounds.
"""
from collections import Counter
from math import fsum
from statistics import fmean

from dmpm.safe_strength import State, offer


def _mix_gain(base, cross, square):
    # Minimize loss(hold + t * (exit-hold)) - loss(switch) for 0 <= t <= 1.
    if square == 0:
        return 0.
    t = min(1., max(0., cross/square))
    return fsum((base, -2*t*cross, t*t*square))


def _account(history, fit):
    state, days = State(), []
    active = set()
    steps = 0
    for targets, context in history:
        if targets:
            rows = []
            for k, y in targets:
                i, a, strong, _ = state.components(k, fit)
                h = offer("hold48", state, k, fit)
                e = offer("exit48", state, k, fit)
                p = e if strong else h
                m = offer("person48", state, k, fit)
                full = offer("full_signal", state, k, fit)
                if p != i:
                    active.add(strong)
                # Switch is an endpoint. The same favorable label beats
                # every comparator inside [min(h,e), max(h,e)], including
                # any *single* mixture t shared by all days of this account.
                star = int(p == max(h, e))
                d, delta = e-h, p-m
                ceiling = 2*delta*(star-m)-delta*delta
                v = state.w*(1-state.w)*(a-i)**2
                if abs(ceiling-(2*abs(delta)-v)) > 1e-12:
                    raise ValueError("endpoint identity failed")
                rows.append((
                    p != i, p != i and strong, h != e,
                    (i-y)**2, (p-y)**2, (full-y)**2, (m-y)**2,
                    2*delta*(y-m), delta*delta, ceiling,
                    (h-p)*(h+p-2*star), d*(star-h), d*d,
                    (h-p)*(h+p-2*y), d*(y-h)))
            steps += len(rows)
            days.append(tuple(map(fmean, zip(*rows, strict=True))))
        state.update(context, fit)
    if not days:
        raise ValueError("no scored day")
    (used, strong_used, movable, prior, switch, full, person, linear,
     quadratic, ceiling, base, cross, square, observed, actual_cross) = (
        map(fmean, zip(*days, strict=True)))
    mix = max(0., _mix_gain(base, cross, square))
    actual = _mix_gain(observed, actual_cross, square)
    gain = person-switch
    if (abs(linear-quadratic-gain) > 1e-12 or gain > ceiling+1e-12
            or actual > mix+1e-12):
        raise ValueError("opportunity accounting failed")
    kind = ("both" if len(active) == 2 else "exit_only" if True in active
            else "hold_only" if active else "silent")
    return kind, len(days), steps, switch-prior, full-prior, dict(
        active=used, active_exit=strong_used, active_hold=used-strong_used,
        distinct_endpoints=movable, person48_ceiling=max(0., ceiling),
        person48_gain=gain, linear=linear, quadratic=quadratic,
        constant_mix_ceiling=mix, constant_mix_gain=actual)


def _paired(rows):
    table = Counter()
    for switch, full in rows:
        s, f = switch > 1e-14, full > 1e-14
        table["both" if s and f else "switch_only" if s else
              "full_signal_only" if f else "neither"] += 1
        table["full_signal_helped"] += full < -1e-14
    return dict(accounts=len(rows), switch_only=table["switch_only"],
                full_signal_only=table["full_signal_only"], both=table["both"],
                neither=table["neither"], full_signal_helped=table["full_signal_helped"])


def audit(histories, fit):
    """Consume each account once. Give equal weight to accounts, then days,
    then questions within days. Only aggregated summaries leave the audit.

    Activity groups are accounts. Rates inside 'means' are day-weighted.
    'constant_mix_gain' uses the best hindsight hold/exit mixture per
    account. That oracle is a diagnostic, never a deployable prediction.
    The silent comparison is paired and descriptive, not causal.
    """
    counts = Counter()
    scores, pairs = [], {"active": [], "silent": []}
    days = steps = 0
    for history in histories:
        kind, nd, nt, switch, full, means = _account(history, fit)
        days += nd
        steps += nt
        scores.append(means)
        counts[kind] += 1
        pairs["silent" if kind == "silent" else "active"].append((switch, full))
    n = len(scores)
    if not n:
        raise ValueError("no accounts")
    counts["one"] = counts["exit_only"] + counts["hold_only"]
    activity = {name: dict(accounts=counts[name], fraction=counts[name]/n)
                for name in ("both", "one", "hold_only", "exit_only", "silent")}
    paired = {k: _paired(v) for k, v in pairs.items()}
    paired["all"] = _paired(pairs["silent"] + pairs["active"])
    saved = paired["all"]["full_signal_only"]
    silent = paired["silent"]["full_signal_only"]
    return dict(status="PARTIAL", release="BLOCKED", accounts=n, days=days,
                targets=steps, activity=activity, paired_harm_vs_prior=paired,
                avoided_while_silent=silent,
                fraction_of_avoided_while_silent=silent/saved if saved else None,
                means={k: fmean(row[k] for row in scores) for k in scores[0]})
