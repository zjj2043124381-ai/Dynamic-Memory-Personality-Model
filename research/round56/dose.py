"""Exploratory R56 replay on already scored rows, prompt feedback only.

Keep the frozen policy intact. One control drops its reserved-but-unaffordable
probe. A second allows smaller movements against both anchors and the account.
All gates use the original calibration cells. Rescaling their mean is algebraic,
not a recalibration of error frequency or severity after dose selection.
"""
from collections import Counter
from math import fsum, sqrt
from statistics import fmean
from typing import NamedTuple

from dmpm import authority as a
from dmpm import virtual_memory as v


class Trial(NamedTuple):
    center: float
    raw: float
    fee: float
    dose: float
    reason: str
    charged_bound: float
    excess: float


def ceiling(c, low, high, sign, remaining):
    """Largest step from the minimax center along sign, capped at the old dose."""
    if sign not in (-1, 1) or not 0 <= low <= c <= high <= 1:
        raise ValueError("invalid anchors or direction")
    x, edge = (c, low) if sign > 0 else (1-c, 1-high)
    cost = a.PROBE + a.FEE
    square = min(x*x + remaining - cost, edge*edge + a.LIMIT - cost)
    if square <= x*x:
        return 0.
    d = min(a.STEP, 1-x, sqrt(square)-x)
    # Both raw-anchor inequalities must hold, including for a degenerate pair.
    if v.risk(c+sign*d, low, high, cost) > a.LIMIT+a.EPS:
        return 0.
    return d


def revalue(value, d, mass=1.):
    """A weighted sum of same-direction virtual gains, each net of movement fee."""
    if not 0 <= d <= a.STEP or not 0 <= mass <= 1:
        raise ValueError("invalid dose or EMA mass")
    return d/a.STEP * (value + (a.STEP**2+a.FEE)*mass) - (d*d+a.FEE)*mass


def _scaled(shadow, account, prior, low, high, c):
    remaining = account.limit-account.balance-account.pending
    offers = []
    for j, sign in enumerate(v.SIGNS):
        d = ceiling(c, low, high, sign, remaining)
        if d <= a.EPS:
            continue
        help_mass, prob, severity = prior[j]
        offers.append((revalue(help_mass-prob*severity, d), j, d))
    if not offers:
        return 0., "no_room", False
    value, j, d = max(offers)
    if value <= a.PROBE:
        return 0., "prior", True
    if shadow.n >= 2:
        fast = revalue(shadow.fast[j], d, 1-.45**shadow.n)
        slow = revalue(shadow.slow[j], d, 1-.91**shadow.n)
        if .35*fast + .65*slow <= 0:
            return 0., "veto", True
    return v.SIGNS[j]*d, "direct" if shadow.n < 2 else "confirmed", True


def replay(events, model, policy):
    if policy not in ("staged", "skip_reserved", "scaled"):
        raise ValueError("unknown policy")
    account, shadow, h = a.Account(), v.Shadow(), v.History()
    frozen = iter(a.run(events, model, "staged", trace=True)) if policy == "staged" else None
    cumulative = 0.
    for t, (time, sub, y) in enumerate(events):
        if time != t or sub != 0 or y not in (0, 1):
            raise ValueError("invalid event")
        if t:
            one, two, *_ = v.heads(h.features(t, sub), model)
            low, high = sorted((one, two))
            c, _ = v.minimax(low, high)
            table = model["table"]
            prior = table.get(v.cell(h, sub, c), table["all"])
            if frozen is not None:
                ref = next(frozen)
                dose, reason, probe = ref.sign*a.STEP, ref.reason, bool(ref.fee)
                if ref.center != c:
                    raise ValueError("center drift")
            elif policy == "skip_reserved":
                s, reason, probe, _, _ = a.choose("staged", shadow, account, prior, one, two, c)
                dose = s*a.STEP
                if reason == "reserved":
                    probe = False
            else:
                dose, reason, probe = _scaled(shadow, account, prior, low, high, c)
            fee = a.PROBE*probe + a.FEE*bool(dose)
            pred = c + dose
            # Rebuild both bounds from the two possible outcomes before settlement.
            anchor = max((pred-b)**2 - min((low-b)**2, (high-b)**2) + fee for b in (0, 1))
            booked = max((pred-b)**2 - (c-b)**2 + fee for b in (0, 1))
            if not 0 <= pred <= 1 or (dose and anchor > a.LIMIT+a.EPS):
                raise ValueError("action outside raw-anchor limit")
            if cumulative + booked > a.LIMIT+a.EPS:
                raise ValueError("pre-settlement limit")
            raw = (pred-y)**2
            excess = raw - (c-y)**2 + fee
            cumulative += excess
            if probe:
                account.book(t, c, pred, fee)
                account.settle(t, y)
                shadow.mature(c, y)
            if cumulative > a.LIMIT+a.EPS or abs(cumulative-account.balance) > a.EPS:
                raise ValueError("realized limit")
            yield Trial((c-y)**2, raw, fee, dose, reason, anchor, excess)
        h.observe(time, sub, y)


def _summary(panel):
    flat = [x for xs in panel for x in xs]
    values = [fmean(x.excess for x in xs) for xs in panel]
    people = sum(any(x.dose for x in xs) for xs in panel)
    peak = 0.
    for xs in panel:
        prefix = 0.
        for x in xs:
            prefix += x.excess
            peak = max(peak, prefix)
    return dict(recipients=people, reasons=dict(Counter(x.reason for x in flat)),
                probes=sum(x.fee > 0 for x in flat), moves=sum(x.dose != 0 for x in flat),
                reduced=sum(0 < abs(x.dose) < a.STEP-a.EPS for x in flat),
                volume=fsum(abs(x.dose) for x in flat),
                mean_charged=fmean(fmean(x.raw+x.fee for x in xs) for xs in panel),
                net_vs_center=fmean(values), harmed_vs_center=sum(vv > a.EPS for vv in values),
                peak_prefix=peak, max_person_mean_excess=max(values),
                fallback_violations=sum(not x.dose and x.charged_bound > a.LIMIT+a.EPS
                                        for x in flat))


def _paired(candidate, ref):
    def difference(x, y):
        if x.center != y.center:
            raise ValueError("unpaired center")
        return (x.raw-y.raw, a.PROBE*(bool(x.fee)-bool(y.fee)),
                a.FEE*(bool(x.dose)-bool(y.dose)))
    rows, both = [], []
    for xs, ys in zip(candidate, ref, strict=True):
        changes = [difference(x, y) for x, y in zip(xs, ys, strict=True)]
        raw, probe, move = [fmean(col) for col in zip(*changes)]
        row = raw, probe, move, raw+probe+move
        rows.append(row)
        if any(x.dose for x in xs) and any(y.dose for y in ys):
            both.append(row)

    def extract(data):
        if not data:
            return {"people": 0}
        raw, probe, movement, net = [fmean(col) for col in zip(*data)]
        return dict(people=len(data), raw=raw, probe=probe, movement=movement, net=net,
                    improved=sum(row[-1] < -a.EPS for row in data),
                    harmed=sum(row[-1] > a.EPS for row in data))
    return {"all": extract(rows), "common": extract(both)}


def _timing(scaled, staged, target):
    """Partition the policy gap by matched event and frozen reason, not by arm totals."""
    changes = ("same", "added", "removed", "reversed", "shrunk", "enlarged")
    buckets = {}
    for xs, ys in zip(scaled, staged, strict=True):
        weight = 1 / (len(xs) * len(scaled))
        for x, y in zip(xs, ys, strict=True):
            if x.center != y.center:
                raise ValueError("unpaired timing")
            if x.dose == y.dose:
                kind = "same"  # This includes unchanged abstentions with different fees.
            elif not y.dose:
                kind = "added"
            elif not x.dose:
                kind = "removed"
            elif x.dose*y.dose < 0:
                kind = "reversed"
            else:
                kind = "shrunk" if abs(x.dose) < abs(y.dose) else "enlarged"
            raw, fee = x.raw-y.raw, x.fee-y.fee
            buckets.setdefault((kind, y.reason), []).append((weight*raw, weight*fee))

    def summarize(parts):
        raw, fee = (fsum(z[i] for z in parts) for i in (0, 1))
        return dict(events=len(parts), raw=raw, fee=fee, net=raw+fee)

    grouped = {}
    for kind in changes:
        entries = {reason: rows for (k, reason), rows in buckets.items() if k == kind}
        parts = [row for rows in entries.values() for row in rows]
        grouped[kind] = dict(**summarize(parts),
                             by_staged_reason={key:summarize(val) for key,val in entries.items()})
    for field in ("raw", "fee", "net"):
        expected = target["probe"]+target["movement"] if field == "fee" else target[field]
        if abs(fsum(r[field] for r in grouped.values()) - expected) > a.EPS:
            raise ValueError("unreconciled timing contribution")
    return grouped


def report(rows, model):
    panels = {k: [list(replay(xs, model, k)) for _, xs in rows]
              for k in ("staged", "skip_reserved", "scaled")}
    contrasts = {k+"-"+ref: _paired(panels[k], panels[ref]) for k, ref in (
        ("skip_reserved", "staged"), ("scaled", "staged"), ("scaled", "skip_reserved"))}
    return dict(scope="post hoc, prompt, reused labels, no recalibration or metered cost",
                signs="candidate minus reference, Brier per person after within-person mean",
                policies={k: _summary(vv) for k, vv in panels.items()},
                contrasts=contrasts,
                scaled_minus_staged=_timing(panels["scaled"], panels["staged"],
                                            contrasts["scaled-staged"]["all"]))
