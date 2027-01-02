"""Independent, aggregate-only R61 risk accounting on aligned forecast paths.

Loss differences include both arms' fees. A positive gap is a worse result.
Prefix balances are sums. Distributional risks use each person's mean gap.
"""
from math import fsum, isfinite
from statistics import fmean


CAP = .008
POSITIVE_CAP = .0035
TOL = 1e-12
EPS = 1e-14
BASE, STOP, LOGIT, WINDOW, ADAPTIVE = range(5)
NAMES = ("base", "first_stop", "logit", "window", "adaptive")


def _tail(values):
    """Mean of the largest 5% by exact fractional pupil mass, including ties."""
    ranked = sorted(values, reverse=True)
    k, remainder = divmod(len(ranked), 20)
    return (20*fsum(ranked[:k]) + remainder*ranked[k])/len(ranked)


def _risk(gaps):
    harmed = sum(d > EPS for d in gaps)
    helped = sum(d < -EPS for d in gaps)
    return dict(gap=fmean(gaps), harmed=harmed, harm_rate=harmed/len(gaps),
                helped=helped, tied=len(gaps)-harmed-helped,
                paired_cvar05=_tail(gaps), maximum=max(gaps))


def _account():
    return dict(signed=0., positive=0., peak=0., positive_reserve=0., signed_reserve=0.)


def _settle(account, outcomes, y):
    worst = max(outcomes)
    account["signed_reserve"] = max(account["signed_reserve"], account["signed"]+worst)
    account["positive_reserve"] = max(account["positive_reserve"],
                                      account["positive"]+max(0., worst))
    account["signed"] += outcomes[y]
    account["positive"] += max(0., outcomes[y])
    account["peak"] = max(account["peak"], account["signed"])


def _person(path):
    ledgers = [_account(), _account()]
    totals = [[] for _ in NAMES]
    breached = [[False, False] for _ in range(3)]
    moved, n = False, 0
    for n, step in enumerate(path, 1):
        b, f, logit, window, a, y, ff, fa = step
        ps = b, f, logit, window, a
        if (not all(0 <= x <= 1 for x in ps) or y not in (0, 1)
                or not all(isfinite(x) and x >= 0 for x in (ff, fa))):
            raise ValueError("invalid forecast, label or fee")
        y = int(y)
        if n == 1:
            if a != f or ff != fa:
                raise ValueError("unmatched initial action")
            moved = f != b
        elif f != b or ff != 0:
            raise ValueError("first-stop comparator moved again")
        if not moved and (a != b or fa != 0):
            raise ValueError("unselected path intervened")
        fees = 0., ff, 0., 0., fa
        losses = [[(p-z)**2+fee for p, fee in zip(ps, fees, strict=True)] for z in (0, 1)]
        for j, account in enumerate(ledgers):
            _settle(account, [row[ADAPTIVE]-row[j] for row in losses], y)
        for j, loss in enumerate(losses[y]):
            totals[j].append(loss)
        for flags, arm in zip(breached, (BASE, STOP, ADAPTIVE), strict=True):
            for j, ref in enumerate((LOGIT, WINDOW)):
                flags[j] |= fsum(totals[arm])-fsum(totals[ref]) > CAP+TOL
    if not n:
        raise ValueError("empty pupil trajectory")
    return n, moved, [fsum(xs)/n for xs in totals], ledgers, breached


def _prefix(rows, ref):
    accounts = [r[3][ref] for r in rows]
    fields = ("peak", "positive", "signed_reserve", "positive_reserve")
    return dict(tight_breaches={k: sum(a[k] > POSITIVE_CAP+TOL for a in accounts)
                                for k in ("positive", "positive_reserve")},
                maxima={k: max(a[k] for a in accounts) for k in fields},
                breaches={k: sum(a[k] > CAP+TOL for a in accounts) for k in fields})


def _absolute(rows, j):
    # Compare ever-breach flags per participant. Never sum prefix crossings.
    b, f, a = ([any(r[4][i]) if j is None else r[4][i][j] for r in rows] for i in range(3))

    def compare(before):
        return dict(original=sum(before),
                    retained=sum(x and y for x, y in zip(before, a, strict=True)),
                    new=sum(not x and y for x, y in zip(before, a, strict=True)),
                    prevented=sum(x and not y for x, y in zip(before, a, strict=True)))
    return dict(adaptive=sum(a), vs_base=compare(b), vs_first_stop=compare(f))


def _panel(rows):
    if not rows:
        return dict(people=0, forecasts=0, both_improve=False, protection=False)
    metrics = {}
    for arm, ref in ((ADAPTIVE, BASE), (STOP, BASE), (ADAPTIVE, STOP),
                     (ADAPTIVE, LOGIT), (ADAPTIVE, WINDOW)):
        gaps = [totals[arm]-totals[ref] for _, _, totals, _, _ in rows]
        metrics[NAMES[arm]+"_minus_"+NAMES[ref]] = _risk(gaps)
    a, f = metrics["adaptive_minus_base"], metrics["first_stop_minus_base"]
    both = a["harmed"] < f["harmed"] and a["paired_cvar05"] < f["paired_cvar05"]-EPS
    return dict(people=len(rows), forecasts=sum(r[0] for r in rows),
                reached=sum(r[1] for r in rows), risks=metrics,
                both_improve=both, protection=both and a["maximum"] <= f["maximum"],
                incremental={NAMES[k]: _prefix(rows, k) for k in (BASE, STOP)},
                absolute=dict(logit=_absolute(rows, 0), window=_absolute(rows, 1),
                              either=_absolute(rows, None)))


def audit(paths):
    """Consume one iterable per pupil. Steps are (base, first_stop, logit,
    window, adaptive, y, fee_first, fee_adaptive). No rows or IDs are emitted.
    """
    rows = [_person(path) for path in paths]
    if not rows:
        raise ValueError("empty audit")
    short = [r for r in rows if r[0] <= 2]
    panels = dict(all=_panel(rows), short=_panel(short))
    for prefix, group in (("", rows), ("short_", short)):
        for label, flag in (("moved", True), ("unmoved", False)):
            panels[prefix+label] = _panel([r for r in group if r[1] == flag])
    return dict(status="PARTIAL", release="BLOCKED", cap=CAP, positive_cap=POSITIVE_CAP,
                protection=panels["all"]["protection"] and panels["moved"]["protection"],
                units="Fee-inclusive Brier. Person-mean paired gaps. Cumulative prefix caps.",
                criterion="Strictly lower harm incidence and paired upper 5% mean excess "
                          "versus the common base than first stop, no larger maximum, "
                          "among all and among recipients. Other gates still apply.",
                panels=panels)
