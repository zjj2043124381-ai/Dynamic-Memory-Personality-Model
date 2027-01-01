"""R49 fixed-path, label-free certificates. No fitting or target outcomes."""
from collections import Counter
from math import fsum
from statistics import fmean

from dmpm.dual_envelope import dual, excess, minimax


TAU = .01
TOL = 1e-12
GRID = tuple(j/20 for j in range(21))
OTHERS = ("equal", "step90")
REQUIRED = ("selective", "global", *OTHERS)


def _tail(values):
    """Mean of the largest 5% by account, splitting the last mass."""
    order = sorted(values, reverse=True)
    k, j = divmod(len(order), 20)
    return (20*fsum(order[:k])+j*order[k])/len(order)


def _rows(columns):
    try:
        sources = [iter(v) for v in columns]
    except TypeError as exc:
        raise ValueError("nested account/day/target sequences required") from exc
    return zip(*sources, strict=True)


def certify(traces):
    """Consume aligned probability paths. Include only scored days/accounts.

    A separate worst binary assignment attains the selective bound for each
    account, since no target outcome may affect the forecasts or the clock.
    For two baselines and one shared alpha, minimize the weighted excesses on
    each item. Average by day and account, then take CVaR. Its monotonicity
    and convexity bound the larger worst-label CVaR from below. Maximize over
    alpha only AFTER this aggregation, separately for each baseline pair.
    """
    if any(k not in traces for k in REQUIRED):
        raise ValueError("missing probability path")
    accounts = []
    grids = {k: [[] for _ in GRID] for k in OTHERS}
    empty, affected, boundary, peak = (Counter() for _ in range(4))
    max_item = 0.
    targets = days = above = 0
    for history in _rows([traces[k] for k in REQUIRED]):
        daily = []
        partial = {k: [0.]*len(GRID) for k in OTHERS}
        hit = set()
        for columns in _rows(history):
            # A topic may recur. Collapse identical forecasts but preserve all
            # multiplicities and the denominator of the original target day.
            try:
                groups = Counter(_rows(columns))
            except TypeError as exc:
                raise ValueError("scalar forecasts required") from exc
            n = sum(groups.values())
            if not n:
                raise ValueError("empty target day")
            days += 1
            targets += n
            parts = []
            for (p, b, equal, step), count in groups.items():
                v = excess(p, b)
                parts.append(v*count)
                max_item = max(max_item, v)
                if v > TAU+TOL:
                    above += count
                for key, c in zip(OTHERS, (equal, step), strict=True):
                    _, floor = minimax(b, c)
                    peak[key] = max(peak[key], floor)
                    if floor > TAU+TOL:
                        empty[key] += count
                        hit.add(key)
                    elif abs(floor-TAU) <= TOL:
                        boundary[key] += count
                    if b != c:
                        acc = partial[key]
                        for j, alpha in enumerate(GRID):
                            acc[j] += dual(b, c, alpha)*(count/n)
            daily.append(fsum(parts)/n)
        if not daily:
            raise ValueError("empty scored account")
        accounts.append(fmean(daily))
        affected.update(hit)
        for key in OTHERS:
            for col, value in zip(grids[key], partial[key], strict=True):
                col.append(value/len(daily))
    if not accounts:
        raise ValueError("no scored accounts")

    comparisons = {}
    for key in OTHERS:
        bounds = [_tail(v) for v in grids[key]]
        best = max(bounds)
        comparisons[key] = dict(
            empty_targets=empty[key], accounts_with_empty=affected[key],
            near_limit_targets=boundary[key], max_item_minimax=peak[key],
            max_lower_bound=best, alpha=GRID[bounds.index(best)],
            universal_guarantee_excluded=best > TAU+TOL)
    return dict(
        status="PARTIAL", release="BLOCKED", labels_used=False,
        scope="Fixed paths independent of withheld binary labels. Item mean per day, "
              "day mean per account, upper 5% paired account tail. No observed harm claim.",
        dual_scope="Minimum possible larger worst-label paired tail versus each baseline "
                   "pair is at least max_lower_bound. Each baseline can have different "
                   "worst labels. A bound below the limit does not establish feasibility.",
        accounts=len(accounts), days=days, targets=targets, limit=TAU, tolerance=TOL,
        alpha_global_grid=list(GRID),
        selective_vs_global=dict(max_target=max_item, targets_over_limit=above,
                                 max_account=max(accounts),
                                 accounts_over_limit=sum(v > TAU+TOL for v in accounts),
                                 paired_cvar95=_tail(accounts)),
        global_vs=comparisons)
