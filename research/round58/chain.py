"""Deliberately invalid concatenation of R58 matched branches, for diagnosis.

Each matched fork is safe from its actual adaptive opening balance. Translating
that block to a different balance while keeping the same decisions is *not*
a valid online policy. The chosen branch is the identity check.
"""
from dmpm import recoverable as m
from .matched import _fork

OPTIONS = m.BRANCHES + ("chosen",)


def _person(seq, model, cache, menu):
    path = list(m.corrections(seq, model, "adaptive", cache, menu))
    if not path or any(x.signed or x.fee for x in path[:2]):
        raise ValueError("invalid cold prefix")
    balance = dict.fromkeys(OPTIONS, 0.)
    local, shifted, ends = balance.copy(), balance.copy(), balance.copy()
    for i in range(2, len(path), 3):
        before, first = path[i-1].balance, path[i]
        last = path[min(i+2, len(path)-1)].balance
        if first.reason in m.BRANCHES:
            forks = {a: _fork(seq, path, i, a) for a in m.BRANCHES}
            forks["chosen"] = forks[first.reason]
        else:
            # Preserve the observed query fee of a decline. A rejected
            # pre-screen is free. Neither permits later moves in this block.
            if first.reason not in ("weak", "blocked", "declined"):
                raise ValueError("unknown entry")
            forks = dict.fromkeys(OPTIONS, dict(gain=-first.fee,
                                               max_reserve=before+first.fee))
        for arm, trial in forks.items():
            bound = trial["max_reserve"]
            if bound > m.LIMIT + m.EPS or before-trial["gain"] > bound+m.EPS:
                raise ValueError("unsafe local block")
            local[arm] = max(local[arm], bound)
            # A fixed sequence of booked losses translates every prefix
            # by the same constant. Do not refit, resize or re-admit here.
            shifted[arm] = max(shifted[arm], balance[arm]+(bound-before))
            balance[arm] -= trial["gain"]
            ends[arm] = max(ends[arm], balance[arm])
        if abs(balance["chosen"]-last) > m.EPS or shifted["chosen"] > m.LIMIT+m.EPS:
            raise ValueError("chosen path mismatch")
    return {a: (local[a], shifted[a], ends[a]) for a in OPTIONS}


def _panel(group):
    if not group:
        return None
    arms = {}
    for arm in OPTIONS:
        local, shifted, ends = zip(*(r[arm] for r in group), strict=True)
        arms[arm] = dict(
            reserve_breaches=sum(x > m.LIMIT+m.EPS for x in shifted),
            end_breaches=sum(x > m.LIMIT+m.EPS for x in ends),
            max_matched_reserve=max(local), max_chained_reserve=max(shifted),
            max_block_end=max(ends))
    return dict(people=len(group), branches=arms)


def report(rows, model):
    """Aggregate by person. A person with no eligible block has zero breaches."""
    menu, cache = m.compile_menu(model["table"]), {}
    people, short = [], []
    for _, seq in rows:
        row = _person(seq, model, cache, menu)
        people.append(row)
        if len(seq) <= 9:
            short.append(row)
    if not people:
        raise ValueError("empty panel")
    return dict(
        status="PARTIAL", release="BLOCKED", limit=m.LIMIT,
        scope="Post hoc invalid stitching only. Frozen adaptive admissions, fees and doses. No rechecking of inherited risk.",
        counts="People ever over limit including fees vs slow base. All people, or 2-9 appearances. Counts overlap between arms.",
        reserve="Maximum pre-outcome bound within blocks. Matched uses the actual opening, chained uses the alternative opening.",
        end="Settled at any block end, including truncated blocks. Not maximum within-block settled loss or final-season debt.",
        chosen="Identity replay of the adaptive decisions. Other arms are counterexamples, not executable policy scores.",
        all=_panel(people), short=_panel(short))
