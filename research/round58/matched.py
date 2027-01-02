"""Post hoc, matched R58 branch replays on frozen adaptive admissions.

Each branch inherits the adaptive account at entry. Counterfactual balances
never cross a block boundary. Only the selected path is a full policy replay.
"""
from collections import Counter
from statistics import fmean

from dmpm import recoverable as m


OPTIONS = m.BRANCHES + ("chosen", "oracle")


def _fork(seq, actual, i, branch):
    """Score a single accepted block without looking past its current action."""
    first = actual[i]
    initial = 1 if first.signed > 0 else -1
    level = m.DOSES.index(abs(first.signed))
    before = actual[i-1].balance
    balance = before
    stopped = branch == "exit"
    check = first.reason == branch
    moves = retreats = 0
    peak = before
    for j in range(i, min(len(actual), i+3)):
        ref = actual[j]
        base = ref.base
        delta, fee, why = 0., 0., "idle"
        if j == i:
            delta, fee, why = first.signed, m.PROBE + m.MOVE, branch
        elif not stopped:
            # Forecast index j targets observation j+1. Prefix ends at j.
            recent = sum(y for _, y in seq[j-2:j+1])/3
            sign = initial if branch == "hold" else int(recent > base)-int(recent < base)
            for dose in m.DOSES[level:]:
                margin = max((base + sign*dose - v)**2 - (base-v)**2 for v in (0, 1))
                if sign and balance + margin + m.MOVE <= m.LIMIT + m.EPS:
                    delta, fee, why = sign*dose, m.MOVE, "continue"
                    retreats += dose < m.DOSES[level]
                    break
            else:
                why, stopped = "stop", True
        p = base + delta
        cap = balance + max((p-v)**2 - (base-v)**2 for v in (0, 1)) + fee
        y = seq[j+1][1]
        balance += (p-y)**2 + fee - (base-y)**2
        moves += int(bool(delta))
        peak = max(peak, cap)
        if not 0 <= p <= 1 or cap > m.LIMIT + m.EPS or balance > cap + m.EPS:
            raise ValueError("invalid matched reservation")
        if check or j == i:
            if (p, y, delta, fee, cap, balance) != (
                    ref.p, ref.y, ref.signed, ref.fee, ref.reserve, ref.balance):
                raise ValueError("mismatched action or account")
            if check and why != ref.reason:
                raise ValueError("mismatched branch state")
    return dict(gain=before-balance, moves=moves, retreats=retreats, max_reserve=peak)


def _blocks(seq, model, cache, menu):
    actual = list(m.corrections(seq, model, "adaptive", cache, menu))
    blocks = []
    for i in range(2, len(actual), 3):
        first = actual[i]
        if first.reason not in m.BRANCHES:
            continue
        if not first.signed or first.gains[0] <= 0 or first.reason != m.BRANCHES[
                first.gains.index(max(first.gains))]:
            raise ValueError("unexpected adaptive entry")
        trials = {}
        for b, pred in zip(m.BRANCHES, first.gains, strict=True):
            trials[b] = dict(_fork(seq, actual, i, b), estimated=pred)
        trials["chosen"] = trials[first.reason]
        best = max(m.BRANCHES, key=lambda key: trials[key]["gain"])
        trials["oracle"] = trials[best]
        blocks.append((min(3, len(actual)-i), first.reason, trials))
    return blocks


def _panel(group):
    matched = [blocks for n, blocks in group if blocks]
    flat = [block for person in matched for block in person]
    people = len(group)
    base = dict(people=people, recipients=len(matched), blocks=len(flat),
                slots=sum(length for length, _, _ in flat),
                lengths=dict(Counter(str(n) for n, _, _ in flat)),
                chosen=dict(Counter(branch for _, branch, _ in flat)))
    if not flat:
        return dict(**base, branches={})
    branches = {}
    for arm in OPTIONS:
        xs = [trial[arm] for _, _, trial in flat]
        by_person = [fmean(t[arm]["gain"] for _, _, t in blocks) for blocks in matched]
        versus_exit = [fmean(t[arm]["gain"]-t["exit"]["gain"] for _, _, t in blocks)
                       for blocks in matched]
        contribution = fmean(sum(t[arm]["gain"]-t["exit"]["gain"] for _, _, t in blocks)/n
                             for n, blocks in group)
        deltas = [t[arm]["gain"] - t["exit"]["gain"] for _, _, t in flat]
        out = dict(
            gain_per_block=fmean(x["gain"] for x in xs),
            harmed_blocks=sum(x["gain"] < -m.EPS for x in xs),
            gain_per_recipient_block=fmean(by_person),
            harmed_people=sum(x < -m.EPS for x in by_person),
            helped_people=sum(x > m.EPS for x in by_person),
            moves=sum(x["moves"] for x in xs),
            retreats=sum(x["retreats"] for x in xs),
            max_reserve=max(x["max_reserve"] for x in xs),
            vs_exit=dict(gain_per_block=fmean(deltas),
                         gain_per_recipient_block=fmean(versus_exit),
                         gain_per_panel_forecast=contribution,
                         harmed_people=sum(x < -m.EPS for x in versus_exit),
                         helped_people=sum(x > m.EPS for x in versus_exit)))
        if arm != "oracle":
            out["estimated_per_block"] = fmean(x["estimated"] for x in xs)
            out["estimated_vs_exit"] = fmean(t[arm]["estimated"]-t["exit"]["estimated"]
                                             for _, _, t in flat)
        branches[arm] = out
    return dict(**base, branches=branches)


def report(rows, model):
    menu, cache = m.compile_menu(model["table"]), {}
    data = [(len(s)-1, _blocks(s, model, cache, menu)) for _, s in rows]
    if not data or any(n < 1 for n, _ in data):
        raise ValueError("empty prediction history")
    return dict(
        status="PARTIAL", release="BLOCKED",
        scope="Conditional on adaptive admissions. No carryover of forked balances or claims about deployment.",
        unit="Charged Brier saved vs base, total per accepted block. One probe; no declined queries.",
        estimates="Calibration estimates unconstrained fixed-dose shadows. Realized branches recheck the account.",
        people="Recipient summaries average their own blocks first. Harm is negative gain. Paired harm uses exit.",
        panel_forecast="Matched gains vs exit divided by each person's full forecast count, then person mean including zeros.",
        oracle="Best realized feasible branch per block after seeing outcomes. No entry changes.",
        lengths="Observed prediction slots in block including slots after early exit. Short = 2-9 qualifying dates.",
        all=_panel(data), short=_panel([(n, b) for n, b in data if n <= 8]),
        truncated=_panel([(n, [x for x in blocks if x[0] < 3]) for n, blocks in data]),
        complete=_panel([(n, [x for x in blocks if x[0] == 3]) for n, blocks in data]))
