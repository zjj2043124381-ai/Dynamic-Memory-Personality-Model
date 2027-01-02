"""R58 diagnostic replay. Only aggregate, fixed-outcome comparisons.

Recovery of the nominal dose is not recovery of a positive account. A new
block may restart after an explicit exit or a failed continuation. No pending
feedback is observed here. The two pending charges below are synthetic only.
"""
from collections import Counter
from statistics import fmean

from dmpm import recoverable as m
from research.round54.evaluate import summaries


ARMS = ("adaptive", "full_only", "eager")


def counterexamples():
    """Illustrations in micro-Brier, using the locked charges and doses."""
    full, half = (round(x*1e6) for x in m.DOSES[:2])
    probe, move = round(m.PROBE*1e6), round(m.MOVE*1e6)
    fee = probe+move
    # Baseline .5. Two independently proposed starts with delayed feedback.
    def worst(d):
        return d+d*d/1e6+fee
    used = 5000
    hit = used-half+half*half/1e6+fee
    pending = dict(limit=m.LIMIT*1e6, used=used, full=worst(full),
                   half=worst(half), two_pending=used+2*worst(half),
                   after_hit=hit, full_after_hit=hit+worst(full),
                   full_after_hit_with_pending=hit+worst(half)+worst(full))
    # 20 of 100 moves gain 40 before prices. A filter must itself be paid.
    # If a,b are retained fractions of movers and nonmovers respectively,
    # net per person is 2*a - 4*b - filter price per person.
    gain = (40-fee)*20
    empty = dict(eager_net=(gain-80*probe)/100, skip_net=gain/100,
                 waive_net=gain/100, eager_queries=100, skip_queries=20,
                 waive_queries=100, perfect_filter_break_even=gain/100,
                 paired_probe_costs=[[probe, 0], [0, probe]])
    return dict(pending=pending, empty=empty)


def _audit(path):
    """Reprice each block and reconstruct balance using expanded Brier deltas."""
    if not path:
        raise ValueError("empty path")
    count = Counter(dict.fromkeys((
        "blocks", "starts", "weak", "weak_paid", "declined", "blocked", "paid_still",
        "valued", "no_probe", "small_entry", "inside_reduced", "inside_small_cap",
    ), 0))
    count["forecasts"] = len(path)
    balance = peak = reserved = 0.
    cap = None
    for i, x in enumerate(path):
        entry = i >= 2 and (i-2) % 3 == 0
        why, dose = x.reason, abs(x.signed)
        if entry:
            cap = dose
            if why not in (*m.BRANCHES, "blocked", "weak", "declined", "weak_paid"):
                raise ValueError("unrecognized start")
            count["blocks"] += 1
            count["starts" if dose else why] += 1
            count["no_probe"] += int(why in ("weak", "blocked"))
            count["paid_still"] += int(why in ("weak_paid", "declined"))
            count["valued"] += int(bool(x.gains))
            count["small_entry"] += int(0 < dose < m.DOSES[0])
        elif i < 2:
            if why != "cold":
                raise ValueError("cold start")
        elif why not in ("idle", "continue", "stop") or dose > cap:
            raise ValueError("invalid continuation")
        elif why == "continue":
            count["inside_reduced"] += int(dose < cap)
            count["inside_small_cap"] += int(cap < m.DOSES[0])
        is_move = why in (*m.BRANCHES, "continue")
        if is_move != bool(dose) or (dose and dose not in m.DOSES):
            raise ValueError("unexpected dose")
        probe = entry and why not in ("blocked", "weak")
        fee = m.PROBE*probe+m.MOVE*is_move
        count["moves"] += int(is_move)
        count["queries"] += int(probe)
        count["small_moves"] += int(0 < dose < m.DOSES[0])
        d = x.signed
        if abs(x.p-x.base-d) > m.EPS or abs(x.fee-fee) > m.EPS:
            raise ValueError("charge or forecast mismatch")
        risk = balance+d*d+fee+max(2*d*x.base, 2*d*(x.base-1))
        balance += 2*d*(x.base-x.y)+d*d+fee
        if (abs(x.reserve-risk) > m.EPS or abs(x.balance-balance) > m.EPS or
                balance > risk+m.EPS or risk > m.LIMIT+m.EPS):
            raise ValueError("account mismatch")
        peak, reserved = max(peak, balance), max(reserved, risk)
    if (count["blocks"] != count["no_probe"]+count["queries"] or
            count["queries"] != count["starts"]+count["paid_still"] or
            count["valued"] != count["starts"]+count["declined"]):
        raise ValueError("probe accounting")
    if count["small_moves"] != count["small_entry"] + sum(
            x.reason == "continue" and abs(x.signed) < m.DOSES[0] for x in path):
        raise ValueError("small dose mismatch")
    # First qualifying event per athlete per category. Categories can overlap.
    for name, match in (
        ("small", lambda x: 0 < abs(x.signed) < m.DOSES[0]),
        ("exit", lambda x: x.reason == "exit"),
        ("stop", lambda x: x.reason == "stop"),
        ("blocked", lambda x: x.reason == "blocked"),
    ):
        first = next((j for j,x in enumerate(path) if match(x)), None)
        count[name+"_people"] = int(first is not None)
        later = [] if first is None else path[first+1:]
        count[name+"_with_followup"] = int(bool(later))
        count[name+"_later_block"] = int(any((i-2)%3 == 0 for i in range(len(path)-len(later), len(path))))
        count[name+"_later_move"] = int(any(x.signed for x in later))
        if name == "small":
            full = next((x for x in later if abs(x.signed) == m.DOSES[0]), None)
            count["small_then_full"] = int(full is not None)
            # At the first actual full return, replace only the pre-action
            # balance by that just before the first small move. Keep the later
            # sign, anchor and charge. Feasibility check, not a policy replay.
            needed = False
            if full is not None:
                frozen = path[first-1].balance
                d = full.signed
                risk = frozen+full.fee+d*d+max(2*d*full.base, 2*d*(full.base-1))
                needed = risk > m.LIMIT+m.EPS
            count["full_return_needed_balance_change"] = int(needed)
            count["full_return_fit_earlier_balance"] = int(full is not None and not needed)
            count["small_then_full_entry"] = int(any(
                abs(x.signed) == m.DOSES[0] and x.reason in m.BRANCHES for x in later))
            count["full_return_end_in_debt"] = int(count["small_then_full"] and balance > m.EPS)
            count["small_in_debt"] = int(first is not None and path[first].balance > m.EPS)
            count["small_debt_cleared_at_end"] = int(
                count["small_in_debt"] and balance <= m.EPS)
    count["inside_small"] = count["small_moves"]-count["small_entry"]
    count["recipients"] = int(bool(count["moves"]))
    count["harmed"] = int(balance > m.EPS)
    return count, dict(raw=fmean(x.raw for x in path), fee=fmean(x.fee for x in path),
                       excess=balance/len(path), peak=peak, reserve=reserved)


def _pair(a, b):
    if len(a) != len(b) or any((x.y,x.base) != (y.y,y.base)
                              for x,y in zip(a,b,strict=True)):
        raise ValueError("not paired")
    raw = fmean(x.raw-y.raw for x,y in zip(a,b,strict=True))
    fees = fmean(x.fee-y.fee for x,y in zip(a,b,strict=True))
    gap = (a[-1].balance-b[-1].balance)/len(a)
    if abs(gap-raw-fees) > m.EPS:
        raise ValueError("attribution")
    changed = any(x.signed != y.signed for x,y in zip(a,b,strict=True))
    before, after = b[-1].balance > m.EPS, a[-1].balance > m.EPS
    recurring = any(x.signed for x in a) and any(x.signed for x in b)
    count = dict(spared=int(before and not after), newly_harmed=int(after and not before),
                 harmed_both=int(before and after), neither=int(not before and not after),
                 moves_changed=int(changed), common_recipients=int(recurring),
                 improved=int(gap < -m.EPS), worsened=int(gap > m.EPS),
                 fee_only=int(not changed and abs(fees) > m.EPS))
    # Rebate only the comparator's observed weak charges at the very end.
    # It cannot free room for any earlier move. This is not the adaptive policy.
    rebate = m.PROBE*sum(x.reason == "weak_paid" for x in b)/len(b)
    return count, dict(raw=raw, fee=fees, gap=gap, rebate=rebate)


def _panel(group):
    result = dict(people=len(group))
    for name in group[0]:
        counts, scores = zip(*(person[name] for person in group), strict=True)
        total = Counter()
        for c in counts:
            total.update(c)
        summary = {k:[s[k] for s in scores] for k in scores[0]}
        out = dict(counts=dict(total), raw=fmean(summary["raw"]), fee=fmean(summary["fee"]))
        if name in ARMS:
            loss = [s["raw"]+s["fee"] for s in scores]
            out.update(charged=summaries(loss), excess=summaries(summary["excess"]),
                       peak=summaries(summary["peak"]), max_reserved=max(summary["reserve"]))
        else:
            ref = name.removeprefix("vs_")
            if (total["spared"]+total["newly_harmed"]+total["harmed_both"]+
                    total["neither"] != len(group) or
                    result[ref]["counts"]["harmed"]-total["spared"]+total["newly_harmed"]
                    != result["adaptive"]["counts"]["harmed"]):
                raise ValueError("harm transfers")
            out["gap"] = summaries(summary["gap"])
            if ref == "eager":
                out["terminal_rebate"] = fmean(summary["rebate"])
                out["gap_after_rebate"] = out["gap"]["mean"]+out["terminal_rebate"]
            out["marginal_tail_delta"] = (result["adaptive"]["charged"]["cvar05"]
                                          -result[ref]["charged"]["cvar05"])
        result[name] = out
    return result


def report(rows, model):
    menu, cache = m.compile_menu(model["table"]), {}
    all_people, short = [], []
    for _, seq in rows:
        paths = {arm:list(m.corrections(seq, model, arm, cache, menu)) for arm in ARMS}
        record = {arm:_audit(paths[arm]) for arm in ARMS}
        for ref in ARMS[1:]:
            record["vs_"+ref] = _pair(paths["adaptive"], paths[ref])
        all_people.append(record)
        if 2 <= len(seq) <= 9:
            short.append(record)
    if not all_people:
        raise ValueError("empty panel")
    return dict(status="PARTIAL", release="BLOCKED",
                scope="Fixed outcomes, prompt settlement only. No empirical delayed feedback, causal or process-cost test.",
                units="Equal people, per-forecast Brier. Gap = adaptive minus comparator. Peak and reserve are cumulative vs base.",
                recovery="Small = below .003. Full = later .003 in either direction. Not repayment. Exit is selected, stop is forced.",
                counts="Entry = block start. Inside reduced = below entry dose. Paid still includes weak paid without valuation. Follow-up can be idle.",
                feasibility="First full return at balance preceding first small move. Later direction, forecast and fee held fixed.",
                rebate="Ex post waiver of weak_paid probes only, no reallocation. Not a runtime saving.",
                bounds_micro=counterexamples(), all=_panel(all_people),
                short=_panel(short) if short else None)
