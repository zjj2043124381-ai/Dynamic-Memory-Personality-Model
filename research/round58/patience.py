"""Post hoc R58 protection by withholding access to whole blocks.

The posterior and three-event memory keep updating on every observation.
Only a scheduled start can be suppressed. In particular, a failed lookup
does not consume the single *approved* block. No changes to the locked model.
"""
from statistics import fmean
from math import fsum

from dmpm import recoverable as m
from research.round54.evaluate import summaries
from research.round58.evaluate import audit


RULES = ("adaptive", "wait_eight", "one_block")


def replay(seq, model, rule, cache, menu):
    """Online one-based forecast index. Forecast 9 uses nine past observations."""
    if rule not in RULES:
        raise ValueError("unknown access rule")
    used = False
    balance = 0.
    branch, first_sign, start = "", 0, 0
    for n, (p, sign, gap, venue, outcome) in enumerate(
            m.history(seq, model["prior"], cache), 1):
        fee, move, gains = 0., 0., ()
        why = "cold"
        if n >= 3 and n % 3 == 0:
            branch = ""
            if (rule == "wait_eight" and n < 9) or (rule == "one_block" and used):
                why = "skipped"
            elif abs(gap) < .1:
                why = "weak"
            elif (j := m.afford(balance, p, sign, m.PROBE)) is None:
                why = "blocked"
            else:
                fee = m.PROBE
                prefix = f"{sign}/{j}/"
                key = prefix + m.cell(n, p, gap, venue)
                winner, gains = menu[key] if key in menu else menu[prefix+"pool"]
                why = "declined"
                if gains[0] > 0:
                    branch = why = winner
                    used, first_sign, start = True, sign, j
                    move = sign*m.DOSES[start]
        elif n >= 3:
            why = "idle"
            if branch in ("hold", "reselect"):
                direction = first_sign if branch == "hold" else sign
                j = m.afford(balance, p, direction, 0., start)
                if j is None:
                    why, branch = "stop", ""
                else:
                    move, why = direction*m.DOSES[j], "continue"
        if move:
            fee += m.MOVE
        q = p+move
        reserve = balance+max((q-y)**2-(p-y)**2 for y in (0, 1))+fee
        if not 0 <= q <= 1 or reserve > m.LIMIT+m.EPS:
            raise ValueError("invalid proposal or over-reservation")
        balance += (q-outcome)**2+fee-(p-outcome)**2
        if balance > reserve+m.EPS:
            raise ValueError("unreserved charge")
        yield m.Decision(q, p, outcome, fee, move, balance, reserve, why, gains)


def _score(path):
    n = len(path)
    if not n:
        raise ValueError("no forecasts")
    peak, reserve = audit(path)
    raw = fmean(x.raw for x in path)
    base = fmean((x.base-x.y)**2 for x in path)
    probes = sum(bool(x.gains) for x in path)
    moves = sum(bool(x.signed) for x in path)
    pf, mf = probes*m.PROBE/n, moves*m.MOVE/n
    excess = path[-1].balance/n
    if abs(raw-base+pf+mf-excess) > m.EPS:
        raise ValueError("unexplained fee")
    early = fsum(x.raw+x.fee-(x.base-x.y)**2 for x in path[:8])/n
    return dict(raw=raw, charged=raw+pf+mf, excess=excess, early=early, peak=peak,
                reserve=reserve, probe_price=pf, move_price=mf,
                probes=probes, moves=moves, paid_still=sum(x.reason=="declined" for x in path),
                blocks=sum(x.reason in m.BRANCHES for x in path),
                skipped=sum(x.reason=="skipped" for x in path))


def _summary(scores):
    n = len(scores)
    counts = {k:sum(s[k] for s in scores)
              for k in ("probes", "moves", "blocks", "skipped", "paid_still")}
    reached = sum(bool(s["moves"]) for s in scores)
    return dict(**counts, recipients=reached, coverage=reached/n,
                probe_only_people=sum(bool(s["probes"]) and not s["moves"] for s in scores),
                raw=fmean(s["raw"] for s in scores),
                charged=summaries([s["charged"] for s in scores]),
                vs_base=summaries([s["excess"] for s in scores]),
                harmed=sum(s["excess"] > m.EPS for s in scores),
                helped=sum(s["excess"] < -m.EPS for s in scores),
                peak=summaries([s["peak"] for s in scores]),
                max_reserved=max(s["reserve"] for s in scores))


def _pair(new, old):
    pairs = list(zip(new, old, strict=True))
    def delta(k):
        return fmean(a[k]-b[k] for a,b in pairs)
    gap = [a["excess"]-b["excess"] for a,b in pairs]
    raw, probe, move, early = map(delta, ("raw", "probe_price", "move_price", "early"))
    if abs(raw+probe+move-fmean(gap)) > m.EPS:
        raise ValueError("bad contrast")
    lost = [b for a,b in pairs if not a["moves"] and b["moves"]]
    # Group gaps use all people as denominator, including unchanged cases.
    parts = {k:0. for k in ("lost", "gained", "common", "neither")}
    for (a,b),g in zip(pairs,gap,strict=True):
        group = ("common" if b["moves"] else "gained") if a["moves"] else (
            "lost" if b["moves"] else "neither")
        parts[group] += g/len(gap)
    if abs(fsum(parts.values())-fmean(gap)) > m.EPS:
        raise ValueError("recipient attribution")
    # No moves does not guarantee no probe fee.
    return dict(
        gap=summaries(gap), raw=raw, probe=probe, move=move, coverage_terms=parts,
        first_eight=early, later=fmean(gap)-early,
        improved=sum(x < -m.EPS for x in gap), worsened=sum(x > m.EPS for x in gap),
        spared=sum(a["excess"] <= m.EPS < b["excess"] for a,b in pairs),
        newly_harmed=sum(b["excess"] <= m.EPS < a["excess"] for a,b in pairs),
        lost_recipients=len(lost), lost_previously_helped=sum(b["excess"] < -m.EPS for b in lost),
        lost_previously_harmed=sum(b["excess"] > m.EPS for b in lost),
        gained_recipients=sum(bool(a["moves"]) and not b["moves"] for a,b in pairs),
        common_recipients=sum(bool(a["moves"] and b["moves"]) for a,b in pairs),
        common_improved=sum(bool(a["moves"] and b["moves"]) and g < -m.EPS
                            for (a,b),g in zip(pairs,gap,strict=True)),
        common_worsened=sum(bool(a["moves"] and b["moves"]) and g > m.EPS
                            for (a,b),g in zip(pairs,gap,strict=True)))


def _panel(group):
    if not group:
        return None
    arms = {k:[s[k] for _,s in group] for k in RULES}
    out = dict(people=len(group), forecasts=sum(n for n,_ in group))
    for k,panel in arms.items():
        out[k] = _summary(panel)
        if k != "adaptive":
            d = _pair(panel, arms["adaptive"])
            if (out[k]["harmed"] != out["adaptive"]["harmed"]+d["newly_harmed"]-d["spared"]
                    or out[k]["recipients"] != d["common_recipients"]+d["gained_recipients"]
                    or out["adaptive"]["recipients"] != d["common_recipients"]+d["lost_recipients"]):
                raise ValueError("coverage or harm transition mismatch")
            out[k]["vs_adaptive"] = d
    return out


def report(rows, model):
    cache, menu = {}, m.compile_menu(model["table"])
    records = []
    for _,seq in rows:
        ref = list(m.corrections(seq, model, "adaptive", cache, menu))
        scores = {}
        for k in RULES:
            path = list(replay(seq, model, k, cache, menu))
            if k == "adaptive" and path != ref:
                raise ValueError("frozen policy drift")
            scores[k] = _score(path)
        records.append((len(ref), scores))
    if not records:
        raise ValueError("empty panel")
    return dict(status="PARTIAL", release="BLOCKED",
                scope="Post hoc replay on scored outcomes. Immediate feedback. No new billing, calibration or independent validation.",
                timing="Wait through forecast 8, resume at scheduled 9. One block permits prior refusals and all first admitted continuations.",
                units="Equal people, mean loss per forecast. Positive gap = worse. Peak and reserve cumulative vs base. Charges simulated.",
                decomposition="Raw + probe + move = first eight + later. Full personal denominator. Coverage terms sum over the whole cohort.",
                support="Recipients have at least one move. Short = 2 to 9 total appearances, long = 10 or more. Used only for reporting.",
                all=_panel(records), short=_panel([r for r in records if r[0] <= 8]),
                long=_panel([r for r in records if r[0] > 8]))
