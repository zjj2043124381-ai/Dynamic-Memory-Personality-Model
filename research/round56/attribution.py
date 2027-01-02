"""Post hoc attribution, never used in forecasts. Effects are predictive loss gaps."""
from collections import Counter

from dmpm import authority as m
from research.round54.evaluate import mean


def oracle(center, label, dose=m.STEP):
    """Minimum raw Brier within the entire dose interval, even with hindsight."""
    return max(0., abs(center-label)-dose)**2


def diagnose(rows, model, mode):
    count = Counter()
    people = []
    for _, events in rows:
        stage, never, early, uncapped, window = (
            list(m.run(events, model, a, mode, True))
            for a in ("staged", "never", "early", "uncapped", "window"))
        n = len(stage)
        record = Counter()
        for i, (x, y, z, u, w) in enumerate(zip(stage, never, early, uncapped, window, strict=True)):
            assert x.center == y.center == z.center == u.center
            c = x.center
            best = oracle(c, x.label)
            record["optimistic_minus_window"] += (best-w.raw)/n
            # Decompose exactly with the original 1/T person weights.
            segment = "first" if i == 0 else "next_seven" if i < 8 else "suffix"
            record[segment+"_minus_window"] += (x.raw+x.fee-w.raw)/n
            record["center_minus_window"] += ((c-x.label)**2-w.raw)/n
            record["residual_room"] += ((c-x.label)**2-best)/n
            d = (x.raw+x.fee)-(y.raw+y.fee)
            record["total"] += d/n
            key = "direct_veto" if x.reason == "veto" else "other_state"
            record[key] += d/n
            count["vetoed_with_never_move"] += int(x.reason == "veto" and bool(y.sign))
            count["vetoes_avoiding_loss"] += int(x.reason == "veto" and y.sign and d < -m.EPS)
            count["vetoes_missing_gain"] += int(x.reason == "veto" and y.sign and d > m.EPS)
            record["vs_early"] += ((x.raw+x.fee)-(z.raw+z.fee))/n
            record["vs_uncapped"] += ((x.raw+x.fee)-(u.raw+u.fee))/n
            record["first_vs_early" if i == 0 else "later_vs_early"] += (
                (x.raw+x.fee)-(z.raw+z.fee))/n
            count["moves_lost_with_cap"] += int(bool(u.sign) and not x.sign)
            count["lost_would_help"] += int(bool(u.sign) and not x.sign and u.raw+u.fee < x.raw+x.fee)
            count["moves_only_with_cap"] += int(bool(x.sign) and not u.sign)
            count["reserved_probes"] += int(x.reason == "reserved")
        if abs(record["total"]-record["direct_veto"]-record["other_state"]) > 1e-13:
            raise ValueError("veto decomposition")
        people.append((n,record))
    for _, record in people:
        for name in ("first", "next_seven", "suffix"):
            record[name+"_minus_window"] += 0.
    groups = {}
    for key, pred in [("all",lambda n:True), ("short",lambda n:n<9), ("long",lambda n:n>=9)]:
        part = [r for n,r in people if pred(n)]
        groups[key] = dict(people=len(part),
            optimistic_losers=sum(r["optimistic_minus_window"] > m.EPS for r in part),
            per_person={k:mean([r[k] for r in part]) for k in sorted(set().union(*part))})
    return dict(counts=dict(count), strata=groups)


def report(rows, model):
    return {mode: diagnose(rows, model, mode) for mode in m.MODES}
