"""Post hoc R57 anchor replacement on already scored learners.

Use the frozen logistic predictions and no window-relative value estimates.
Only the development calibration split supplies new value labels. Preserve
the original direction, shrinkage, horizon, fees and admission logic. The
account is now relative to logit, so it provides no guarantee against W.
"""
from collections import Counter, defaultdict
from statistics import fmean

from dmpm import forward_memory as m

ARMS = ("forward", "immediate", "always_up", "logit")


def _prefixes(events, model):
    """Consume each yielded history immediately, before its update."""
    state = m.State(model["mu"])
    anchors = m.run(events, model, "logit", trace=True)
    for _, k, y in events:
        if state.n:
            yield state, k, next(anchors), state.source(k)
        state.update(k, y)


def calibrate(cal, model):
    """Rebuild current and three-slot moments using the locked calibration rule."""
    sums = defaultdict(lambda: [[0, 0., 0, 0.] for _ in range(2)])
    for _, events in cal:
        history, targets = [], []
        for state, k, event, source in _prefixes(events, model):
            a = event.p
            if not m.STEP <= a <= 1-m.STEP:
                raise ValueError("shadow would leave probability domain")
            if state.n >= 3 and source != a:
                targets.append((len(history), m.key(state, k, a, source), m.direction(source, a)))
            history.append((a, event.y))
        for j, cell, sign in targets:
            for h, gain in enumerate(m.shadow(history, j, sign)):
                for key in (cell, "dir" + str(sign)):
                    row = sums[key][h]
                    row[0] += 1
                    row[1] += max(0., gain)
                    row[2] += int(gain < 0)
                    row[3] += max(0., -gain)
    if not {"dir1", "dir-1"} <= sums.keys():
        raise ValueError("two-sided calibration required")
    table = {}
    for key, rows in sums.items():
        pool = sums[key if key.startswith("dir") else ("dir1" if int(key) >= 1000 else "dir-1")]
        table[key] = []
        for row, pooled in zip(rows, pool, strict=True):
            n, pos, errors, damage = (x + 40*y/pooled[0] for x, y in zip(row, pooled))
            table[key].append((pos/n, errors/n, damage/errors if errors else 0.))
    return table


def paths(events, model, table):
    """Run all controls over one shared history with separate balances."""
    balances = dict.fromkeys(ARMS, 0.)
    output = {a: [] for a in ARMS}
    for state, k, event, source in _prefixes(events, model):
        anchor = event.p
        output["logit"].append(event)
        for arm in ARMS[:-1]:
            before = balances[arm]
            d, fee, why, sign, moments = m.gate(
                state, k, anchor, source, len(state.latest), before, {"table": table}, arm)
            p = anchor + d*m.STEP
            reserve = before + m.risk(p, anchor, anchor, fee)
            raw = (p-event.y)**2
            balances[arm] += raw + fee - event.raw
            if not (0 <= p <= 1 and max(reserve, balances[arm]) <= m.LIMIT + m.EPS):
                raise ValueError("reanchored prefix violation")
            output[arm].append(m.Event(raw, fee, p, anchor, event.y, d, why, reserve,
                                       balances[arm], sign, moments))
    return output


def report(rows, model, dev):
    table = calibrate(dev["cal"], model)
    panels = {"all": None, "short": 8}
    stats = {name: {a: Counter() for a in ARMS} for name in panels}
    for _, events in rows:
        if len(events) < 2:
            raise ValueError("empty forecast sequence")
        result = paths(events, model, table)
        for name, end in panels.items():
            reference = fmean(e.raw for e in result["logit"][:end])
            for arm, history in result.items():
                xs = history[:end]
                raw = fmean(e.raw for e in xs)
                fee = fmean(e.fee for e in xs)
                gain = reference - fmean(e.raw + e.fee for e in xs)
                up, down = (sum(e.action == d for e in xs) for d in (1, -1))
                out = stats[name][arm]
                out.update(people=1, forecasts=len(xs), raw_gain=reference-raw,
                           gain=gain, fee=fee, harmed=int(gain < -m.EPS),
                           helped=int(gain > m.EPS), reached=int(up + down > 0),
                           raw_harmed=int(raw-reference > m.EPS),
                           probe_only=int(up + down == 0 and fee > 0.),
                           fee_flip=int(raw-reference <= m.EPS and gain < -m.EPS),
                           recipient_harmed=int(up + down > 0 and gain < -m.EPS),
                           up=up, down=down, up_people=int(up > 0), down_people=int(down > 0),
                           both_people=int(min(up, down) > 0), probes=sum(e.fee > 0 for e in xs))
                out["peak"] = max(out["peak"], max(e.balance for e in xs))
                out["max_reserved"] = max(out["max_reserved"], max(e.reserve for e in xs))
    for panel in stats.values():
        for out in panel.values():
            if not out["people"]:
                raise ValueError("empty panel")
            for field in ("raw_gain", "gain", "fee"):
                out[field] /= out["people"]
    return dict(scope="Post hoc on R57. No new test set, confidence pass or process meter.",
                unit="Mean within learner, then across learners. Gain = logit minus charged Brier.",
                risk="Maximum cumulative excess and reservation vs logit only. Prompt feedback.",
                calibration_people=len(dev["cal"]), panels=stats,
                status="PARTIAL", release="BLOCKED")
