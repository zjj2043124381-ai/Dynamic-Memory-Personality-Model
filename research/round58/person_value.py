"""Post hoc R58 calibration reweighting. Only development histories supply labels.

Start with unit mass per qualifying calibration person spread over all their
eligible blocks. Restore unit average block weight within each local cell so
the frozen 60 pseudo-block shrinkage keeps its count scale. The directional
prior separately gives every person observed in that direction equal mass.
"""
from collections import Counter, defaultdict
from math import fsum

from dmpm import recoverable as m
from research.round58.patience import _pair, _score, _summary


def _targets(block, dose):
    """Fixed-dose shadows, including truncated blocks and one paid query."""
    for arm in m.BRANCHES:
        gain = -m.PROBE
        for t,(p,sign,_,_,y) in enumerate(block):
            if t and arm == "exit":
                break
            d = sign if arm == "reselect" else block[0][1]
            if not d:
                break
            gain += 2*d*dose*(y-p)-dose*dose-m.MOVE
        yield arm, gain


def calibration(cal, prior):
    cache = {}
    stats = defaultdict(lambda: [0,0.,0.,0.,0.])
    eligible = people = both = 0
    contributors = Counter()
    for _, seq in cal:
        trace = list(m.history(seq, prior, cache))
        indices = [i for i in range(2,len(trace),3)
                   if trace[i][1] and abs(trace[i][2]) >= .1]
        if not indices:
            continue
        people += 1
        eligible += len(indices)
        signs = Counter(trace[i][1] for i in indices)
        both += int(len(signs) == 2)
        contributors.update(signs.keys())
        for i in indices:
            p, sign, gap, home, _ = trace[i]
            c = m.cell(i+1,p,gap,home)
            weights = ((c, 1/len(indices)), ("pool", 1/signs[sign]))
            for j,dose in enumerate(m.DOSES):
                for arm, gain in _targets(trace[i:i+3], dose):
                    for group, weight in weights:
                        row = stats[sign,j,group,arm]
                        row[0] += 1
                        row[1] += weight
                        row[2] += weight*max(gain, 0.)
                        row[3] += weight*(gain < 0)
                        row[4] += weight*max(-gain, 0.)
    if not people or set(contributors) != {-1,1}:
        raise ValueError("both directional pools required")
    # The two mass checks are before cell rescaling and count one shadow once.
    mass = fsum(v[1] for (s,j,c,a),v in stats.items() if j == 0 and a == "exit" and c != "pool")
    if abs(mass-people) > 1e-8 or any(
            abs(stats[s,0,"pool","exit"][1]-n) > 1e-8 for s,n in contributors.items()):
        raise ValueError("person mass drift")
    table = {}
    for (s,j,c,a), row in stats.items():
        n, weight = row[:2]
        prior_row = stats[s,j,"pool",a]
        pos, err, mag = (v*n/weight+60*u/prior_row[1]
                         for v,u in zip(row[2:],prior_row[2:],strict=True))
        table.setdefault(f"{s}/{j}/{c}",{})[a] = [
            pos/(n+60), err/(n+60), mag/err if err else 0.]
    return table, dict(eligible_people=people, eligible_blocks=eligible,
                       up_people=contributors[1], down_people=contributors[-1],
                       both_directions=both)


def _panel(group):
    if not group:
        return None
    old, new = zip(*(r[1:] for r in group), strict=True)
    frozen, alternative = _summary(old), _summary(new)
    d = _pair(new, old)
    if (alternative["harmed"] != frozen["harmed"]+d["newly_harmed"]-d["spared"] or
            alternative["recipients"] != frozen["recipients"]+d["gained_recipients"]-d["lost_recipients"]):
        raise ValueError("unbalanced transition table")
    d["marginal_tail"] = alternative["charged"]["cvar05"]-frozen["charged"]["cvar05"]
    return dict(people=len(group), forecasts=sum(r[0] for r in group),
                adaptive=frozen, reweighted=alternative, vs_adaptive=d)


def report(rows, model, dev):
    cal = dev["cal"]
    if m.calibration(cal, model["prior"]) != model["table"]:
        raise ValueError("calibration rows do not reproduce frozen table")
    table, support = calibration(cal, model["prior"])
    original, weighted = [m.compile_menu(t) for t in (model["table"],table)]
    if original.keys() != weighted.keys():
        raise ValueError("different proposal support")
    keys = [k for k in original if not k.endswith("/pool")]
    support.update(cells=len(keys), changed_branch=sum(original[k][0] != weighted[k][0] for k in keys),
                   changed_admission=sum((original[k][1][0]>0) != (weighted[k][1][0]>0) for k in keys))
    alternative = dict(model, table=table)
    cache, records = {}, []
    for _,seq in rows:
        # No test length, future labels or school identity in the policy.
        a = list(m.corrections(seq, model, "adaptive", cache, original))
        b = list(m.corrections(seq, alternative, "adaptive", cache, weighted))
        records.append((len(a), _score(a), _score(b)))
    if not records:
        raise ValueError("empty evaluation panel")
    return dict(status="PARTIAL", release="BLOCKED",
                scope="Post hoc on scored outcomes. Frozen admission logic with a development-only alternative table. No new process bill or independent confirmation.",
                calibration="1/eligible blocks per person. Local weights rescaled to mean 1 per cell. Pool uses inverse within-direction count. Same 60 pseudo-blocks.",
                units="Equal people. Gap is reweighted minus frozen charged loss per forecast. Negative favors reweighting. Harm is relative to the slow base.",
                support=support, all=_panel(records),
                short=_panel([r for r in records if r[0] <= 8]),
                long=_panel([r for r in records if r[0] > 8]))
