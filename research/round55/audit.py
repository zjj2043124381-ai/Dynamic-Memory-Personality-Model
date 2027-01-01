"""Additional audit of coverage, repeated questions, fees and final length."""
from collections import Counter, defaultdict
from statistics import fmean

from dmpm import virtual_memory as m
from . import replay
from .reserve import spend


def strata(rows, model, delayed=False):
    parts = defaultdict(list)
    for _, events in rows:
        v = list(m.run(events, model, 'virtual', trace=True, delayed=delayed))
        n = len(v)
        band = '1' if n == 1 else '2-8' if n < 9 else '9-18' if n < 19 else '20_or_more_visits'
        raw, act = [], []
        touched, breached = 0, False
        for err, fee, p, y, (a, b, c, _, sign, _), _ in v:
            raw.append(err-(c-y)**2)
            act.append(err-(c-y)**2+abs(sign)*m.FEE)
            touched += int(bool(sign))
            breached |= m.risk(p, a, b, fee) > m.CAP + m.TOL
        item = (n, touched, fmean(raw), fmean(act), fmean(act)+m.PROBE, breached)
        parts[band].append(item)
        parts['all'].append(item)
    out = {}
    for name, entries in parts.items():
        out[name] = dict(people=len(entries), events=sum(t[0] for t in entries),
                         actions=sum(t[1] for t in entries), reached=sum(t[1] > 0 for t in entries),
                         any_breach=sum(t[5] for t in entries),
                         harmed_raw=sum(t[2] > m.TOL for t in entries),
                         harmed_action=sum(t[3] > m.TOL for t in entries),
                         harmed_net=sum(t[4] > m.TOL for t in entries),
                         improved_net=sum(t[4] < -m.TOL for t in entries),
                         delta=fmean(t[4] for t in entries))
    return out


def transition(rows, model, delayed=False):
    """Who crosses the center? Groups use original reach and are post hoc."""
    groups = {k: Counter() for k in ('original_acted', 'original_unmoved')}
    school = {}
    gaps, fees, common, actions, probes = [], [], [], [], []

    def label(x):
        return 'harm' if x > m.TOL else 'benefit' if x < -m.TOL else 'tie'

    for block, events in rows:
        old = list(spend(events, model, 'virtual', float('inf'), delayed))
        new = list(spend(events, model, 'screened', .008, delayed))
        before, after = [fmean(t[0] for t in z) for z in (old, new)]
        gap = after - before
        school.setdefault(block, []).append(gap)
        gaps.append(gap)
        probes.append(fmean(t[2] > 0 for t in new)-fmean(t[2] > 0 for t in old))
        actions.append(fmean(abs(t[1]) for t in new)-fmean(abs(t[1]) for t in old))
        fees.append(fmean(t[2] for t in new)-fmean(t[2] for t in old))
        if any(t[1] for t in old) and any(t[1] for t in new):
            common.append(gap)
        counts = groups['original_acted' if any(t[1] for t in old) else 'original_unmoved']
        counts[label(before)+'_to_'+label(after)] += 1
        counts['now_acted'] += int(any(t[1] for t in new))
        counts['lower'] += int(gap < -m.TOL)
        counts['higher'] += int(gap > m.TOL)
        counts['unchanged'] += int(abs(gap) <= m.TOL)
    return dict(groups=groups, person_delta=fmean(gaps),
                action_rate_delta=fmean(actions), probe_rate_delta=fmean(probes),
                fee_delta=fmean(fees), raw_delta=fmean(gaps)-fmean(fees),
                common_recipients=len(common), common_delta=fmean(common) if common else None,
                school_delta=fmean(fmean(d) for d in school.values()))


def report(root, rows, model):
    return dict(status='PARTIAL', release='BLOCKED', data=replay.aggregate(root),
                immediate_transition=transition(rows, model),
                delayed_transition=transition(rows, model, True),
                exposure=replay.exploratory(root, model),
                immediate=strata(rows, model), next_day=strata(rows, model, True))
