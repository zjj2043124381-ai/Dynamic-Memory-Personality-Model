"""Aggregate only after averaging each person's own observed prefix forecasts."""
from collections import Counter, defaultdict
from math import fsum
from statistics import fmean

from dmpm import virtual_memory as m
from research.round49.risk import assess
from research.round54.evaluate import summaries, contrast, mean


def simulate(rows, model, *, delayed=False):
    arms = [k for k in m.ARMS+m.ABLATIONS if not (delayed and k == 'dynamic_q')]
    for school, events in rows:
        yield school, {k: list(m.run(events, model, k, trace=True, delayed=delayed)) for k in arms}


def subset(panel, start=0):
    """Do not reset memory at the reporting cut. Skip only empty suffixes."""
    for s, r in panel:
        if len(r['virtual']) > start:
            yield s, {k: a[start:] for k, a in r.items()}


def scores(panel, arms):
    raw, net = {}, {}
    for k in arms:
        raw[k] = [fmean(v[0] for v in r[k]) for _, r in panel]
        net[k] = [fmean(v[0]+v[1] for v in r[k]) for _, r in panel]
    return raw, net


def diagnose(panel):
    counts = Counter()
    signs = defaultdict(list)
    sites = defaultdict(set)
    radius, shortfall, selected = [], [], []
    gap_by_sign = defaultdict(list)
    for school, r in panel:
        moves, loss = 0, []
        for i, (err, fee, p, y, detail, traces) in enumerate(r['virtual']):
            a, b, c, rad, d, table = detail
            first, fl, fr, sl, sr = traces
            allowed = [m.safe(c+j*m.STEP, a, b) for j in m.SIGNS]
            both = all(allowed)
            worst = m.risk(p, a, b, fee)
            counts['events'] += 1
            counts['unconfirmed'] += int(first == 0)
            counts['free_infeasible'] += int(rad > m.CAP+m.TOL)
            counts['probe_only_infeasible'] += int(rad <= m.CAP+m.TOL < rad+m.PROBE)
            counts['fallback_breach'] += int(not d and worst > m.CAP+m.TOL)
            counts['action_breach'] += int(d != 0 and worst > m.CAP+m.TOL)
            counts['actual_breach'] += int(err+fee-min((a-y)**2, (b-y)**2) > m.CAP+m.TOL)
            counts['two_way'] += int(both)
            counts['one_way'] += int(sum(allowed) == 1)
            counts['raw_conflict_safe'] += int(both and (fr-fl)*(sr-sl) < 0)
            radius.append(rad)
            shortfall.append(max(0., worst-m.CAP))
            for prefix in ('', 'blend_'):
                f, s = [r[prefix+k][i][4][4] for k in ('fast', 'slow')]
                counts[prefix+'veto'] += int(both and (f == 0) != (s == 0))
                counts[prefix+'opposed'] += int(both and f*s < 0)
            loss.append(err+fee-(c-y)**2)
            if d:
                moves += 1
                name = 'up' if d > 0 else 'down'
                sites[name].add(school)
                g = m.benefit(c, y, d*m.STEP)
                gain, prob, harm = table[int(d > 0)]
                signs[name].append((g, gain-prob*harm, prob, prob*harm))
                if both:
                    other = m.benefit(c, y, -d*m.STEP)
                    gap_by_sign[name].append((g, other))
            elif any(ok and m.benefit(c, y, j*m.STEP) > 0
                     for ok, j in zip(allowed, m.SIGNS)):
                counts['missed_hindsight'] += 1
        counts['people_reached'] += int(moves > 0)
        counts['people_shadow_only'] += int(moves == 0)
        if moves:
            selected.append(fmean(loss))
    direction = {}
    for k, g in signs.items():
        matched = gap_by_sign[k]
        direction[k] = dict(schools=len(sites[k]), n=len(g), helped=sum(x[0] > 0 for x in g),
                            gain=fmean(x[0] for x in g), estimated=fmean(x[1] for x in g),
                            predicted_error=fmean(x[2] for x in g),
                            expected_damage=fmean(x[3] for x in g),
                            realized_damage=fmean(max(-x[0], 0.) for x in g),
                            paired=len(matched), paired_gain=mean([x for x, _ in matched]),
                            paired_reverse=mean([y for _, y in matched]),
                            gain_over_coin=mean([(x-y)/2 for x, y in matched]))
    ok = (min(len(sites['up']), len(sites['down'])) >= 2 and
          counts['people_reached'] >= .05*len(panel) and counts['raw_conflict_safe'] > 0 and
          counts['fallback_breach'] == counts['action_breach'] == 0)
    return dict(counts=dict(counts), direction=direction, gate=ok,
                recipient_delta=mean(selected), recipients_harmed=sum(x > m.TOL for x in selected),
                min_radius_max=max(radius), mean_excess_over_cap=fmean(shortfall))


def evaluate(panel, cost_pass, seed):
    raw, charged = scores(panel, m.ARMS)
    blocks = [s for s, _ in panel]
    joint = assess(charged, blocks, ['AB'[k % 2] for k in blocks],
                   [('virtual', k) for k in m.ARMS[1:]], seed=seed)
    info = diagnose(panel)
    comp = {}
    for k in m.ARMS[1:]:
        u = joint['virtual-'+k]
        c = contrast(charged['virtual'], charged[k], blocks, [True]*len(blocks))
        del c['complete_delta']
        ok = (fmean(raw['virtual']) < fmean(raw[k]) and u['mean']['upper'] < 0
              and u['tail']['upper'] <= .001 and u['paired']['upper'] <= .01
              and u['incidence']['upper'] < .50 and max(charged['virtual']) <= max(charged[k])
              and c['system_mean'] < 0 and c['worst_omission'] < 0)
        comp[k] = dict(**c, bounds=u, prediction_pass=ok, process_pass=cost_pass[k],
                       joint_pass=bool(ok and info['gate'] and cost_pass[k]))
    return dict(people=len(panel), schools=len(set(blocks)), seed=seed,
                positive=sum(t[3] for _, r in panel for t in r['virtual']),
                arms={k: dict(raw=summaries(raw[k]), charged=summaries(charged[k]))
                      for k in m.ARMS}, diagnostic=info, comparisons=comp)


def controls(panel):
    arms = list(panel[0][1])
    raw, net = scores(panel, arms)
    out = {}
    for arm in arms:
        inc = [x-y for x, y in zip(net[arm], net['center'])]
        moved = [sum(t[-2][4] != 0 for t in r[arm]) if arm in ('virtual', *m.ABLATIONS)
                 else 0 for _, r in panel]
        rates = [n/len(r[arm]) for n, (_, r) in zip(moved, panel)]
        out[arm] = dict(raw=fmean(raw[arm]), net=fmean(net[arm]), delta=fmean(inc),
                        harmed=sum(x > m.TOL for x in inc), improved=sum(x < -m.TOL for x in inc),
                        actions=sum(moved), people=sum(n > 0 for n in moved), rate=fmean(rates),
                        max_probe_price=fmean(net['center'])-fmean(raw[arm])-m.FEE*fmean(rates)
                        if arm in ('virtual', *m.ABLATIONS) else None)
    return out


def results(rows, model, cost_pass):
    panel = list(simulate(rows, model))
    long = list(subset(panel, 8))
    delayed = list(simulate(rows, model, delayed=True))
    return dict(status='PARTIAL', release='BLOCKED',
                all=evaluate(panel, cost_pass, 55001), long=evaluate(long, cost_pass, 55002),
                controls=dict(all=controls(panel), long=controls(long), delayed=controls(delayed),
                              delayed_long=controls(list(subset(delayed, 8)))),
                delayed_checks=diagnose(delayed)), scores(panel, m.ARMS)[0]
