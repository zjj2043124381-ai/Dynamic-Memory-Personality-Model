"""Post-unlock extensions. Cumulative excess is measured against the free center only."""
from collections import Counter, deque
from statistics import fmean

from dmpm import virtual_memory as m
from research.round54.evaluate import summaries


def charge(p, c, fee):
    return max((p-y)**2-(c-y)**2 for y in (0, 1))+fee


def anchors(events, model, delayed):
    history, queue = m.History(), deque()
    table = model['table']
    for i, (t, sub, y) in enumerate(events):
        while queue and (not delayed or queue[0][0]//1440 < t//1440):
            history.observe(*queue.popleft())
        if i:
            a, b, _, _ = m.heads(history.features(t, sub), model)
            c, _ = m.minimax(a, b)
            yield a, b, c, table.get(m.cell(history, sub, c), table['all'])
        queue.append((t, sub, y))


def spend(events, model, mode, limit, delayed):
    """Reserve before using a forecast. Prices of unobserved labels stay reserved.

    The state used by fixed/logit has no dependence on our actions. Its metadata
    and the static calibration cell can therefore be replayed at all visits.
    A skipped probe must not train the actual Shadow. An unpaid fallback always
    predicts c, including when the two original anchors are incompatible.
    """
    if mode not in ('virtual', 'direct', 'staged', 'screened'):
        raise ValueError('unknown mode')
    available = limit
    pending = deque()
    memory = m.Shadow()
    # Replay the immutable anchor stream. No reference action or trace is used.
    stream = anchors(events, model, delayed)
    for i, (event, trace) in enumerate(zip(events[1:], stream, strict=True), 1):
        time = event[0]
        while pending and (not delayed or pending[0][0]//1440 < time//1440):
            _, bound, actual, b, y = pending.popleft()
            available += bound - actual
            memory.mature(b, y)
        a, b, c, prior = trace
        d = 0
        fee = 0.
        rejected = False
        # Skip the shadow entirely where the locked cell and geometry rule out
        # every action. A skipped visit cannot enter either virtual trace.
        candidate = mode != 'screened' or any(
            gain > prob*harm and m.safe(c+sign*m.STEP, a, b)
            for sign, (gain, prob, harm) in zip(m.SIGNS, prior))
        if available >= m.PROBE and candidate:
            kind = 'virtual'
            if mode == 'direct' or (mode == 'staged' and i < 9):
                kind = 'unconfirmed'
            d = memory.decide(a, b, c, prior, kind)
            fee = m.PROBE + abs(d)*m.FEE
            if d and charge(c+d*m.STEP, c, fee) > available:
                d, fee, rejected = 0, m.PROBE, True
        p = c + d*m.STEP
        bound = charge(p, c, fee)
        available -= bound
        y = event[2]
        delta = (p-y)**2-(c-y)**2+fee
        if fee:
            pending.append((time, bound, delta, c, y))
        if available < -m.TOL or delta > bound + m.TOL:
            raise ArithmeticError('unsecured forecast')
        yield delta, d, fee, rejected, available, (c-y)**2


def summary(rows, model, mode, limit, delayed):
    delta, billed, worst = [], [], []
    counts = Counter()
    for _, events in rows:
        trace = list(spend(events, model, mode, limit, delayed))
        running = high = 0.
        for loss, move, fee, blocked, _, _ in trace:
            running += loss
            high = max(high, running)
            counts['probes'] += int(fee > 0)
            counts['moves'] += int(move != 0)
            counts['refused'] += int(blocked)
        delta.append(running/len(trace))
        billed.append(fmean(r[5]+r[0] for r in trace))
        worst.append(high)
        counts['reached'] += int(any(t[1] for t in trace))
    return dict(counts=dict(counts), net=summaries(billed), paired=summaries(delta),
                harmed=sum(x > m.TOL for x in delta), improved=sum(x < -m.TOL for x in delta),
                highest_cumulative=max(worst), cross_008=sum(x > .008+m.TOL for x in worst))


def bounds(rows, model):
    """What would the same center and dose allow with hindsight? No deployment claim."""
    data = []
    for _, events in rows:
        path = []
        for err, fee, _, y, (a, b, c, _, d, _), (n, *_) in m.run(
                events, model, 'virtual', trace=True):
            costs = [0.]
            if n:
                costs.extend(-m.benefit(c, y, sign*m.STEP)
                             for sign in m.SIGNS if m.safe(c+sign*m.STEP, a, b))
            stay = (c-y)**2
            path.append([stay+m.PROBE+min(costs), (a-y)**2, (b-y)**2,
                         stay, err+fee])
        data.append([fmean(v) for v in zip(*path)])
    out = {}
    for j, arm in enumerate(('fixed', 'logit', 'center', 'virtual'), 1):
        gaps = [v[0]-v[j] for v in data]
        out[arm] = dict(**summaries(gaps), harmed_floor=sum(x > m.TOL for x in gaps))
    return out


def analyze(rows, model):
    result = dict(status='PARTIAL', release='BLOCKED', hindsight=bounds(rows, model))
    for delayed in (False, True):
        block = {}
        for mode in ('virtual', 'direct', 'staged', 'screened'):
            for limit, code in ((float('inf'), 'open'), (.008, 'reserved')):
                block[mode+'_'+code] = summary(rows, model, mode, limit, delayed)
        result['next_day' if delayed else 'immediate'] = block
    return result


# Separate, post-hoc process comparison. The worker serializes the raw Brier
# vector, while the decision logic still debits fees and reserves unsettled loss.
ARMS = ('screened',) + m.ARMS


def fit(data, arm='screened'):
    return m.fit(data, 'virtual' if arm == 'screened' else arm)


def subset(model, arm):
    return m.subset(model, 'virtual' if arm == 'screened' else arm)


def losses(rows, model, arm):
    if arm != 'screened':
        return m.losses(rows, model, arm)
    return [fmean(base+delta-fee for delta, _, fee, _, _, base in
                  spend(events, model, 'screened', .008, False)) for _, events in rows]


def measure(test, output):
    from .cost import cost, HERE, REG
    cost.measure(test, output, arms=ARMS, module='research.round55.reserve',
                 parameters=subset, params_file=HERE/'lock.json', lock_id=REG)


def verify(bill, scores, meta, lock):
    from .cost import cost, REG
    return cost._verify(bill, scores, meta, lock, arms=ARMS, parameters=subset, lock_id=REG)


if __name__ == '__main__':
    import sys
    from research.round54.cost import worker
    if len(sys.argv) == 3:
        measure(*sys.argv[1:])
    else:
        worker(*sys.argv[1:], engine=sys.modules[__name__])
