"""Post-hoc synthetic checks only. No external labels or measured cost claims.

Run python -B -m research.round55.probes. Positive gain means less loss.
Gains and tariffs use micro-Brier per person unless specified.
"""
from fractions import Fraction as F
from itertools import product
from statistics import median

FEE = 25
STEP = 4  # in thousandths of probability


def net(b, y):
    """Upward correction. Both b and y are in thousandths."""
    return 2*STEP*(y-b)-STEP**2-FEE


def probe_price():
    """100 selected among 1,000. One later target per person, no initial label."""
    up, down = net(500, 1000), net(500, 0)
    chosen = 51*up+49*down
    uniform = 100*(up+down)//2  # both labels occur 500 times
    schemes = {}
    for name, count in [('all', 1000), ('unused', 900)]:
        prices = {}
        for fee in (0, 1, 5, 25):
            pay = fee if name == 'all' else 0
            cells = [(51, up-pay), (49, down-pay), (900, -fee)]
            wins = sum(n for n, g in cells if g > 0)
            losses = sum(n for n, g in cells if g < 0)
            prices[str(fee)] = dict(gain=(chosen-fee*count)/1000,
                                    uniform=(uniform-fee*count)/1000,
                                    improved=wins, harmed=losses,
                                    tied=1000-wins-losses)
        schemes[name] = dict(break_even=chosen/count, prices=prices)
    return schemes


def joint_risk():
    """Two equally likely states with identical marginal distributions.

    Each high/low risk pair comprises 20 equal mass points. The probability of
    a mistake changes which error magnitude is realized. A read is optional.
    """
    out = {}
    for name, wrong in [('A', (1, 9)), ('B', (9, 1)), ('independent', (5, 5))]:
        states = [[net(b, 0)]*n + [net(b, 1000)]*(10-n)
                  for b, n in zip((100, 900), wrong, strict=True)]
        gains = states[0]+states[1]
        state_means = [sum(v)/len(v) for v in states]
        out[name] = dict(mean=sum(gains)/20, state_gains=state_means,
                         downside=sum(max(-v, 0) for v in gains)/20,
                         tail05=-min(gains), mistake_rate=sum(x < 0 for x in gains)/20,
                         best_optional_gain=max(0., *state_means)/2)
    return out


def delayed(bits, discount):
    """Use prefix t to decide whether to act at t+1. No action on the first bit."""
    slow, fast_on = F(0), False
    decisions, paid, profit = [], [0, 0], [0, 0]
    for bit in bits:
        g = net(500, 1000*bit)
        for j, act in enumerate((fast_on, slow > 0)):
            if act:
                paid[j] += 1
                profit[j] += g
        slow, fast_on = slow*discount+g, g > 0
        decisions.append((fast_on, slow > 0))
    return decisions, paid, profit


def disagreement(discount):
    """Uniform length-eight binary paths, with prefixes reused for support only."""
    first = None
    clock = [0, 0]
    actions, total = [0, 0], [0, 0]
    for path in product((0, 1), repeat=8):
        decisions, paid, gains = delayed(path, discount)
        for t, (a, b) in enumerate(decisions, 1):
            if a != b and (first is None or t < len(first)):
                first = ''.join(map(str, path[:t]))
        for i, pair in enumerate(((True, False), (False, True))):
            clock[i] += int(decisions[-1] == pair)
            actions[i] += paid[i]
            total[i] += gains[i]
    return dict(shortest_example=first, last_fast_only=clock[0], last_slow_only=clock[1],
                moves_fast_slow=actions, total_micro_fast_slow=total)


def forecast(bits, rate):
    """Action-independent outcomes. Return summed Brier of constant-rate Q and window."""
    prior, q, window = F(1, 2), F(1, 2), F(1, 2)
    q_loss = window_loss = F(0)
    for t, y in enumerate(bits):
        q_loss += (q-y)**2
        window_loss += (window-y)**2
        q += rate*(y-q)
        window, prior = (F(y) if not t else (prior+y)/2), F(y)
    return q_loss, window_loss


def baseline(rate):
    scores = {''.join(map(str, s)): forecast(s, rate) for s in product((0, 1), repeat=8)}
    gaps = {k: a-b for k, (a, b) in scores.items()}
    worst = max(gaps.values())
    return dict(wins=sum(v < 0 for v in gaps.values()), ties=sum(v == 0 for v in gaps.values()),
                losses=sum(v > 0 for v in gaps.values()), worst=float(worst),
                witnesses=[s for s, g in gaps.items() if g == worst],
                means_q_window=[float(sum(v)/256) for v in zip(*scores.values())])


def tariff():
    """One hypothetical phase. Centiseconds and hundredths of a GiB."""
    candidate = [t*120+300 for t in (73, 74, 77)]
    control = [t*110+100 for t in (82, 83, 85)]
    gaps = [a-b for a, b in zip(candidate, control, strict=True)]
    cpu_ok = median([60, 67, 69]) <= median([59, 67, 70])
    ceiling = min((b-300)/(a-300) for a, b in zip(candidate, control, strict=True))
    return dict(gaps_1e4=gaps, cpu_ok=cpu_ok, passed=max(gaps) <= 0 and cpu_ok,
                omit_both_writes=max(gaps) <= 200 and cpu_ok, wall_factor=ceiling)


def double_guard():
    """Inputs b, h, p and q in thousandths. Both references are free."""
    b, h, p, q = 520, 532, 524, 526
    # Strictly positive expected gain vs a requires
    # (q-a)^2 - (q-candidate)^2 > FEE, simultaneously for both a.
    def interval(candidate):
        return (F(candidate+b, 2)+F(FEE, 2*(candidate-b)),
                F(candidate+h, 2)-F(FEE, 2*(h-candidate)))

    def radius(candidate):
        left, right = interval(candidate)
        return float(min(q-left, right-q)/1000)

    left, right = interval(p)
    mid = h-F(h*h-b*b, 2000)
    gains = {str(r): [(r-a)**2-(r-p)**2-FEE for a in (b, h)] for r in (510, q, 542)}
    # Only one of two equally weighted strata is treated. Its complement
    # falls back to b at no cost. Population averages can conceal a loss.
    pooled = {}
    for treated, other in ((510, 542), (542, 510)):
        backup = [(other-a)**2-(other-b)**2 for a in (b, h)]
        pooled[str(treated)] = [(x+y)/2 for x, y in zip(gains[str(treated)], backup)]
    return dict(gains_vs_b_h=gains, pooled_by_treated=pooled,
                worst=max((p-y)**2-(a-y)**2+FEE for a in (b, h) for y in (0, 1000)),
                fallback_worst=(1000-b)**2-(1000-h)**2,
                open_interval=[float(x/1000) for x in (left, right)],
                radius_sup=radius(p),
                minimax_radius=radius(mid), midpoint_radius=radius(F(b+h, 2)),
                minimax=float(mid/1000), minimax_within_dose=abs(mid-b) <= STEP)


def center_actions():
    """Use the registered fee schedule on the same synthetic anchors.

    Actions are relative to the minimax center. This differs from double_guard,
    where the toy intervention is relative to the lower free reference.
    """
    b, h = 520, 532
    center = h-F(h*h-b*b, 2000)
    result = {}
    for step in (-STEP, 0, STEP):
        p = center+step
        price = 5+(FEE if step else 0)
        costs = [max((p-y)**2-(a-y)**2 for a in (b, h))+price for y in (0, 1000)]
        result[str(step)] = dict(by_label=list(map(float, costs)),
                                 worst=float(max(costs)), allowed=max(costs) <= 8000)
    return result


if __name__ == '__main__':
    import json
    print(json.dumps(dict(status='PARTIAL', release='BLOCKED', synthetic=True,
                          probes=probe_price(), joint=joint_risk(),
                          clocks={str(x): disagreement(x) for x in (F(1, 2), F(4, 5))},
                          q={str(a): baseline(a) for a in (F(1, 4), F(3, 4))},
                          costs=tariff(), dual=double_guard(), center=center_actions()), indent=2))
