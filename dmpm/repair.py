"""R42. Commit to a routing decision before each group of four predictions."""
from collections import deque
from math import isfinite

from .early_value import WARM, clip, forecast, legacy, OLD
from .gain_cells import predict

ROUTED = ("repair", "myopic", "unprotected")
FITTED = (*ROUTED, "protected", "student", "hard")
GATE = ("anchor", *OLD, "cue", "teacher", "student", "protected", "myopic")
ARMS = ("repair", *GATE, "hard", "unprotected", "safe")


def frames(h, skip=None):
    """Prior state only. skip suppresses just one fast write, never feedback."""
    a0, n0, a1, n1 = 1, 2, 1, 2
    fast = last = .5
    q = 5000
    window = deque()
    wins, count = 1, 2
    for t, batch in enumerate(h):
        if t >= WARM:
            s = (a0+a1-1)/(n0+n1-2)
            yield (t, s, fast, last, a0/n0, a1/n1,
                   q/10000, (10000*wins//count)/10000)
        a, b, c, e = batch
        a0 += a
        n0 += b
        a1 += c
        n1 += e
        z, n = a+c, b+e
        last = z/n
        if t != skip:
            fast += .13*(last-fast)
        y = 10000*z//n
        rate = 2 if abs(q-y) >= 3000 else 8
        q = ((rate-1)*q+y)//rate
        if len(window) == 8:
            old, size = window.popleft()
            wins -= old
            count -= size
        window.append((z, n))
        wins += z
        count += n


def features(state, cue):
    t, s, f, last, p0, p1, q, w = state
    r = f-s
    return (1., s, r, r*abs(r), r*t/100, last-f, cue, (p1 if cue else p0)-s, q-s, w-s)


def student(state, co):
    t, s, f, last, p0, p1, q, w = state
    r = f-s
    v = (co[0]+co[1]*s+co[2]*r+co[3]*(r*abs(r))+co[4]*(r*t/100)
         +co[5]*(last-f)+co[8]*(q-s)+co[9]*(w-s))
    return clip(v+co[7]*(p0-s)), clip(v+co[6]+co[7]*(p1-s))


def cell(state):
    t, s, f, last, _, _, q, _ = state
    return 4*(t >= 30)+2*(abs(last-f) >= .5)+int(abs(q-s) >= .20)


def brier(batch, x, y):
    a, b, c, e = batch
    return (b*x*x+a*(1-2*x)+e*y*y+c*(1-2*y))/(b+e)


def teacher(h, coef):
    from .matched_exit import account, DEN
    from research.round41.development import expand
    calibration, cue = [], []
    account(expand(h), "calibrated", coef, trace=calibration)
    predict(h, "cue", trace=cue)
    return [((v[0]/DEN+x)*.5, (v[1]/DEN+y)*.5)
            for (_, _, _, v), (_, _, x, y, _) in zip(calibration, cue, strict=True)]


def ridge(histories, coef=None):
    """Same capacity and regularization. None selects actual outcomes."""
    import numpy as np
    rows, targets, weights = [], [], []
    people = 0
    for h in histories:
        if len(h) <= WARM:
            raise ValueError("short fit history")
        people += 1
        soft = teacher(h, coef) if coef is not None else None
        for state in frames(h):
            t = state[0]
            a, b, c, e = h[t]
            for cue, pos, n in ((0, a, b), (1, c, e)):
                if n:
                    rows.append(features(state, cue))
                    targets.append(pos/n if soft is None else soft[t-WARM][cue])
                    weights.append((n/(b+e))/(len(h)-WARM))
    if not people:
        raise ValueError("empty fit")
    x = np.asarray(rows)
    xt = x.T*(np.asarray(weights)/people)
    reg = np.eye(10)*.0001
    reg[0, 0] = 0.
    return np.linalg.solve(xt@x+reg, xt@targets).tolist()


def choose(stats):
    best, choice = 0., [0, 0.]
    for i, (a, b) in enumerate(stats):
        w = min(.75, max(0., a/(b+.01)))
        gain = 2*w*a-w*w*b
        if gain > best:
            best, choice = gain, [i, w]
    return choice


def route(histories, co, myopic=False):
    sums = [[[0., 0.] for _ in range(2)] for _ in range(8)]
    seen = False
    for h in histories:
        if len(h) <= WARM:
            raise ValueError("short routing history")
        seen = True
        weight = 1/(len(h)-WARM)
        for state in frames(h):
            t = state[0]
            if (t-WARM) % 4 == 0:
                k = cell(state)
            elif myopic:
                continue
            p, q = student(state, co)
            a, b, c, e = h[t]
            for row, expert in zip(sums[k], state[-2:]):
                d, g = expert-p, expert-q
                row[0] += weight*((d*(a-b*p)+g*(c-e*q))/(b+e))
                row[1] += weight*((b*d*d+e*g*g)/(b+e))
    if not seen:
        raise ValueError("empty routing fit")
    return [choose(z) for z in sums]


def score(h, policy, model=(), *, trace=None, skip=None):
    if policy not in ARMS or len(h) <= WARM:
        raise ValueError("bad arm or support")
    if policy not in FITTED:
        if trace is not None or skip is not None:
            raise ValueError("trace/skip only for fitted students")
        if policy in OLD:
            return legacy(h, policy, model)
        if policy == "teacher":
            return sum(brier(b, *p) for b, p in zip(h[WARM:], teacher(h, model), strict=True))/(len(h)-WARM)
        if policy == "cue":
            return predict(h, "cue")
        return forecast(h, policy)
    co = model["co"]
    routed = policy in ROUTED
    protection = policy in ("repair", "protected", "myopic")
    if len(co) != 10 or not all(map(isfinite, co)):
        raise ValueError("bad student")
    if routed and (len(model["table"]) != 8 or any(
            i not in (0, 1) or not 0 <= w <= .75 for i, w in model["table"])):
        raise ValueError("bad router")
    total = 0.
    k, i, w = -1, 0, 0.
    for state in frames(h, skip):
        t, s, fast = state[:3]
        x, y = student(state, co)
        if routed:
            if (t-WARM) % 4 == 0:
                k = cell(state)
                i, w = model["table"][k]
            expert = state[6+i]
            x += w*(expert-x)
            y += w*(expert-y)
        if protection and t < 30:
            base = clip(.055+.91*s+.68*(fast-s))
            x = base+.75*(x-base)
            y = base+.75*(y-base)
        loss = brier(h[t], x, y)
        total += loss
        if trace is not None:
            trace.append((x, y, loss, k, i, w, fast))
    return total/(len(h)-WARM)
