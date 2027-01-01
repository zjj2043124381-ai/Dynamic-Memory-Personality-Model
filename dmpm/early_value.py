"""Online predictions for R41. Batch = (positive0, total0, positive1, total1)."""
from collections import deque

WARM = 10
LIMIT = .12
PRICE = .0004
NEW = ("safe", "value", "dense", "continuous", "anchor")
OLD = ("uniform", "fixed", "adaptive", "window8", "dynamic_q", "calibrated")
POLICIES = NEW + OLD
GATE = OLD + ("anchor",)


def clip(p):
    return min(.99, max(.01, p))


def action(p, q, remaining=None):
    """Predict the gain of the *restricted* action before observing its label."""
    gap = q-p
    d = gap
    if remaining is not None:
        bound = max(0., remaining*.5)
        d = min(bound, max(-bound, d))
    gain = d*(2*gap-d)
    return (d, gain) if gain > PRICE else (0., 0.)


def forecast(history, policy, trace=None):
    if policy not in NEW or len(history) <= WARM:
        raise ValueError("policy or length")
    positive, total = 1, 2
    recent = last = .5
    loss = debt = 0.
    for t, (a, b, c, e) in enumerate(history):
        if t >= WARM:
            s = positive/total
            r = recent-s
            center = .055+.91*s
            if policy == "anchor":
                pred = clip(center+.68*r)
            else:
                continuous = center+(.41+.47*abs(r)+.0014*t)*r
                q = clip(continuous+.09*(last-recent)) if policy != "continuous" else clip(continuous)
                if policy in ("dense", "continuous"):
                    pred = q
                else:
                    p = clip(center+.68*r)
                    d, gain = action(p, q, LIMIT-debt if policy == "safe" else None)
                    pred = p+d
        # Release the simultaneous outcomes only after prediction.
        y = (a+c)/(b+e)
        if t >= WARM:
            loss += pred*pred+y*(1-2*pred)
            if policy == "safe":
                debt += d*(pred+p-2*y)
                if debt > LIMIT+1.e-12:
                    raise ArithmeticError("account guard")
            if trace is not None:
                if policy not in ("safe", "value"):
                    p = clip(center+.68*r)
                    d, gain = pred-p, 0.
                trace.append((pred, y, p, gain, debt, .09*(last-recent)))
        positive += a+c
        total += b+e
        recent += .13*(y-recent)
        last = y
    return loss/(len(history)-WARM)


def _single(history, window):
    loss = 0.
    if window:
        buf = deque()
        pos, num = 1, 2
        for t, (a, b, c, e) in enumerate(history):
            if t >= WARM:
                p = (pos*10000//num)/10000
                loss += p*p+(a+c)/(b+e)*(1-2*p)
            if len(buf) == 8:
                x, n = buf.popleft()
                pos -= x
                num -= n
            pos += a+c
            num += b+e
            buf.append((a+c, b+e))
    else:
        q = 5000
        for t, (a, b, c, e) in enumerate(history):
            if t >= WARM:
                p = q/10000
                loss += p*p+(a+c)/(b+e)*(1-2*p)
            z = 10000*(a+c)//(b+e)
            rate = 2 if abs(q-z) >= 3000 else 8
            q = ((rate-1)*q+z)//rate
    return loss/(len(history)-WARM)


def legacy(history, policy, coef=()):
    """Roll the R37 window in O(1). Keep exact integer forecasts and Q updates."""
    if policy not in OLD or len(history) <= WARM:
        raise ValueError("policy or length")
    if policy in ("window8", "dynamic_q"):
        return _single(history, policy == "window8")
    calibrated = policy == "calibrated"
    if calibrated and len(coef) != 11:
        raise ValueError("missing fit")
    adapt = calibrated or policy == "adaptive"
    prefix = [0.]
    buf = deque()
    u, v, g, h, w, n = 1, 2, 1, 2, 1, 2
    q, loss = 5000, 0.
    risk = [2500]*4
    for t, (a, b, c, e) in enumerate(history):
        if adapt or t >= WARM:
            f = (u+g-1)*10000//(v+h-2)
            x = 10000*w//n
            j, k = u*10000//v, g*10000//h
        if t >= WARM:
            if policy == "uniform":
                z = f+q+x
                p0, p1 = ((z+j)//4)/10000, ((z+k)//4)/10000
            elif policy == "fixed":
                z = 3*(f+q)+2*x
                p0, p1 = (z+2*j)/100000, (z+2*k)/100000
            else:
                weights = [max(1, 10**9//(250+r)**2) for r in risk]
                z = f*weights[0]+q*weights[1]+x*weights[2]
                div = sum(weights)
                p0, p1 = (((z+l*weights[3])//div)/10000 for l in (j, k))
                if calibrated:
                    back = min(t, 16)
                    r = (prefix[-1]-prefix[-5])/4
                    s = (prefix[-1]-prefix[-1-back])/back
                    delta = (x-f)/10000
                    def adjust(p, cue, context):
                        row = (1., f/10000, q/10000, x/10000, context/10000,
                               p, r, s, abs(delta), delta*min(t/100, 1.), cue)
                        return round(clip(p+sum(v*m for v, m in zip(row, coef)))*100000)/100000
                    p0, p1 = adjust(p0, 0, j), adjust(p1, 1, k)
            loss += (b*p0*p0+a*(1-2*p0)+e*p1*p1+c*(1-2*p1))/(b+e)
        pos, count = a+c, b+e
        if adapt:
            for i, (l, m) in enumerate(((f, f), (q, q), (x, x), (j, k))):
                err = a*(10000-l)**2+(b-a)*l*l+c*(10000-m)**2+(e-c)*m*m
                risk[i] = (7*risk[i]+err//(count*10000))//8
        if calibrated:
            prefix.append(prefix[-1]+pos/count)
        if len(buf) == 8:
            old, size = buf.popleft()
            w -= old
            n -= size
        buf.append((pos, count))
        w += pos
        n += count
        target = pos*10000//count
        rate = 2 if abs(q-target) >= 3000 else 8
        q = ((rate-1)*q+target)//rate
        u += a
        v += b
        g += c
        h += e
    return loss/(len(history)-WARM)
