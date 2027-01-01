"""Causal replay probe and tight reference-equivalent controls for EdNet."""
from collections import deque

from .evidence_memory import GATE as OLD_GATE, WARM, q_update, mix

LOCAL = ("guard", "local_equal", "local_fixed", "local_high", "once")
GATE = (*OLD_GATE, "source", *LOCAL[1:])
ARMS = ("guard", *GATE, "item")
WEIGHTS = dict(local_equal=.5, local_fixed=.125, local_high=.75, once=0.)


def run(h, arm, fit, trace=None):
    """One dictionary per account, exact current-label masking at issuance."""
    if arm not in ARMS or len(h) <= WARM:
        raise ValueError("unscoreable arm or panel")
    local = arm in LOCAL
    combined = arm in ("uniform", "fixed", "adaptive")
    adaptive = arm == "adaptive"
    record = trace is not None
    match = arm == "guard" or record
    lookup, parts = fit["items"], fit["parts"]
    first_total = total = source_sum = q = rolling = loss = 0.
    run_length = previous_lag = 0
    bundles, means = {}, {}
    sections = [[0., 0], [0., 0]]
    risks = [.25]*4
    window = deque()
    for t, (bundle, part, items) in enumerate(h):
        idx = int(part > 4)
        prior = bundles.get(bundle) if local or record else None
        lag = t-prior[0] if prior else 0
        trigger = bool(prior and lag == previous_lag and run_length >= 2)
        weight = 0.
        if local:
            delta = first_total/(len(bundles)+6)
            if prior and arm != "once":
                weight = (.75 if trigger else .125) if arm == "guard" else WEIGHTS[arm]
        elif combined:
            a, n = sections[idx]
            values = (total/(t+6), a/(n+6), q, rolling/(len(window)+2))
            delta = mix(values, arm, risks)
        elif arm == "source":
            delta = source_sum/(len(means)+6)
        elif arm == "raw":
            delta = total/(t+6)
        elif arm == "q":
            delta = q
        elif arm == "window":
            delta = rolling/(len(window)+2)
        else:
            delta = 0.
        errors = [0.]*4 if adaptive else None
        # First compute the entire offer vector without using any current answers.
        offers = []
        for i, _ in items:
            p = lookup[i] if i < len(lookup) else None
            if p is None:
                p = parts[part]
            v = p+delta
            v = .01 if v < .01 else .99 if v > .99 else v
            if weight and i in prior[1]:
                v = v+weight*(prior[1][i]-v)
                v = .01 if v < .01 else .99 if v > .99 else v
            offers.append((v, p))
        err = z = 0.
        for (_, y), (v, p) in zip(items, offers):
            err += (v-y)**2
            z += y-p
            if adaptive:
                for j, off in enumerate(values):
                    x = p+off
                    x = .01 if x < .01 else .99 if x > .99 else x
                    errors[j] += (x-y)**2
        err /= len(items)
        z /= len(items)
        if t >= WARM:
            loss += err
        if local or record:
            current = dict(items)
            if match:
                same = bool(prior and tuple(current.items()) == tuple(prior[1].items()))
                run_length = (run_length+1 if lag == previous_lag else 1) if same else 0
                previous_lag = lag
            if not prior:
                first_total += z
            bundles[bundle] = t, current
        if record:
            trace.append((err, bool(prior), trigger, run_length, lag, weight,
                          tuple(v for v, _ in offers)))
        if arm == "source":
            m, old = means.get(bundle, (0, 0.))
            new = old+(z-old)/(m+1)
            means[bundle] = m+1, new
            source_sum += new-old
        if combined or arm == "raw":
            total += z
        if combined or arm == "q":
            q = q_update(q, z)
        if combined or arm == "window":
            if len(window) == 8:
                rolling -= window.popleft()
            rolling += z
            window.append(z)
        if combined:
            sections[idx][0] += z
            sections[idx][1] += 1
        if adaptive:
            for j, e in enumerate(errors):
                risks[j] += (e/len(items)-risks[j])/8
    return loss/(len(h)-WARM)
