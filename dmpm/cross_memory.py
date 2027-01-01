"""R44: global and same-part residuals with a source-specific write guard."""
from collections import deque

from .evidence_memory import mix, q_update

GATE = ("raw", "once", "local", "part_once", "unscreened", "equal", "fixed",
        "q", "window", "uniform", "adaptive")
ARMS = ("bridge", *GATE, "item")
EXTRA = ("trust", "half", "static", "clock", "all_writes")
REQUIRED = (*ARMS[:-1], *EXTRA[1:])
FOLLOW = ("trust", *REQUIRED, "item")
SCREEN = (*EXTRA[:-1], "bridge", "equal", "fixed", "once", "part_once")


def priors(panel):
    totals = [1]*8
    sizes = [2]*8
    for h in panel:
        for role, _, part, answers in h:
            if role == 1:
                totals[part] += sum(answers)
                sizes[part] += len(answers)
            elif role != 0:
                raise ValueError("target in fit")
    if sum(sizes) == 16:
        raise ValueError("empty context")
    return [x/n for x, n in zip(totals, sizes)]


def blend(global_offset, local, count):
    weight = .5*count/(count+8)
    if global_offset*local < 0:
        weight *= .5
    return global_offset + weight*(local-global_offset)


def transfer(g, local, n, arm):
    """Frozen after the first experiment. Count only prior eligible writes."""
    if arm == "half":
        return .25*(g+local)
    if arm == "static":
        return .20*g+.40*local
    if arm == "clock":
        return (.35 if n < 5 else .50 if n < 15 else .90)*.5*(g+local)
    if arm not in ("trust", "all_writes"):
        raise ValueError("unknown trust rule")
    if n < 5:
        return .35*g
    if n < 15:
        return .50*local
    return .45*(g+local)


def clip(p):
    return .01 if p < .01 else .99 if p > .99 else p


def score(history, arm, fit, *, trace=None, delay=0, edit=None):
    """One pass. Only a type-1 group can update state, after its feedback.

    edit = (sign, copies) intervenes on the first context residual only.
    Sealed and target groups advance the clock but never update any expert.
    """
    if arm not in FOLLOW or delay not in (0, 1):
        raise ValueError("invalid policy or delay")
    if edit is not None and (arm not in ("raw", "bridge", "unscreened", "once", "equal")
                             or edit not in ((-1, 1), (-1, 8), (1, 8))):
        raise ValueError("unsupported stress")
    screen = arm in SCREEN
    ensemble = arm in ("adaptive", "uniform")
    adaptive = arm == "adaptive"
    use_global = ensemble or arm in EXTRA or arm in ("bridge", "unscreened", "raw", "once", "equal", "fixed")
    use_part = ensemble or arm in EXTRA or arm in ("bridge", "unscreened", "local", "part_once", "equal", "fixed")
    use_q = ensemble or arm == "q"
    use_window = ensemble or arm == "window"
    seen = set() if screen else None
    sums, counts = ([0.]*8, [0]*8) if use_part else (None, None)
    risks = [.25]*4 if adaptive else None
    window = deque() if use_window else None
    total = rolling = q = loss = 0.
    n = scored = 0
    for t, (role, _, part, labels) in enumerate(history):
        if role == 2:
            base = fit[part]
            if ensemble:
                off = mix((total/(n+6), sums[part]/(counts[part]+6), q,
                           rolling/(len(window)+2)), arm, risks)
            elif arm == "item":
                off = 0.
            elif arm == "q":
                off = q
            elif arm == "window":
                off = rolling/(len(window)+2)
            elif not use_part:
                off = total/(n+6)
            elif not use_global:
                off = sums[part]/(counts[part]+6)
            else:
                g = total/(n+6)
                local = sums[part]/(counts[part]+6)
                if arm in EXTRA:
                    off = transfer(g, local, n, arm)
                elif arm == "equal":
                    off = .5*(g+local)
                elif arm == "fixed":
                    off = .75*g+.25*local
                else:
                    off = blend(g, local, counts[part])
            pred = clip(base+off)
            err = sum((pred-y)**2 for y in labels)/len(labels)
            if trace is not None:
                trace.append((t, pred, err))
            loss += err
            scored += 1
        if arm == "item" or t < delay:
            continue
        kind, b, p, y = history[t-delay]
        if kind != 1:
            continue
        if screen:
            if b in seen:
                continue
            seen.add(b)
        prior = fit[p]
        z = sum(y)/len(y)-prior
        copies = 1
        if edit is not None:
            sign, copies = edit
            z *= sign
            edit = None
            if screen:
                copies = 1
        if adaptive:
            experts = total/(n+6), sums[p]/(counts[p]+6), q, rolling/(len(window)+2)
            for j, delta in enumerate(experts):
                value = clip(prior+delta)
                cost = sum((value-label)**2 for label in y)/len(y)
                risks[j] += (cost-risks[j])/8
        if use_global:
            total += z*copies
            n += copies
        if use_part:
            sums[p] += z*copies
            counts[p] += copies
        if use_q:
            q = q_update(q, z)
        if use_window:
            if len(window) == 8:
                rolling -= window.popleft()
            window.append(z)
            rolling += z
    if not scored:
        raise ValueError("no target")
    return loss/scored
