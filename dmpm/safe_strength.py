"""Fixed account protection and dynamic use of contextual evidence (R48).

Only update() sees outcomes. A day is forecast completely before its
context is released. A snapshot supports forward use, not event removal.
"""
from math import isfinite

from .cross_memory import clip
from .guarded_exit import endpoint
from .loss_reserve import day

# Only the first arm can make a primary claim. The other new variants are
# mechanism checks. Every baseline uses the same prior and observation stream.
MAIN = "switch"
GATE = ("person48", "tuned", "step90", "equal", "fixed90", "raw", "global",
        "step_guard", "q", "window", "adaptive")
DIAGNOSTIC = ("hold48", "exit48", "full_signal", "anchor", "flat", "reserve0",
              "reserve", "thin", "archive")
ARMS = (MAIN, *GATE, *DIAGNOSTIC, "item")
NEW = frozenset((MAIN, "person48", "tuned", *DIAGNOSTIC))
IMPACT = ("step90", "equal", "fixed90")
TUNED = .85


class State:
    """Append-only sufficient statistics. Stop storing source keys at warm-up."""
    __slots__ = ("n", "s", "local", "prefix", "w")

    def __init__(self):
        self.n = 0
        self.s = 0.
        self.local = {}
        self.prefix = {}
        self.w = None

    def update(self, context, fit):
        bins = self.local
        for src, k, y in context:
            if self.w is None and src not in self.prefix:
                self.prefix[src] = y
                if len(self.prefix) == 3:
                    self.w = .72 if all(self.prefix.values()) else .85
                    self.prefix.clear()
            z = y-fit[k]
            self.s += z
            self.n += 1
            stat = bins.get(k)
            if stat is None:
                bins[k] = [z, 1]
            else:
                stat[0] += z
                stat[1] += 1

    def components(self, skill, fit):
        if self.w is None:
            raise ValueError("three released sources required")
        base = fit[skill]
        part, count = self.local.get(skill, (0., 0))
        shift = .75*(self.s/(self.n+6))+.25*(part/(count+6))
        i = clip(base)
        muted = self.n < 50 and abs(shift) <= .05+1e-14
        a = i if muted else clip(base+shift)
        return i, a, self.n >= 50 or i < .6, shift

    def forecast(self, skill, fit):
        i, a, strong, _ = self.components(skill, fit)
        return endpoint(i, a, self.w, strong)

    def snapshot(self):
        return dict(n=self.n, s=self.s, w=self.w, prefix=sorted(self.prefix.items()),
                    local=[[k, *v] for k, v in sorted(self.local.items())])

    @classmethod
    def restore(cls, obj):
        state = cls()
        if set(obj) != {"s", "n", "w", "prefix", "local"}:
            raise ValueError("invalid state fields")
        count, total, w = obj["n"], obj["s"], obj["w"]
        if (type(count) is not int or count < 0 or not isfinite(total) or abs(total) > count
                or w not in (None, .72, .85)):
            raise ValueError("invalid summary")
        for src, y in obj["prefix"]:
            if (type(src) is not int or src < 0 or src in state.prefix or
                    type(y) is not int or y not in (0, 1)):
                raise ValueError("invalid prefix")
            state.prefix[src] = y
        for k, s, n in obj["local"]:
            if (type(k) is not int or k < 0 or k in state.local or not isfinite(s)
                    or type(n) is not int or n <= 0 or abs(s) > n):
                raise ValueError("invalid local state")
            state.local[k] = [s, n]
        if (sum(n for s, n in state.local.values()) != count or
                abs(sum(s for s, n in state.local.values())-total) > 1e-10*max(1, count) or
                (w is not None and (state.prefix or count < 3)) or
                (w is None and not int(count > 0) <= len(state.prefix) <= min(2, count))):
            raise ValueError("inconsistent snapshot")
        state.n, state.s, state.w = count, total, w
        return state


def offer(arm, state, k, fit):
    if arm == MAIN or arm == "archive":
        return state.forecast(k, fit)
    i, a, strong, delta = state.components(k, fit)
    if arm == "full_signal":
        a = clip(fit[k]+delta)
    elif arm == "anchor":
        return a
    elif arm == "person48":
        return i+state.w*(a-i)
    elif arm == "flat":
        return i+TUNED*(a-i)
    elif arm == "tuned":
        return i+TUNED*(clip(fit[k]+delta)-i)
    elif arm == "hold48":
        strong = False
    elif arm == "exit48":
        strong = True
    else:
        raise ValueError("unknown action")
    return endpoint(i, a, state.w, strong)


def conserving(arm, state, skills, fit, credit):
    priors, anchors, proposals = [], [], []
    for k in skills:
        i, a, strong, _ = state.components(k, fit)
        priors.append(i)
        anchors.append(a)
        proposals.append(a if strong else i+state.w*(a-i))
    return day(priors, anchors, state.w, proposals, credit if arm == "reserve" else 0.)


def thin(history, fit, trace):
    """Step-only alternative, no local map. New safety anchor, separate claim."""
    prefix, w, n, residual = {}, None, 0, 0.
    count = loss = 0
    for targets, context in history:
        if targets:
            if w is None:
                raise ValueError("missing warm-up")
            shift = residual/(n+6)
            if n < 50 and abs(shift) <= .05+1e-14:
                shift = 0.
            errors = 0.
            if trace is not None:
                values = []
            for k, y in targets:
                i = clip(fit[k])
                p = endpoint(i, clip(fit[k]+shift), w, n >= 50 or i < .6)
                errors += (p-y)**2
                if trace is not None:
                    values.append(p)
            if trace is not None:
                trace.append(values)
            loss += errors/len(targets)
            count += 1
        for source, k, y in context:
            if w is None and source not in prefix:
                prefix[source] = y
                if len(prefix) == 3:
                    w = .72 if all(prefix.values()) else .85
            residual += y-fit[k]
            n += 1
    if not count:
        raise ValueError("missing targets")
    return loss/count


def predict(history, arm, fit, *, trace=None, snapshot=None):
    """Return account mean loss. Optional snapshot sink is for retention metering."""
    if arm not in ARMS:
        raise ValueError("unknown arm")
    if arm == "thin":
        return thin(history, fit, trace)
    if arm not in NEW:
        from .step_exit import predict as legacy
        return legacy(history, arm, fit, trace=trace)
    state = State()
    kept = [] if arm == "archive" else None
    reserve = arm in ("reserve", "reserve0")
    loss = credit = 0.
    days = 0
    for targets, context in history:
        if targets:
            if reserve:
                values, credit = conserving(arm, state, [k for k, _ in targets], fit, credit)
            else:
                values = [offer(arm, state, k, fit) for k, _ in targets]
            loss += sum((p-y)**2 for p, (_, y) in zip(values, targets, strict=True))/len(targets)
            if trace is not None:
                trace.append(values)
            days += 1
        state.update(context, fit)
        if kept is not None and context:
            kept.append(context)
    if not days:
        raise ValueError("missing targets")
    if snapshot is not None:
        obj = state.snapshot()
        if kept is not None:
            obj = {"state": obj, "history": kept}
        snapshot(obj)
    return loss/days
