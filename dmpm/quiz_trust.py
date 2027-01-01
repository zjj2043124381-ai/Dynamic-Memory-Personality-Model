"""Evidence-weighted Eedi quiz forecasting, R45. No target writes."""
from collections import deque
from math import sqrt

from .cross_memory import clip
from .evidence_memory import mix, q_update

GATE = ("clock", "trust", "equal", "half", "static", "global", "local", "raw",
        "q", "window", "uniform", "adaptive")
ARMS = ("bounded", *GATE, "free", "strength", "ratio", "item")
JOINT = ("bounded", "free", "strength", "ratio", "clock", "trust", "equal", "half", "static")


def priors(rows):
    sums, totals = [1]*3, [2]*3
    for part, label in rows:
        sums[part] += label
        totals[part] += 1
    return [a/b for a, b in zip(sums, totals)]


def project(c, p, cap=.005):
    """Protect only this one precommitted reference, for both possible labels."""
    if not (0 <= c <= 1 and 0 <= p <= 1 and cap >= 0):
        raise ValueError("invalid projection")
    return max(1-sqrt((1-c)**2+cap), min(p, sqrt(c*c+cap)))


def disagree(g, local):
    """Numerical zeros do not vote. Audit all near-zero signs with rational arithmetic."""
    return min(abs(g), abs(local)) >= 1e-12 and g*local < 0


def offer(arm, base, g, local, n, m):
    if arm == "equal":
        return clip(base+.5*(g+local))
    if arm == "half":
        return clip(base+.25*(g+local))
    if arm == "static":
        return clip(base+.20*g+.40*local)
    if n >= 15:
        return clip(base+.45*(g+local))
    if n < 5:
        return clip(base+(.35*g if arm == "trust" else .175*(g+local)))
    if arm == "trust":
        return clip(base+.5*local)
    anchor = clip(base+.25*(g+local))
    if arm == "clock":
        return anchor
    w = .5 if arm == "strength" else (m+1)/(2*m+6)
    r = 1. if arm == "ratio" else (n+2)/(n+4)*(.5 if disagree(g, local) else 1.)
    p = clip(base+.5*r*((1-w)*g+w*local))
    return project(anchor, p) if arm == "bounded" else p


class Votes:
    """An ordinary new observation changes its source mean, not its vote count."""

    def __init__(self):
        self.rows = {}
        self.total = 0.

    def offset(self):
        return self.total/(len(self.rows)+6)

    def add(self, source, z):
        count, old = self.rows.get(source, (0, 0.))
        new = old+(z-old)/(count+1)
        self.total += new-old
        self.rows[source] = count+1, new

    def revise(self, source, old_z, new_z):
        count, mean = self.rows[source]
        change = (new_z-old_z)/count
        self.rows[source] = count, mean+change
        self.total += change


class Revisions:
    """For feeds with explicit event/revision IDs only. Never infer a correction."""
    def __init__(self, fit):
        self.fit = tuple(fit)
        self.global_votes = Votes()
        self.parts = [Votes() for _ in self.fit]
        self.events = {}

    def apply(self, event, version, source, part, label):
        for key in (event, source):
            if type(key) is not int and not (type(key) is str and key.strip()):
                raise ValueError("missing or ambiguous event/source ID")
        if (type(version) is not int or version < 1 or type(part) is not int
                or not 0 <= part < len(self.fit) or type(label) is not int or label not in (0, 1)):
            raise ValueError("invalid revision")
        row = version, source, part, label
        previous = self.events.get(event)
        z = label-self.fit[part]
        if previous is None:
            if version != 1:
                raise ValueError("missing original")
            self.global_votes.add(source, z)
            self.parts[part].add(source, z)
            outcome = "new"
        else:
            v, b, k, old = previous
            if (source, part) != (b, k):
                raise ValueError("changed event origin")
            if row == previous:
                return "duplicate"
            if version < v:
                return "stale"
            if version != v+1:
                raise ValueError("revision conflict or gap")
            for votes in (self.global_votes, self.parts[part]):
                votes.revise(source, old-self.fit[part], z)
            outcome = "replaced"
        self.events[event] = row
        return outcome


def score(history, arm, fit, *, trace=None):
    """Predict a minute atomically. Target labels are used only to score offers."""
    if arm not in ARMS:
        raise ValueError("unknown arm")
    joint = arm in JOINT
    ensemble = arm in ("uniform", "adaptive")
    use_g = joint or ensemble or arm == "global"
    use_l = joint or ensemble or arm == "local"
    use_q = ensemble or arm == "q"
    use_w = ensemble or arm == "window"
    global_votes = Votes() if use_g else None
    parts = [Votes() for _ in fit] if use_l else None
    recent = deque() if use_w else None
    risks = [.25]*4 if arm == "adaptive" else None
    raw = q = rolling = loss = 0.
    rows = scored = 0
    for targets, contexts in history:
        if targets:
            g = global_votes.offset() if use_g else 0.
            n = len(global_votes.rows) if use_g else 0
            errors = 0.
            details = [] if trace is not None else None
            for part, y in targets:
                base = fit[part]
                local = parts[part].offset() if use_l else 0.
                m = len(parts[part].rows) if use_l else 0
                if joint:
                    p = offer(arm, base, g, local, n, m)
                elif ensemble:
                    off = mix((g, local, q, rolling/(len(recent)+2)), arm, risks)
                    p = clip(base+off)
                elif arm == "item":
                    p = clip(base)
                elif arm == "q":
                    p = clip(base+q)
                elif arm == "window":
                    p = clip(base+rolling/(len(recent)+2))
                elif arm == "raw":
                    p = clip(base+raw/(rows+6))
                else:
                    p = clip(base+g+local)
                errors += (p-y)**2
                if trace is not None:
                    details.append((p, n, m, g, local))
            loss += errors/len(targets)
            scored += 1
            if trace is not None:
                trace.append(details)
        if arm == "item":
            continue
        if risks is not None:
            # Collect every expert offer before releasing this minute's first label.
            pending = []
            for _, part, y in contexts:
                values = global_votes.offset(), parts[part].offset(), q, rolling/(len(recent)+2)
                pending.append([(clip(fit[part]+v)-y)**2 for v in values])
            for errors in pending:
                for j, err in enumerate(errors):
                    risks[j] += (err-risks[j])/8
        for b, part, y in contexts:
            z = y-fit[part]
            if use_g:
                global_votes.add(b, z)
            if use_l:
                parts[part].add(b, z)
            if use_q:
                q = q_update(q, z)
            if use_w:
                if len(recent) == 8:
                    rolling -= recent.popleft()
                recent.append(z)
                rolling += z
            if arm == "raw":
                rows += 1
                raw += z
    if not scored:
        raise ValueError("no scored minute")
    return loss/scored
