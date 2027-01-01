"""Post-hoc cold-start replay. Outcomes never determine the current action.

Both original rules see the same center and receive the same shadow feedback.
Use the direct rule only until a scored shadow outcome becomes available.
All losses include the original probe and movement tariffs. No new cost claim.
"""
from collections import deque
from statistics import fmean
from typing import NamedTuple

from dmpm import virtual_memory as m
from research.round54.evaluate import summaries
from .reserve import charge


class _Event(NamedTuple):
    minute: int
    cold: float
    center: float
    direct: float
    virtual: float
    move: int
    veto: str
    reserve: float
    anchor_risk: float


def _trace(events, model, delayed):
    original = m.run(events, model, 'virtual', delayed=delayed, trace=True)
    direct = m.run(events, model, 'unconfirmed', delayed=delayed, trace=True)
    for event, v, u in zip(events[1:], original, direct, strict=True):
        # The count is known before prediction. In a day embargo it can stay
        # zero for multiple visits. Never branch on either arm's score.
        settled = v[5][0]
        selected = v if settled else u
        a, b, c, _, sign, _ = selected[4]
        if (v[4][:3] != u[4][:3] or v[5] != u[5] or
                (v[4][4] and v[4][4] != u[4][4])):
            raise ValueError('not a pure veto comparison')
        veto = ''
        if u[4][4] and not v[4][4]:
            veto = 'mature' if settled else 'cold'
        p, fee = selected[2], selected[1]
        yield _Event(event[0], selected[0]+fee, (c-event[2])**2,
                     u[0]+u[1], v[0]+v[1], sign, veto,
                     charge(p, c, fee), m.risk(p, a, b, fee))


def _risk(path, delayed):
    """Warning before each label, relative to the free center.

    All unsettled bets use worst-case loss. The warning does not veto an
    action. Keep this cumulative diagnostic separate from both raw anchors.
    """
    pending = deque()
    settled = reserved = actual = peak = 0.
    first_warning = crossing = None
    for i, t in enumerate(path):
        while pending and (not delayed or pending[0].minute//1440 < t.minute//1440):
            old = pending.popleft()
            reserved -= old.reserve
            settled += old.cold-old.center
        reserved += t.reserve
        if first_warning is None and settled+reserved > m.CAP+m.TOL:
            first_warning = i
        pending.append(t)
        actual += t.cold-t.center
        peak = max(peak, actual)
        if crossing is None and actual > m.CAP+m.TOL:
            crossing = i
    return first_warning, crossing, peak


def _summarize(panel, delayed):
    if not panel:
        return None
    paths = [path for _, path in panel]
    net = [fmean(t.cold for t in path) for path in paths]
    comparisons = {}
    for name in ('center', 'direct', 'virtual'):
        gaps = [fmean(t.cold-getattr(t, name) for t in path) for path in paths]
        by_school = {}
        for (school, _), gap in zip(panel, gaps, strict=True):
            by_school.setdefault(school, []).append(gap)
        comparisons[name] = dict(**summaries(gaps),
                                 school_mean=fmean(fmean(v) for v in by_school.values()),
                                 harmed=sum(v > m.TOL for v in gaps),
                                 improved=sum(v < -m.TOL for v in gaps))
    veto = {}
    for state in ('cold', 'mature'):
        # Positive = virtual avoided loss. Retain the full denominator even
        # for a person with no veto in this category.
        gains = [fmean(t.direct-t.virtual if t.veto == state else 0. for t in path)
                 for path in paths]
        veto[state] = dict(events=sum(t.veto == state for path in paths for t in path),
                           affected=sum(any(t.veto == state for t in path) for path in paths),
                           gain=fmean(gains))
    checks = [_risk(path, delayed) for path in paths]
    risk = dict(warned=sum(i is not None for i, _, _ in checks),
                crossed=sum(j is not None for _, j, _ in checks),
                warned_before_crossing_step=sum(i is not None and j is not None and i < j
                                                for i, j, _ in checks),
                warned_without_crossing=sum(i is not None and j is None for i, j, _ in checks),
                missed=sum(j is not None and (i is None or i > j) for i, j, _ in checks),
                highest_cumulative=max(peak for _, _, peak in checks),
                raw_anchor_breaches=sum(t.anchor_risk > m.CAP+m.TOL
                                        for path in paths for t in path))
    return dict(people=len(paths), schools=len({s for s, _ in panel}), net=summaries(net),
                actions=sum(abs(t.move) for path in paths for t in path),
                reached=sum(any(t.move for t in path) for path in paths),
                veto=veto, cold_minus=comparisons, prefix=risk)


def report(rows, model):
    """Return anonymous aggregates. Long-panel prefix risk starts at its own cut."""
    out = dict(status='PARTIAL', release='BLOCKED', exploratory=True)
    rows = tuple(rows)
    for delay, key, suffix in [(False, 'all', 'long'), (True, 'delayed', 'delayed_long')]:
        panel = [(school, list(_trace(events, model, delay))) for school, events in rows]
        out[key] = _summarize(panel, delay)
        out[suffix] = _summarize([(s, p[8:]) for s, p in panel if len(p) > 8], delay)
    return out
