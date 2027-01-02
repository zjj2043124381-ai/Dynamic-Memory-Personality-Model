"""R93 integer school factors for the frozen R81 logistic head.

Rows in this object are for internal analysis only. Deletion means a
counterfactual exclusion from a shared serving index. Nothing is erased.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from typing import NamedTuple

import numpy as np

from research.round81 import context

ARMS = ("raw_mixed", "raw_elsewhere", "raw_pool", "raw_sham", "logit")
SCALE = 10**9
TOL = 1e-12


def require(ok):
    if not ok:
        raise ValueError("R93 invariant failed")


def key(tag, value):
    return sha256(f"R93|{tag}|{value}".encode()).digest()


def residual(history, prior):
    count, right = Counter(), Counter()
    for raw, bit in history:
        k = tuple(raw)
        if type(bit) is not int or bit not in (0, 1):
            raise ValueError("nonbinary history")
        count[k] += 1
        right[k] += bit
    exact, grouped = {}, defaultdict(list)
    for k, n in count.items():
        # Half-up for the observed proportion, prior uses round-to-even.
        val = (2*right[k]*SCALE+n)//(2*n) - round(SCALE*prior.get(k, 0.5))
        exact[k] = val
        grouped[k[0]].append(val)
    return exact, {s: sum(v)//len(v) for s, v in grouped.items()}


def ballot(channels, keys):
    # Collapse each pupil to one signal per queried key. If their exact
    # residual is present it replaces, rather than augments, the broad vote.
    direct, broad = channels
    return np.array([(int(k[0] in broad), direct.get(k, broad.get(k[0], 0)))
                     for k in keys], dtype=np.int64)


class Event(NamedTuple):
    person: str
    version: int
    start: int
    end: int
    history: object


def versioned(events, tick):
    """Highest *effective* version, with no fallback on expiry.

    A future amendment has no present effect. On expiry its old, lower
    version cannot reappear. Conflicting retries are fatal.
    """
    highest, seen = {}, {}
    if type(tick) is not int or tick < 0:
        raise ValueError("bad query clock")
    for item in events:
        if (any(type(x) is not int for x in (item.start, item.end, item.version))
                or not 0 <= item.start < item.end or item.version < 1):
            raise ValueError("bad amendment")
        pair = item.person, item.version
        if seen.setdefault(pair, item) != item:
            raise ValueError("conflicting history versions")
        if item.start <= tick and (item.person not in highest or
                                   highest[item.person].version < item.version):
            highest[item.person] = item
    return {p: (v.history if tick < v.end else None) for p, v in highest.items()}


def nominations(peers, prior):
    """One school source and one event per school. Inputs exclude targets.

    Each scheduled candidate gets an injected reversal. Priority ranks the
    possible impact of checking that event using ONLY its currently visible
    (possibly damaged) history. Both potential bit values are assessed,
    without assuming the check will confirm corruption.
    """
    schools = defaultdict(list)
    for s, p, old in peers:
        if old:
            schools[s].append((p, old))
    selected = {}
    for s, people in schools.items():
        p, history = min(people, key=lambda row: key("source", row[0]))
        j = int.from_bytes(key("position", p)[:8], "big") % len(history)
        broken = flipped(history, j)
        impact = leverage(broken, j, prior, len(people))
        selected[s] = (p, j, impact)
    return selected


def flipped(history, position):
    k, bit = history[position]
    require(type(bit) is int and bit in (0, 1))
    return [*history[:position], [k, 1-bit], *history[position+1:]]


def leverage(visible_history, j, prior, contributors):
    # An observable upper proxy for the change to one school's shared
    # signal. Does not inspect target availability, frequencies or answers.
    k = tuple(visible_history[j][0])
    b0, s0 = residual(visible_history, prior)
    b1, s1 = residual(flipped(visible_history, j), prior)
    return (abs(b0[k]-b1[k])+abs(s0[k[0]]-s1[k[0]]))/(contributors+8)


class Projection:
    """Compile once. No outcome-dependent source, date or donor selection."""
    def __init__(self, data, models):
        require("peers" in data and bool(data["rows"]))
        self.rows = data["rows"]
        self.base = context.compile_model(models, "logit")
        self.prior = self.base.ref.prior
        self.source = nominations(data["peers"], self.prior)
        ids = {s for s, _, _ in data["peers"]}
        require(all(type(s) is int and s > 0 for s in ids))
        self.order = sorted(ids, key=lambda s: sha256(f"R81|school|{s}".encode()).digest())
        self.loc = {s: i for i, s in enumerate(self.order)}
        keys = sorted({tuple(q[0]) for row in self.rows for q in row[4]})
        self.keys = keys
        address = {k: j for j, k in enumerate(keys)}
        self.members = {}
        self.votes = {}
        self.cardinality = Counter()
        self.groups = np.zeros((len(ids), len(keys), 2), dtype=np.int64)
        for s, p, h in data["peers"]:
            require(p not in self.members)
            self.members[p] = (s, h)
            b = ballot(residual(h, self.prior), keys)
            self.votes[p] = b
            self.groups[self.loc[s]] += b
            self.cardinality[s] += 1
        self.total = self.groups.sum(axis=0)

        group, widths, own, refs, ks, lengths, people = [], [], [], [], [], [], []
        labels = []
        for s, p, fold, h, goals in self.rows:
            require((s, h) == self.members[p] and len(goals) > 0)
            group.append(self.loc[s])
            people.append(p)
            lengths.append(len(goals))
            distinct = Counter(k[0] for k in residual(h, self.prior)[0])
            row_without_y = (s, p, fold, h, [[k] for k, _ in goals])
            refs.extend(context.forecasts(row_without_y, self.base))
            for k, y in goals:
                idx = address[tuple(k)]
                ks.append(idx)
                widths.append(distinct[k[0]])
                own.append(self.votes[p][idx])
                require(type(y) is int and y in (0, 1))
                labels.append(y)
        require(len(people) == len(set(people)))
        self.people = people
        self.row_id = {p: i for i, p in enumerate(people)}
        self.person_school = np.array(group)
        self.lengths = np.array(lengths)
        self.person = np.repeat(np.arange(len(people)), lengths)
        self.school = self.person_school[self.person]
        self.key = np.array(ks)
        self.self_votes = np.array(own)
        self.width = 4+np.array(widths)
        self.anchor, self.target = np.array(refs), np.array(labels)
        self.cut = np.cumsum([0]+lengths[:-1])
        self.initial = self.counterfactual()
        self.losses = {arm: self.score(x) for arm, x in self.initial.items()}

    def score(self, pred):
        return np.add.reduceat((pred-self.target)**2, self.cut)/self.lengths

    def update(self, revisions):
        """Apply deltas relative to original votes, never edit the original frame."""
        groups, total = self.groups.copy(), self.total.copy()
        counts = self.cardinality.copy()
        for p, fresh in revisions.items():
            s, old = self.members[p]
            if fresh is None:
                counts[s] -= 1
                change = -self.votes[p]
            else:
                change = ballot(residual(fresh, self.prior), self.keys)-self.votes[p]
            groups[self.loc[s]] += change
            total += change
        require(np.array_equal(total, groups.sum(axis=0)) and (groups[:, :, 0] >= 0).all())
        return groups, total, {s for s, n in counts.items() if n == 0}

    def _predict(self, counts, sums):
        adjustment = (4*sums)/(self.width*(counts+8)*SCALE)
        return np.clip(self.anchor+np.clip(adjustment, -.05, .05), .01, .99)

    def counterfactual(self, *, omit=None, revisions=None):
        """Compare ONLY untouched receiving people. Caller must mask every
        dropped school and every amended profile, for all five arms.
        """
        if omit is not None and revisions is not None:
            raise ValueError("choose one intervention")
        if revisions is not None:
            groups, total, removed = self.update(revisions)
        elif omit is not None:
            groups, removed = self.groups, {omit}
            total = self.total - self.groups[self.loc[omit]]
        else:
            groups, total, removed = self.groups, self.total, set()
        # The removed school is ignored by all downstream masks; the old
        # self terms at affected addresses are undefined and never scored.
        donors = [self.loc[s] for s in self.order if s not in removed]
        school = groups[self.school, self.key]
        out = dict(logit=self.anchor)
        if omit is not None:
            out["raw_mixed"] = self.initial["raw_mixed"]
        else:
            a = school-self.self_votes
            out["raw_mixed"] = self._predict(a[:, 0], a[:, 1])
        a = total[self.key]
        for name, own in (("raw_pool", self.self_votes), ("raw_elsewhere", school)):
            v = a-own
            if omit is not None and name == "raw_elsewhere":
                v[self.school == self.loc[omit]] = 0
            out[name] = self._predict(v[:, 0], v[:, 1])
        if len(donors) <= 1:
            out["raw_sham"] = self.anchor
        else:
            following = np.zeros(len(self.order), dtype=int)
            following[donors] = donors[1:]+donors[:1]
            v = groups[following[self.school], self.key]
            out["raw_sham"] = self._predict(v[:, 0], v[:, 1])
        return out

    def removal(self, *, omit=None, revisions=None):
        if omit is not None:
            keep = self.person_school != self.loc[omit]
        else:
            require(revisions is not None)
            keep = np.ones(len(self.people), dtype=bool)
            for person in revisions:
                if person in self.row_id:
                    keep[self.row_id[person]] = False
        require(bool(keep.any()))
        return keep
