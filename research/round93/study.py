"""Read-only R81 propagation stress. Releases contain aggregates only."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from dmpm.activation_cost import encode
from research.round50.source import read
from research.round81 import context, study as old, verify
from .index import ARMS, TOL, Event, Projection, flipped, key, require, versioned

PACKETS = {
    "AUS": "cc8f84b2694bc2bc598617148def089d55a1040f14943c5de7f3f5054ae4ff7c",
    "TUR": "c8e3f09c73c3ef1c68646a88108ae09e13f042ad08d920e73d3e086a043612bc",
    "NOR": "78e462465a5cfef40b4ac7ed7536451350193d05fc9d3e69e6d3ccec231d6304",
}
EPS = 1e-14
PAIR = tuple(combinations(ARMS, 2))


def tail(v):
    n, rem = divmod(v.size, 20)
    u = np.partition(-v, n)
    return -float(20*u[:n].sum()+rem*u[n])/v.size


def compare(a, b):
    v = a-b
    require(v.size and np.isfinite(v).all())
    return dict(n=v.size, delta=float(v.mean()), harmed=int((v > EPS).sum()),
                helped=int((v < -EPS).sum()), worst=float(v.max()), cvar05=tail(v))


def full_check(data, models, proj, *, omit=None, revisions=None):
    """Independently filter original public projection, rebuild R81 from scratch."""
    changes = revisions or {}
    kept = [r for r in data["rows"] if r[0] != omit and r[1] not in changes]
    peers = [[s, p, changes.get(p, h)] for s, p, h in data["peers"]
             if s != omit and not (p in changes and changes[p] is None)]
    new = dict(data, rows=kept, peers=peers)
    flag = np.array([s != omit and p not in changes for s, p, *_ in data["rows"]])
    if omit is not None or changes:
        require(np.array_equal(flag, proj.removal(omit=omit, revisions=revisions)))
    fast = proj.counterfactual(omit=omit, revisions=revisions)
    maximum = 0.
    for arm in ARMS:
        model = context.compile_model(models, arm, data=new)
        predictions = np.fromiter((x for row in kept for x in context.forecasts(row, model)), float)
        indices = flag[proj.person]
        gap = float(np.abs(predictions-fast[arm][indices]).max())
        exact = np.add.reduceat((predictions-proj.target[indices])**2,
                                np.cumsum(np.r_[0, proj.lengths[flag][:-1]]))/proj.lengths[flag]
        error = float(np.abs(exact-proj.score(fast[arm])[flag]).max())
        maximum = max(maximum, gap, error)
    require(maximum <= TOL)
    return dict(max_error=maximum, comparisons=int(flag[proj.person].sum())*len(ARMS))


class Impact:
    """Never export event IDs, person-level values or small subgroup scores."""
    def __init__(self, people):
        self.all = np.zeros(people, dtype=bool)
        self.records = Counter()
        self.worst = []
        self.tails = []
        self.averages = []

    def add(self, proj, before, after, arm, keep, local):
        visible = np.abs(after[arm]-proj.initial[arm]) > EPS
        moved = np.logical_or.reduceat(visible, proj.cut) & keep
        delta = proj.score(after[arm])-before
        pairs = delta[keep]
        self.all |= moved
        self.records.update(dict(eligible_pairs=int(keep.sum()), moved_pairs=int(moved.sum()),
                                 changed_loss=int((np.abs(pairs) > EPS).sum()),
                                 moved_queries=int(np.count_nonzero(visible & keep[proj.person])),
                                 local_moves=int(np.count_nonzero(moved & local)),
                                 remote_moves=int(np.count_nonzero(moved & ~local)),
                                 harmed=int((pairs > EPS).sum()), helped=int((pairs < -EPS).sum())))
        self.tails.append(tail(pairs))
        self.worst.append(float(pairs.max()))
        self.averages.append(float(pairs.mean()))
        return moved

    def public(self):
        return dict(self.records, unique_moved=int(self.all.sum()), worst_pair=max(self.worst),
                    worst_cvar05=max(self.tails), mean_of_deltas=float(np.mean(self.averages)),
                    largest_abs_delta=max(map(abs, self.averages)))


def sweep(proj, schools, *, source=False):
    """Delete each specified whole school, or a nominated individual only."""
    size = len(proj.people)
    impacts = {a: Impact(size) for a in ARMS}
    diffs = {pair: [] for pair in PAIR}
    index_only, schools_changed = 0, 0
    for s in schools:
        mask = proj.person_school == proj.loc[s]
        event = dict(revisions={proj.source[s][0]: None}) if source else dict(omit=s)
        keep = proj.removal(**event)
        new = proj.counterfactual(**event)
        index_only += int(keep.all())
        mu, v = {}, {}
        for a in ARMS:
            before = proj.losses[a]
            hit = impacts[a].add(proj, before, new, a, keep, mask)
            if a == "logit" or (a == "raw_mixed" and not source):
                require(not hit.any())
            if source and a == "raw_mixed":
                require(not hit[~mask].any())
            if source and a == "raw_elsewhere":
                require(not hit[mask].any())
            if a == "raw_sham":
                prev = (proj.loc[s]-1) % len(proj.order)
                require(not hit[proj.person_school != prev].any())
                schools_changed += int(hit.any())
            mu[a] = float(before[keep].mean())
            v[a] = float(proj.score(new[a])[keep].mean())
        for a, b in PAIR:
            diffs[a, b].append((mu[a]-mu[b], v[a]-v[b]))

    def summary(pairs):
        before, after = np.asarray(pairs).T
        reversal = ((before > EPS) & (after < -EPS)) | ((before < -EPS) & (after > EPS))
        return dict(frozen_worst=float(before.max()), rebuilt_worst=float(after.max()),
                    frozen_negative=int((before < -EPS).sum()), rebuilt_negative=int((after < -EPS).sum()),
                    reversal=int(reversal.sum()), max_shift=float(np.abs(after-before).max()),
                    sign_gate_flip=bool((before.max() < 0) != (after.max() < 0)))

    return dict(trials=len(schools), without_scored_removal=index_only,
                sham_changed_scenarios=schools_changed,
                routes={a: item.public() for a, item in impacts.items()},
                contrasts={a+"-"+b: summary(v) for (a, b), v in diffs.items()})


def schedules(proj):
    """Precommit independent of targets. First select incoming edits, then
    rank which incorrect historical version to correct. No test outcomes.
    """
    n = len(proj.source)//4
    require(n > 0)
    high = sorted(proj.source, key=lambda s: (-proj.source[s][2], key("tie", s)))[:n]
    blind = sorted(proj.source, key=lambda s: key("blind", s))[:n]
    errors, revisions = [], {}
    for s, (p, j, _) in proj.source.items():
        clean = proj.members[p][1]
        errors.append(Event(p, 1, 0, 4, flipped(clean, j)))
        revisions[s] = Event(p, 2, 1, 2, clean)
    prior = [revisions[s] for s in high]
    sample = [revisions[s] for s in blind]
    changed = versioned(errors, 0)
    require(changed == versioned(prior+errors, 0))
    repair = versioned(prior+errors+prior, 1)
    require(repair == versioned(errors+prior, 1))
    end = versioned(prior+errors, 2)
    require(all(end[proj.source[s][0]] is None for s in high))
    complete = versioned(errors+list(revisions.values()), 1)
    plans = dict(damaged=changed, priority=repair, blind=versioned(errors+sample, 1),
                 expired=end, restored=complete)
    require(len({frozenset(z) for z in plans.values()}) == 1)
    return plans, n, len(set(high) & set(blind))


def randomization(broken, restored, target, source_index, schools, budget):
    """Exact SRSWOR expectation for one-donor arms only.

    A receiving pupil is changed by at most one candidate. Sample a fixed
    number of schools uniformly. Variance depends on the coupled school
    totals; tail loss is over a random allocation *and* a random pupil.
    """
    require(0 < budget < schools and len(target) > 0)
    require(np.all((0 <= source_index) & (source_index < schools)))
    require(np.all((broken == target) | (restored == target)))
    delta = (target-broken, target-restored)
    joined = np.concatenate(delta)
    mass = np.repeat(np.array([schools-budget, budget], dtype=np.int64), len(target))
    order = np.argsort(-joined)
    total = int(mass.sum())
    consumed = np.minimum(total, np.cumsum(mass[order])*20)
    tail_mass = np.diff(consumed, prepend=0)
    means = np.bincount(source_index, weights=restored-broken, minlength=schools)/len(target)
    variance = budget*(1-budget/schools)*np.var(means, ddof=1)
    return dict(mean=float(np.sum(mass*joined)/total), variance_of_mean=float(variance),
                prob_harmed=float(mass[joined > EPS].sum()/total),
                prob_helped=float(mass[joined < -EPS].sum()/total),
                paired_tail05=float(np.sum(joined[order]*tail_mass)/total))


def repair(proj):
    versions, budget, overlap = schedules(proj)
    keep = proj.removal(revisions=versions["damaged"])
    scores = {}
    for label, changes in versions.items():
        x = proj.counterfactual(revisions=changes)
        scores[label] = {a: proj.score(x[a])[keep] for a in ARMS}
    for a in ARMS:
        require(np.array_equal(scores["restored"][a], proj.losses[a][keep]))
        for label in scores:
            require(np.array_equal(scores["restored"]["logit"], scores[label]["logit"]))
    pairs = (("damaged", "restored"), ("priority", "damaged"), ("blind", "damaged"),
             ("priority", "blind"), ("expired", "priority"), ("restored", "priority"))
    # A donor with no historical events is not eligible for a correction.
    correspondence = {proj.loc[s]: j for j, s in enumerate(proj.source)}
    exact = {}
    if len(correspondence) == len(proj.order):
        for arm, shift in (("raw_mixed", 0), ("raw_sham", 1)):
            idx = np.array([correspondence[(s+shift) % len(proj.order)] for s in proj.person_school[keep]])
            exact[arm] = randomization(scores["damaged"][arm], scores["restored"][arm],
                                       scores["priority"][arm], idx, len(correspondence), budget)
    return dict(events=len(versions["damaged"]), slots=budget, common=overlap, exact_random=exact,
                fixed_receivers=int(keep.sum()), relative={
                    x+"-"+y: {a: compare(scores[x][a], scores[y][a]) for a in ARMS}
                    for x, y in pairs})


def analyze(data, models, old_report=None):
    p = Projection(data, models)
    # Draws depend on historical roster membership alone.
    order = sorted(p.order, key=lambda s: key("rebuild", s))
    group = [s for s in order if s in p.source]
    require(len(group) >= 4)
    before = full_check(data, models, p)
    old_counts = {a: float(x.mean()) for a, x in p.losses.items()}
    school = sweep(p, p.order)
    audits = [before]
    for s in order[:2]:
        audits.append(full_check(data, models, p, omit=s))
    checks = group[:min(32, len(group))]
    one = sweep(p, checks, source=True)
    audits.append(full_check(data, models, p, revisions={p.source[checks[0]][0]: None}))
    versions, _, _ = schedules(p)
    for label in ("priority", "expired"):
        audits.append(full_check(data, models, p, revisions=versions[label]))
    if old_report is not None:
        for a in ARMS:
            require(abs(old_report["arms"][a]["mean"]-old_counts[a]) <= TOL)
            if a != "raw_mixed":
                prior = old_report["gates"][a]["contrast"]["worst_deletion"]
                require(abs(school["contrasts"]["raw_mixed-"+a]["frozen_worst"]-prior) <= TOL)
    return dict(observed=old_counts, school=school, source=one, corrections=repair(p),
                checks=dict(full_builds=len(audits), max_error=max(row["max_error"] for row in audits),
                            predictions=sum(row["comparisons"] for row in audits)),
                counts=dict(people=len(p.rows), pool=len(p.members), questions=len(p.key),
                            schools=len(p.order), keys=len(p.keys)))


def report(folder):
    """Use the directory containing r81/dev and r81/{AUS,TUR,NOR}."""
    root = Path(folder)/"r81"
    models = old.fit(root/"dev")["models"]["1"]
    require(sha256(encode(models)).hexdigest() ==
            "f9bbac55478f18626ee728e8523617b23ea4ce9b67df2b1ca097812350b66614")
    frozen = verify.archive.load("results")["panels"]
    panels = {}
    for name, expected in PACKETS.items():
        meta, packet = read(root/name, "test")
        require(meta["sha256"] == expected)
        panels[name] = analyze(packet, models, frozen[name])
    return dict(status="PARTIAL", release="BLOCKED", strict_cost=False, reused_outcomes=True,
                chronology_observed=False, panels=panels)
