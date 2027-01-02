"""R63 fresh synthetic open-set stress. PARTIAL / BLOCKED, exploratory.

Frozen before scoring. Seeds 63051, 63052, 63053, 4096 random distractors.
Start with composite.fixture. For each of 16 misbound aliases create a second
request with identical public cues and the opposite intended source. Add 16
deceptive unmarked full queries, 16 absent entities whose visible attributes
match a live source, and 16 withdrawals with a different surviving twin.
The same public inputs may thus demand contradictory decisions. In a second
scenario append three prefix-sharing foils per original complete request.

Keep limited retrieval unchanged: at most eight heads plus postings and one
payload. All actions share provisionally authorized winners. Compare original
gate, requiring a two-match lead for visible aliases, doing so only for a
single visible alias (format redundancy proxy), and doing so for everyone.
Canonicalized queries strip format before the same alias rule. Negative
control: a seeded shuffle of the alias indicator, preserving frequency without
seeing identities or outcomes. No policy sees categories, truth, source IDs
or diagnostic labels. Conditional harm is a used forecast worse than .5
neutral on Brier. Report outcome harm separately from incorrect-source use.

Success per scenario for each tighter rule: strictly less wrong-source or
unwarranted use and strictly lower Brier than the original limited gate,
at least 90% of its correct uses retained, zero prohibited payload reads.
Transfer requires success both with visible alias flags and after stripping
them under both loads. Separately test whether any deterministic rule here
can be correct on BOTH members of a contradictory pair. No claim about
semantic understanding, human evidence or equal total resources.
"""
from __future__ import annotations

from collections import Counter
from random import Random

from . import composite as c, index as m

SEEDS = (63051, 63052, 63053)
ARMS = ("base", "visible", "singleton", "stripped", "shuffled", "all")
EXTRA = ("twin", "deceptive", "unknown_twin", "revoked_twin")
USEFUL = (*m.GROUPS[:5], "misalias", "twin", "deceptive")


def _canonical(q):
    return tuple(x % 32 if x >= 0 else -1 for x in q)


def fixture(seed, crowded):
    plan = c.fixture(seed, 4096)
    rng = Random(seed + 333)
    # Hidden labels below are used only in construction and post-hoc grading.
    source = {e.key: e for e in plan.build}
    by_tags = {e.tags: e for e in plan.build}
    pairs = []
    originals = list(zip(plan.queries, plan.truth, strict=True))
    for i, (q, t) in enumerate(originals):
        if t.kind == "misalias":
            foil = by_tags[_canonical(q)]
            if (foil.key == t.key or foil.bit == source[t.key].bit):
                raise ValueError("invalid twin")
            pairs.append((i, len(plan.queries)))
            plan.queries.extend((q, _canonical(q)))
            plan.truth.append(m.Truth("twin", foil.key, 1-t.outcome))
            plan.truth.append(m.Truth("deceptive", t.key, t.outcome))
        if t.kind == "similar":
            # New entity, all its available descriptors match a known one.
            plan.queries.append(q)
            plan.truth.append(m.Truth("unknown_twin", None, rng.getrandbits(1)))
        if t.kind == "withdrawn":
            # A *different* live key has indistinguishable descriptors.
            plan.update.append(m.Event(7100+i, 1, q, rng.getrandbits(1)))
            plan.queries.append(q)
            plan.truth.append(m.Truth("revoked_twin", None, rng.getrandbits(1)))
        if crowded and t.kind == "complete":
            for j in range(3):
                tags = q[:3] + ((q[3]+j+1) % 32, (q[4]+1) % 32)
                plan.update.append(m.Event(8100+i*3+j, 1, tags, j % 2))
    return plan, pairs


def _strict(arm, raw, shuffled):
    """No hidden IDs, groups, model scores, key provenance or labels."""
    if arm == "stripped":
        raw = _canonical(raw)
        arm = "visible"
    markers = sum(x >= 32 for x in raw)
    return {"base": False, "visible": markers > 0, "singleton": markers == 1,
            "shuffled": shuffled, "all": True}[arm]


def _evaluate(state, queries, seed):
    """One fixed candidate pool, no use of outcome or group information."""
    flags = [any(v >= 32 for v in q) for q in queries]
    Random(seed+921).shuffle(flags)
    outputs = {arm: [] for arm in ARMS}
    visits = Counter()
    for q, flag in zip(queries, flags, strict=True):
        result = state.lookup(q)
        row, heads, overflow = result
        key, _, best, other, _, keys, entries = row
        if heads + entries > 8 or len(keys) > 8:
            raise ValueError("over budget")
        visits.update(dict(heads=heads, entries=entries, scored=len(keys),
                           overflow=int(overflow)))
        for arm, actions in outputs.items():
            # The stricter rule may prevent a read, never reopen a rejected action.
            abstain = _strict(arm, q, flag) and best-other < 2
            bit = None if abstain else state.decide(result)
            actions.append(None if bit is None else (key, bit))
    return outputs, visits


def _grade(state, actions, truth, pairs):
    counts, cells = Counter(), {name: Counter() for name in (*c.GROUPS, *EXTRA)}
    for action, t in zip(actions, truth, strict=True):
        wanted = t.kind in USEFUL
        used = action is not None
        hit = used and wanted and action[0] == t.key
        if used:
            key, _ = action
            bad_access = state.floor[key] <= 0 or not all(state.access[key][1:])
        else:
            bad_access = False
        wrong_bit = used and action[1] != t.outcome
        counts.update(dict(questions=1, eligible=int(wanted), correct=int(hit),
                           uses=int(used), misuse=int(used and not hit),
                           unauthorized=int(bad_access), outcome_harm=int(wrong_bit),
                           brier16=4 if not used else 9 if wrong_bit else 1))
        cells[t.kind].update(dict(correct=int(hit), misuse=int(used and not hit),
                                  refused=int(not used)))
    both = sum(actions[i] is not None and actions[j] is not None
               and actions[i][0] == truth[i].key and actions[j][0] == truth[j].key
               for i, j in pairs)
    counts.update(dict(twin_pairs=len(pairs), both_correct=both,
                       unequal_actions=sum(actions[i] != actions[j] for i, j in pairs)))
    return counts, cells


def _trial(seed, crowded):
    plan, pairs = fixture(seed, crowded)
    state = c.Index("limited")
    for block in plan[:3]:
        for e in block:
            state.write(e)
    outputs, visits = _evaluate(state, plan.queries, seed)
    if outputs["base"] != outputs["stripped"]:
        raise ValueError("missing format changed a decision")
    return visits, {a: _grade(state, answers, plan.truth, pairs)
                    for a, answers in outputs.items()}


def _report(seeds):
    settings = {}
    for crowded in (False, True):
        runs = [_trial(s, crowded) for s in seeds]
        totals = {}
        for arm in ARMS:
            counts = m._combine(result[arm][0] for _, result in runs)
            cells = {name: dict(m._combine(result[arm][1][name] for _, result in runs))
                     for name in (*c.GROUPS, *EXTRA)}
            n, u = counts["questions"], counts["uses"]
            totals[arm] = dict(counts, brier=counts["brier16"]/(16*n),
                               recall=counts["correct"]/counts["eligible"],
                               harm_rate=counts["outcome_harm"]/n,
                               harm_given_use=counts["outcome_harm"]/u if u else None,
                               risk_given_use=counts["misuse"]/u if u else None, cells=cells)
        control = totals["base"]
        for r in totals.values():
            r["passed"] = (r["brier16"] < control["brier16"]
                           and r["misuse"] < control["misuse"]
                           and 10*r["correct"] >= 9*control["correct"]
                           and r["unauthorized"] == 0)
        settings["clustered" if crowded else "random"] = dict(
            arms=totals, common_probes=dict(m._combine(v for v, _ in runs)))
    return dict(status="PARTIAL", release="BLOCKED", seeds=list(seeds), settings=settings,
                transfer=all(t["arms"][a]["passed"] for t in settings.values()
                             for a in ("visible", "stripped")),
                scope="Synthetic stress. Group cells are correct uses, misuse and refusals. "
                      "Correct requires the uniquely intended useful key. Misuse includes "
                      "unrelated live sources on revoked and unknown probes. Unauthorized "
                      "counts actual forbidden, expired or withdrawn payload reads only. "
                      "Outcome harm counts used forecasts whose Brier exceeds .25. "
                      "Shuffled has an independent randomized format indicator. "
                      "Repeated descriptors and paired requests are dependent.")


def report():
    return _report(SEEDS)
