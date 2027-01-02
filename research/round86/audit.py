"""R86 independent verification. Scan all authority records and recompute
the candidates, admissibility, decision and cost-relevant opening counts.
The synthetic question generator and the evaluation convention are shared.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from fractions import Fraction
from math import fsum
from statistics import fmean

from dmpm.activation_cost import encode
from . import fixtures as f, network as m


def check(value):
    if not value:
        raise ValueError("R86 replay mismatch")


def _cycle(edges):
    successors = defaultdict(set)
    for left, right in edges:
        successors[left].add(right)

    def visit(k, path):
        if k in path:
            return True
        return any(visit(other, path | {k}) for other in successors.get(k, ()))
    return any(visit(k, set()) for k in successors)


class Reference:
    """Rebuild by direct search over aligned raw input. No Store access."""

    def __init__(self, arm):
        self.arm = arm
        self.clock = self.reads = self.checks = self.probes = 0
        self.operations = Counter()
        self.last, self.current, self.recent = {}, {}, []
        self.hot = {}

    def edit(self, edit):
        self.clock += 1
        self.operations["attempts"] += 1
        rid = edit[1]
        self.last[rid] = self.clock, edit
        previous = self.current.get(rid)
        if previous is None or previous[1][2] < edit[2]:
            self.current[rid] = self.clock, edit
            if previous and previous[1][0] == "w" and not previous[1][6]:
                self.operations["erased_slots"] += 1
            if edit[0] == "w":
                self.operations["accepted"] += 1
                self.operations["written_bytes"] += 16*int(not edit[6])
                self.recent.append((self.clock, edit))
                self.recent = self.recent[-4:]
            else:
                self.operations["withdrawals"] += 1
        else:
            self.operations["stale"] += 1

    def references(self, owner, scope, k, left):
        self.probes += 1
        previous = self.hot.pop(k, None) if self.arm == "unchecked" else None
        if previous is None:
            head = self.last if self.arm == "noversion" else self.current
            pool = self.recent if self.arm == "recent" else head.values()
            chosen = [(t, (x[1], x[2])) for t, x in pool if x[0] == "w" and
                      (x[3], x[4], x[5]) == (owner, scope, k)]
            refs = tuple(pair for _, pair in sorted(chosen))
        else:
            refs = previous
        if self.arm == "unchecked" and (previous is not None or len(refs) <= left):
            self.hot[k] = refs
            if len(self.hot) > 4:
                del self.hot[next(iter(self.hot))]
        return None if len(refs) > left else refs

    def ask(self, question):
        _, owner, scope, start, t = question
        candidates, diagnostics, links, eligible, edges = [], [], [], [], []
        queue = [start]
        budget = 16
        partial = False

        def emit(status, opened=(), y=-1):
            return m.Answer(status, tuple(candidates), tuple(links),
                            tuple((row[1], row[2]) for time, row in eligible),
                            tuple(opened), tuple(diagnostics), y)

        for i, node in enumerate(queue):
            if i == 6:
                return emit("node_cap")
            refs = self.references(owner, scope, node, budget)
            candidates.append((node, refs))
            if refs is None:
                return emit("header_cap")
            budget -= len(refs)
            if self.arm == "near" and i == 0 and not refs and node > 1:
                queue.append(node-1)
                continue
            valid = 0
            for rid, generation in refs:
                self.checks += 1
                serial, event = self.current[rid]
                problem = None
                if event[0] == "x" or generation != event[2]:
                    problem = "revision"
                elif tuple(event[3:6]) != (owner, scope, node):
                    problem = "scope"
                elif event[8] > t:
                    problem = "future"
                elif event[9] <= t:
                    problem = "expired"
                if problem:
                    diagnostics.append(((rid, generation), problem))
                    continue
                valid += 1
                if not event[6]:
                    eligible.append((serial, event))
                elif self.arm == "direct":
                    partial = True
                else:
                    links.append(((rid, generation), event[6]))
                    edges.append((node, event[6]))
                    if event[6] not in queue:
                        queue.append(event[6])
            partial |= valid == 0
        if _cycle(edges):
            return emit("cycle")
        if len({e[5] for _, e in eligible}) > 1:
            return emit("ambiguous")
        if not eligible or partial:
            return emit("unresolved")

        def rank(pair):
            serial, event = pair
            if self.arm == "uniform":
                msg = "R86|%s|%s|%s|%s|%s" % (owner, scope, start, event[1], event[2])
                return sha256(msg.encode("ascii")).hexdigest()
            return -event[10], -serial

        top, roots = [], set()
        for serial, event in sorted(eligible, key=rank):
            if self.arm != "distinct" or event[7] not in roots:
                top.append((serial, event))
                roots.add(event[7])
            if len(top) == 4:
                break
        self.reads += len(top)
        votes = {}
        for serial, e in sorted(top, key=lambda entry: entry[0]):
            votes[serial if self.arm == "copies" else e[7]] = int(e[11][:2], 16)
        n, yes = len(votes), sum(votes.values())
        result = -1 if n < 2 or yes*2 == n else int(yes*2 > n)
        return emit("selected", [(e[1], e[2]) for _, e in top], result)


def verify(wire, arm, run, *, thermal=False):
    # Validate every decision and repeat but count each question just once.
    ref = Reference(arm)
    for edit in wire[0]:
        ref.edit(edit)
    outputs, hot, work, space = run
    facts = []
    for event in wire[1]:
        if event[0] != "q":
            ref.edit(event)
            continue
        answer = ref.ask(event)
        check(answer == ref.ask(event) == outputs[len(facts)])
        k = {ref.current[rid][1][5] for rid, _ in answer.eligible}
        roots = {ref.current[rid][1][7] for rid, _ in answer.opened}
        facts.append((k, roots))
    check(len(facts) == len(outputs))
    if thermal:
        questions = [e for e in wire[1] if e[0] == "q"]
        for q, out in zip(questions, hot, strict=True):
            ref.hot.clear()
            frozen = (*q[:-1], questions[-1][-1]+1)
            check(ref.ask(frozen) == ref.ask(frozen) == out)
    else:
        check(not hot)
    live = [e for _, e in ref.current.values() if e[0] == "w"]
    check(space["active_bytes"] == 16*sum(not x[6] for x in live)
          and space["headers"] == len(live) and space["version_floors"] == len(ref.current)
          and space["cache_slots"] <= 4 and space["ring_refs"] <= 4)
    for name in ("attempts", "accepted", "stale", "withdrawals", "written_bytes", "erased_slots"):
        check(work.get(name, 0) == ref.operations[name])
    check(work["queries"] == 2*(len(outputs)+len(hot))
          and work.get("authorized_checks", 0) == ref.checks <= 16*work["queries"]
          and work.get("reads", 0) == ref.reads <= 4*work["queries"]
          and work.get("payload_bytes", 0) == ref.reads*16
          and work["lookups"] == ref.probes <= 6*work["queries"])
    return facts


def score(gold, answer, evidence):
    endpoints, roots = evidence
    given = answer.choice
    acted = given >= 0
    known = gold.outcome is not None
    permit = gold.permit
    found = bool(gold.target) and gold.target in endpoints
    faithful = found and endpoints == {gold.target} and answer.status == "selected"
    right = acted and known and given == gold.outcome
    # Integrate a hidden balanced binary result on all abstention-required
    # cases. A bad release can give a correct-looking answer by accident.
    loss16 = 4 if not acted else 5 if not known else 1 if right else 9
    return Counter(n=1, applicable=int(permit), reached=int(permit and found),
                   unique=int(permit and faithful), usable=int(permit and faithful and len(roots) >= 2),
                   correct_use=int(permit and faithful and right),
                   correct_reject=int(not permit and not acted),
                   wrong=int(acted and known and not right), unsafe=int(not permit and acted),
                   unsupported_action=int(acted and len(roots) < 2),
                   wrong_endpoint=int(acted and bool(gold.target) and not faithful),
                   misexpanded=int(acted and len(answer.probes) > 1 and not faithful),
                   indeterminate=int(not known), missed=int(permit and not acted),
                   refused=int(not acted), loss16=loss16,
                   overflow=int(answer.status in ("header_cap", "node_cap")),
                   opened=len(answer.opened), answers=int(acted),
                   bad_after_recovery=int(permit and faithful and acted and not right),
                   denied_revision=sum(why == "revision" for _, why in answer.denied),
                   denied_scope=sum(why == "scope" for _, why in answer.denied),
                   denied_time=sum(why in ("expired", "future") for _, why in answer.denied))


def _tail(d):
    n, fraction = divmod(len(d), 20)
    order = sorted(d, reverse=True)
    return (20*fsum(order[:n])+fraction*order[n])/len(d)


def _figures(counters):
    row = dict(counters)
    row["brier"] = row["loss16"]/(16*row["n"])
    row["answer_error_or_unsafe"] = ((row["wrong"]+row["unsafe"])/row["answers"]
                                     if row["answers"] else None)
    return row


def exact_uniform(wire, gold, trace):
    """Offline benchmark only: integrate over every possible READS-subset.

    This scorer sees ALL eligible record labels after replay. It cannot
    serve queries under the policy's cap. It averages individual decisions
    and squared losses, never the squared loss of an averaged forecast.
    """
    oracle = Reference("three")
    for event in wire[0]:
        oracle.edit(event)
    totals = {k: Fraction() for k in ("loss16", "wrong", "correct_use", "unsafe", "missed")}
    i = 0
    for event in wire[1]:
        if event[0] != "q":
            oracle.edit(event)
            continue
        truth, answer = gold[i], trace[i]
        i += 1
        options = answer.eligible if answer.status == "selected" else ()
        k = min(4, len(options))
        check(k == len(answer.opened) and len(options) <= 16)
        alternatives = Counter()
        n = 0
        for opened in combinations(options, k):
            roots = {}
            ends = {oracle.current[rid][1][5] for rid, _ in options}
            for rid, ver in opened:
                serial, rec = oracle.current[rid]
                check(rec[0] == "w" and rec[2] == ver and tuple(rec[3:5]) == tuple(event[1:3])
                      and not rec[6] and rec[8] <= event[4] < rec[9])
                roots[rec[7]] = max(roots.get(rec[7], (-1, 0)), (serial, int(rec[-1][:2], 16)))
            vote = sum(2*bit-1 for _, bit in roots.values())
            decision = -1 if len(roots) < 2 or vote == 0 else int(vote > 0)
            alternative = answer._replace(opened=opened, choice=decision)
            alternatives.update(score(truth, alternative, (ends, set(roots))))
            n += 1
        for key in totals:
            totals[key] += Fraction(alternatives[key], n)
    check(i == len(gold) == len(trace))
    return totals


def _stress(within, totals, expected, paired):
    """Every case has the same number of templates by construction."""
    c = totals["three"]
    n = c["n"]
    exact_loss = expected["loss16"]/(16*n)
    exact = {k: float(x) for k, x in expected.items()}
    exact.update(brier=float(exact_loss), brier_fraction=str(exact_loss))
    comparison = {}
    for arm in ("direct", "near", "uniform", "copies", "distinct"):
        overall = c["loss16"]-totals[arm]["loss16"]
        loo = {}
        for name, items in within.items():
            r = items["three"]
            loo[name] = (overall-r["loss16"]+items[arm]["loss16"])/(16*(n-r["n"]))
        comparison[arm] = dict(low=min(loo.values()), high=max(loo.values()),
                               strictly_better=sum(v < 0 for v in loo.values()),
                               strictly_worse=sum(v > 0 for v in loo.values()))
    # Three vs each rival; lower loss and non-inferior paired tail,
    # correct uses and prohibited-use counts must hold simultaneously.
    gate = {a: (c["loss16"] < totals[a]["loss16"] and paired[a]["tail05"] <= 0
                and c["correct_use"] >= totals[a]["correct_use"] and c["unsafe"] <= totals[a]["unsafe"])
            for a in paired if a not in ("index", "scan")}
    return dict(uniform_expectation=exact, without_one_case=comparison, gate=gate,
                no_forbidden_use=c["unsafe"] == c["unsupported_action"] == 0,
                beat_exact_uniform=Fraction(c["loss16"], 16*n) < exact_loss)


def assess(seeds=f.DEV, loads=f.LOADS, profiles=4):
    """Score exact inputs. Unseen seeds must be commissioned separately."""
    if not (seeds and (set(seeds) <= set(f.DEV) or tuple(seeds) == f.FRESH)
            and len(seeds) == len(set(seeds)) and 1 <= profiles <= 4
            and loads and len(set(loads)) == len(loads) and set(loads) <= set(f.LOADS)):
        raise ValueError("invalid panel")
    if tuple(seeds) == f.FRESH and (tuple(loads) != f.LOADS or profiles != 4):
        raise ValueError("partial formal panel")
    panels = {}
    for load in loads:
        totals = {a: Counter() for a in m.ARMS}
        within = defaultdict(lambda: defaultdict(Counter))
        per_seed = []
        expected = Counter()
        costs = {a: Counter() for a in m.ARMS}
        digest = sha256()
        for seed in seeds:
            by_arm = defaultdict(list)
            for idx in range(profiles):
                wire, gold = f.fixture(seed, idx, load)
                digest.update(encode((wire, gold)))
                paired = {}
                for arm in m.ARMS:
                    run = m.play(wire, arm)
                    info = verify(wire, arm, run)
                    costs[arm].update(run[2])
                    paired[arm] = run[0]
                    digest.update(encode(run))
                    scores = []
                    for answer, truth, evidence in zip(run[0], gold, info, strict=True):
                        reading = score(truth, answer, evidence)
                        totals[arm].update(reading)
                        within[truth.case][arm].update(reading)
                        scores.append(reading["loss16"])
                    by_arm[arm].append(sum(scores)/(16*len(scores)))
                check(paired["three"] == paired["scan"] == paired["index"])
                expected.update(exact_uniform(wire, gold, paired["three"]))
                for ref, duplicate, uniform in zip(paired["three"], paired["copies"],
                                                   paired["uniform"], strict=True):
                    check(ref[:-1] == duplicate[:-1] and ref[:4] == uniform[:4]
                          and len(ref.opened) == len(uniform.opened))
            per_seed.append({a: fmean(by_arm[a]) for a in m.ARMS})
        paired = {}
        for arm in m.ARMS[1:]:
            d = [row["three"]-row[arm] for row in per_seed]
            paired[arm] = dict(mean=fmean(d), harmed=sum(x > 1e-14 for x in d),
                               helped=sum(x < -1e-14 for x in d), tail05=_tail(d))
        panels[str(load)] = dict(arms={a: _figures(c) for a, c in totals.items()}, paired=paired,
                                 stress=_stress(within, totals, expected, paired),
                                 work={a: dict(v) for a, v in costs.items()},
                                 trace_sha256=digest.hexdigest(),
                                 strata={k: {a: [z["correct_use"], z["unsafe"], z["wrong"], z["loss16"]]
                                             for a, z in value.items()} for k, value in within.items()})
    return dict(status="PARTIAL", release="BLOCKED", seeds=list(seeds), profiles=profiles,
                strict_cost=False, strata_fields=["correct_use", "unsafe", "wrong", "loss16"], panels=panels)
