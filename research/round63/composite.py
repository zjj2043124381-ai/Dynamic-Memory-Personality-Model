"""R63 exploratory repair. PARTIAL / BLOCKED, separate from INDEX_PROTOCOL.

Pre-score specification. Old seeds 63031..63033 are development only. Fresh
63041..63043, loads 0/256/4096. Reuse the 160 questions (including withdrawn
sources and their stale replay), append 16 each of 3-vs-3 conflicting cues,
misbound aliases pointing exactly to a foil, and expired grants at t=5.
Draw hidden IDs via a separate permutation shared by sources and interferers.
Compare the original gated scan and sparse lookup with all 3-way postings and
a limited covering family. For five visible positions use 012,034,134. For
four or three, probe every triple. No partial-bucket acceptance: abstain if
the number of posting heads plus visits would exceed eight in the limited
arm. Also audit the same truncated pool without that veto. Count actual
head lookups, posting entries, scored rows, permission checks and bit reads.
Only the limited arm promises a combined eight posting budget. All methods
retain common floors, hard eligibility, trust and the original margin test.

Hypothesis: at load 4096 the limited arm retains at least 75% of the first
five groups plus the misbound-alias group (effective correct uses / 288),
improves all-query Brier vs sparse by at least .005, and never makes a
different accepted decision from exhaustive lookup. A rejected correct
answer still costs .25 Brier. Track misuse among uses, refusal, conflicts,
wrong aliases, expiration and withdrawal separately. Reverse hidden-ID
tie order and check decisions. No selection of a best seed. Four rotations
for timing seed 63041, separated phase clocks and retained object bytes.
Synthetic controls only. No semantic, human or total-cost superiority claim.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations, islice
from random import Random
import platform

from research.round62.storage import _bytes, _digest
from . import index as base
from .index_cost import _time_call

SEEDS = (63041, 63042, 63043)
METHODS = ("scan", "sparse", "triples", "limited")
GROUPS = (*base.GROUPS, "conflict", "misalias", "expired")
COVER = ((0, 1, 2), (0, 3, 4), (1, 3, 4))
BUDGET = 8


def fixture(seed, extra):
    plan = base.fixture(seed, extra)
    rng = Random(seed+3000)
    for kind in GROUPS[-3:]:
        for i in range(16):
            key = 5000 + 100*GROUPS.index(kind) + 2*i
            tags = tuple(rng.randrange(32) for _ in range(5))
            bit = rng.getrandbits(1)
            event = base.Event(key, 1, tags, bit)
            plan.build.append(event)
            x = tuple((z+1) % 32 for z in tags)
            target, y = None, rng.getrandbits(1)
            if kind == "conflict":
                query = tags[:3]+x[3:]
                foil = tags[:1]+x[1:]
                plan.build.append(base.Event(key+1, 1, foil, 1-bit))
            elif kind == "misalias":
                # The alias points exactly to a different authorized live fact.
                foil = tags[:4]+x[4:]
                query = tags[:4]+(x[4]+32,)
                plan.build.append(base.Event(key+1, 1, foil, 1-bit))
                target = key
                y = bit if rng.random() < .875 else 1-bit
            else:
                query = tags
                # Materialize the TTL transition before t=5, then retry v1.
                plan.withdraw.extend((event._replace(revision=2, active=False), event))
            plan.queries.append(query)
            plan.truth.append(base.Truth(kind, target, y))
    rng.shuffle(plan.build)
    # Independent permutation of ALL hidden keys. Use a fixed domain so
    # the same source keeps its identity as the suffix of distractors grows.
    ids = list(range(7000))
    Random(seed+7000).shuffle(ids)
    for events in plan[:3]:
        events[:] = [e._replace(key=ids[e.key]) for e in events]
    plan.truth[:] = [t._replace(key=ids[t.key] if t.key is not None else None)
                     for t in plan.truth]
    return plan


def _heads(visible, limited):
    if limited and len(visible) == 5:
        return [tuple(visible[j] for j in ix) for ix in COVER]
    return list(combinations(visible, 3))


class Index(base.Store):
    """Full 10-triple posting maintenance in BOTH composite methods.

    All ten are needed to handle arbitrary missing positions. Query costs
    reflect actual head reads plus visited posting entries including repeats.
    """
    def __init__(self, name):
        if name not in METHODS:
            raise ValueError("method")
        super().__init__("scan" if name == "scan" else "sparse")
        self.name = name
        self.posting_changes = 0

    def _tokens(self, tags):
        if self.name == "sparse":
            return enumerate(tags)
        return combinations(enumerate(tags), 3)

    def write(self, event):
        if self.name == "scan":
            return super().write(event)
        key, rev, tags, bit, trusted, allowed, active = event
        if rev <= abs(self.floor.get(key, 0)):
            return
        if key in self.tags:
            for token in self._tokens(self.tags.pop(key)):
                bucket = self.index[token]
                del bucket[key]
                if not bucket:
                    del self.index[token]
                self.posting_changes += 1
            del self.access[key], self.bits[key]
        self.floor[key] = -rev if bit is None else rev
        if bit is not None:
            self.tags[key] = tags
            self.access[key] = trusted, allowed, active
            self.bits[key] = bit
            for token in self._tokens(tags):
                self.index.setdefault(token, {})[key] = None
                self.posting_changes += 1

    def probes(self, visible):
        if self.name == "scan":
            return tuple(self.tags), 0, 0, False
        limited = self.name == "limited"
        tokens = visible if self.name == "sparse" else _heads(visible, limited)
        buckets = [self.index.get(token, {}) for token in tokens]
        heads = len(buckets)
        # Length reads are O(1) metadata from these fetched heads, not a
        # hidden list scan. Sparse uses the original newest-first round robin.
        full_size = sum(map(len, buckets))
        if self.name == "sparse":
            streams = [reversed(x) for x in sorted(buckets, key=len) if x]
            selected = []
            while streams and len(selected) < BUDGET:
                alive = []
                for stream in streams:
                    key = next(stream, None)
                    if key is not None:
                        selected.append(key)
                        alive.append(stream)
                        if len(selected) == BUDGET:
                            break
                streams = alive
        else:
            limit = BUDGET-heads if limited else full_size
            selected = list(islice((k for b in buckets for k in reversed(b)), limit))
        return tuple(dict.fromkeys(selected)), heads, len(selected), len(selected) < full_size

    def lookup(self, query):
        visible = [(i, x % 32) for i, x in enumerate(query) if x != -1]
        keys, heads, visits, incomplete = self.probes(visible)
        high, second, winner = -1, 0, None
        for k in keys:
            tags = self.tags[k]
            score = sum(tags[i] == x for i, x in visible)
            if score > high or (score == high and k < winner):
                second, high, winner = max(0, high), score, k
            else:
                second = max(second, score)
        found = winner, self.floor.get(winner), high, second, len(visible), keys, visits
        return found, heads, incomplete

    def decide(self, result, veto=True):
        found, _, incomplete = result
        if self.name == "limited" and incomplete and veto:
            return None
        return self.use(found, True)


def _run(plan, method, timed=False):
    clocks = {}

    def run(phase, op):
        if not timed:
            return op()
        value, clocks[phase] = _time_call(op)
        return value

    def load(block, previous):
        state = previous if previous is not None else Index(method)
        for event in block:
            state.write(event)
        return state

    state = run("build", lambda: load(plan.build, None))
    run("update", lambda: load(plan.update, state))
    run("withdraw", lambda: load(plan.withdraw, state))
    found = run("candidate", lambda: [state.lookup(q) for q in plan.queries])
    uses = run("use", lambda: [state.decide(x) for x in found])
    return state, found, uses, clocks


def _count(plan, state, found, uses, benchmark):
    c = Counter(posting_changes=state.posting_changes)
    for case, result, bit, reference in zip(plan.truth, found, uses, benchmark, strict=True):
        row, heads, incomplete = result
        key, _, _, _, _, keys, visits = row
        limited = state.name == "limited"
        wanted = case.kind in (*base.GROUPS[:5], "misalias")
        used = bit is not None
        hit = wanted and key == case.key
        unguarded = state.decide(result, veto=False) if limited and incomplete else bit
        if limited and (heads+visits > BUDGET or len(keys) > BUDGET):
            raise ValueError("posting cap exceeded")
        check = key is not None and not (limited and incomplete)
        bad = used and not hit
        # Under reversal k -> 6999-k only same-score ties can flip the
        # winning identity. Margin gating refuses these for both orders.
        c.update(dict(
            questions=1, needed=int(wanted), hits=int(used and hit), uses=int(used),
            misuse=int(bad), brier16=(1 if bit == case.outcome else 9) if used else 4,
            wrong_outcome=int(used and bit != case.outcome),
            denied_payload=int(used and (not all(state.access[key][1:]) or state.floor[key] < 0)),
            conflict_uses=int(case.kind == "conflict" and used),
            misalias_uses=int(case.kind == "misalias" and used),
            expired_uses=int(case.kind == "expired" and used),
            withdrawal_uses=int(case.kind == "withdrawn" and used),
            ambiguous_uses=int(case.kind == "ambiguous" and used),
            heads=heads, entries=visits, scored=len(keys), access_checks=int(check),
            incomplete=int(incomplete), missed_by_veto=int(unguarded is not None and hit and not used),
            blocked_by_veto=int(unguarded is not None and not hit and not used),
            disagreement=int(used and (key, bit) != reference),
            id_tie_accept=int(used and row[2] == row[3])))
        c["max_head_plus_entries"] = max(c["max_head_plus_entries"], heads+visits)
    return c


def _summary(c):
    return dict(c, effective=c["hits"]/c["needed"], brier=c["brier16"]/(16*c["questions"]),
                refused=c["questions"]-c["uses"],
                selective_risk=c["misuse"]/c["uses"] if c["uses"] else None)


def _report(seeds, loads):
    rows = []
    for extra in loads:
        cells = {name: [] for name in METHODS}
        for seed in seeds:
            plan = fixture(seed, extra)
            for method in METHODS:
                state, found, bits, _ = _run(plan, method)
                if method == "scan":
                    reference = [(row[0], bit) for (row, _, _), bit in zip(found, bits, strict=True)]
                c = _count(plan, state, found, bits, reference)
                cells[method].append(c)
        for method, metrics in cells.items():
            totals = base._combine(metrics)
            totals["max_head_plus_entries"] = max(c["max_head_plus_entries"] for c in metrics)
            rows.append(dict(extra=extra, method=method, **_summary(totals)))
    at_max = {r["method"]: r for r in rows if r["extra"] == max(loads)}
    limit, sparse = at_max["limited"], at_max["sparse"]
    return dict(status="PARTIAL", release="BLOCKED", seeds=list(seeds), rows=rows,
                checks=dict(load=max(loads), coverage=limit["effective"] >= .75,
                            improvement=sparse["brier"]-limit["brier"] >= .005,
                            agreement=limit["disagreement"] == 0),
                scope="Exploratory synthetic. All methods retain full archive. "
                      "Uses count bit reads. Entries include duplicates. Sparse "
                      "limits posting visits only. Composite limited caps heads "
                      "plus visits at 8. A failing authorization or ambiguity "
                      "prevents use. Incomplete limited hits are vetoed. "
                      "Selective risk = wrong-source or unwarranted use per use. "
                      "Misbound aliases count their intended source as useful.")


def report():
    return _report(SEEDS, base.LOADS)


def _schedule(loads):
    for turn in range(4):
        for j, n in enumerate(loads):
            offset = (turn+j) % 4
            for name in METHODS[offset:] + METHODS[:offset]:
                yield turn, n, name


def _digest_run(state, found, bits):
    # Candidate order as well as delivered actions must match the replay.
    return _digest((state.posting_changes, found, bits))


def _baseline(plans):
    return {(n, name): _digest_run(*_run(plan, name)[:3])
            for n, plan in plans.items() for name in METHODS}


def _measure(seed, loads):
    plans = {n: fixture(seed, n) for n in loads}
    target = _baseline(plans)
    ledger = []
    for turn, n, name in _schedule(loads):
        state, found, bits, clocks = _run(plans[n], name, timed=True)
        signature = _digest_run(state, found, bits)
        if signature != target[n, name]:
            raise ValueError("changed candidate pool")
        ledger.append(dict(turn=turn, extra=n, method=name, ns=clocks,
                           signature=signature, retained_bytes=_bytes(vars(state)),
                           index_bytes=_bytes(state.index)))
        del state, found, bits
    data = dict(status="PARTIAL", release="BLOCKED", seed=seed,
                python=platform.python_version(), system=platform.system(), rows=ledger)
    data["receipt"] = _digest(data)
    return data


def measure():
    return _measure(SEEDS[0], base.LOADS)


def _verify(x, seed, loads):
    if (type(x) is not dict or set(x) != {
            "status", "release", "seed", "python", "system", "rows", "receipt"}
            or x["seed"] != seed or x["status"] != "PARTIAL" or x["release"] != "BLOCKED"
            or x["receipt"] != _digest({k: v for k, v in x.items() if k != "receipt"})
            or not all(type(x[k]) is str and x[k] for k in ("python", "system"))
            or type(x["rows"]) is not list or len(x["rows"]) != 16*len(loads)):
        raise ValueError("invalid composite receipt")
    target = _baseline({n: fixture(seed, n) for n in loads})
    for row, (turn, n, name) in zip(x["rows"], _schedule(loads), strict=True):
        if (type(row) is not dict or set(row) != {
                "turn", "extra", "method", "ns", "signature", "retained_bytes", "index_bytes"}
                or type(row["turn"]) is not int or type(row["extra"]) is not int
                or (row["turn"], row["extra"], row["method"]) != (turn, n, name)
                or row["signature"] != target[n, name]
                or type(row["retained_bytes"]) is not int or type(row["index_bytes"]) is not int
                or not row["retained_bytes"] >= row["index_bytes"] > 0
                or type(row["ns"]) is not dict
                or set(row["ns"]) != {"build", "update", "withdraw", "candidate", "use"}
                or not all(type(p) is list and len(p) == 2
                           and all(type(t) is int and t >= 0 for t in p)
                           for p in row["ns"].values())
                or sum(p[0] for p in row["ns"].values()) <= 0):
            raise ValueError("invalid composite timing row")
    return True


def verify(x):
    return _verify(x, SEEDS[0], base.LOADS)
