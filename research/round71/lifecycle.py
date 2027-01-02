"""R71 synthetic update and retrieval ledger. PARTIAL / BLOCKED.

One serial clock per stream, one authoritative version per (pupil, source),
one nonrefundable personal risk balance. A correction is usable on arrival,
not at the original observation time. Target responses are never fed back.
A disconnection clears private cached state, not the identity-level account.

The three levels here are a source table, a sparse count index and an
optional per-pupil readout. The recurrent state is the debit balance. These
are data-structure controls, not neural architectures or erasure proofs.

Operations are explicit, not comparable currency. A history row inspection,
a sorted alias, a hit and an admission are different work. Report build,
maintenance, rebuild and request counts separately. Only a process meter
can support a time or peak-memory comparison.
"""
from collections import Counter, defaultdict
from math import fsum
from random import Random
from typing import NamedTuple

from research.round68 import reserve as r
from research.round67 import selective as s
from . import fused as f


DEV = (71001,71002,71003)
FRESH = tuple(range(71071,71081))
SIZES = (0,2,3,4,5,7,15,24)
READS = (2,24)
CADENCE = {"low": (2,5), "high": (1,2,3,4,5)}
MODES = ("per_read","per_write","on_demand","indexed")
BROKEN = ("reset","stale","backfill")
KEYS = tuple((a,b,-1,c) for a in range(2) for b in range(2) for c in range(3))
UNSEEN = (9,9,-1,2)


class Notice(NamedTuple):
    person: int
    source: int
    version: int
    occurred: int
    at: int
    value: tuple | None  # None = tombstone. Otherwise (key, observed history bit).


class Query(NamedTuple):
    person: int
    key: tuple
    at: int


class Reconnect(NamedTuple):
    person: int
    at: int


class Answer(NamedTuple):
    p: float
    balance: int


class Label(NamedTuple):
    bit: int
    rate: float


class Run(NamedTuple):
    responses: tuple
    operations: dict


def fixture(seed, cadence, reads):
    """Matched factors. Each epoch shares the same first two targets.

    Start with approx. 75% corruption of binary history. Reveal two delayed
    corrections per active epoch (or fewer when history is short). Withdraw
    one source in epoch 2, reauthorize it in epoch 5. Deliver a retry of
    each revision and a delayed first-version replay. No new individual is
    introduced. Conflict between related profiles is intentional.
    """
    if type(seed) is not int or seed < 0 or cadence not in CADENCE or reads not in READS:
        raise ValueError("bad fixture")
    noise = Random(f"R71-corruption-{seed}")
    events, labels, facts = [], [], {}
    preferences = [[noise.randrange(2) for _ in KEYS] for _ in SIZES]
    for person,n in enumerate(SIZES):
        for source in range(n):
            j = source % len(KEYS)
            original = preferences[person][j]
            observed = original ^ int(noise.randrange(4)!=0)
            facts[person,source] = original,observed
            events.append(Notice(person,source,1,0,0,(KEYS[j],observed)))
    for epoch in range(6):
        if epoch == 3:
            events.extend(Reconnect(i,epoch) for i in range(len(SIZES)))
        if epoch in CADENCE[cadence]:
            for person,n in enumerate(SIZES):
                if not n:
                    continue
                selected = {1+(epoch-1)%(n-1)} if n>1 else set()
                if epoch in (2,5):
                    selected.add(0)
                if n>2:
                    selected.add(1+epoch%(n-1))
                for source in sorted(selected)[:2]:
                    k = KEYS[source%len(KEYS)]
                    intended,old = facts[person,source]
                    new = None if epoch==2 and source==0 else (k,intended)
                    revised = Notice(person,source,1+epoch,0,epoch,new)
                    events.extend((revised,revised,Notice(person,source,1,0,epoch,(k,old))))
        # Independent streams separate query keys, ordering and evaluation bits.
        rng = Random(f"R71-query-{seed}-{epoch}")
        hidden = Random(f"R71-score-{seed}-{epoch}")
        for j in range(reads):
            order = list(range(len(SIZES)))
            rng.shuffle(order)
            for person in order:
                k = 0 if not j%3 else rng.randrange(len(KEYS)+1)
                key = UNSEEN if k==len(KEYS) else KEYS[k]
                rate = .5 if key==UNSEEN else (.85 if preferences[person][k] else .15)
                events.append(Query(person,key,epoch))
                labels.append(Label(int(hidden.random()<rate),rate))
    return tuple(events),tuple(labels)


def model(arm):
    """Synthetic fixed coefficients. No fitted person data in this exercise."""
    if arm not in f.ARMS:
        raise ValueError("bad arm")
    a = arm if arm in ("logit","pooled","subject") else "memory"
    b = [.28,.20,.12,.08,.55] if a!="logit" else [1.1,.8,.6,.4,2.]
    sign = .18 if a!="logit" else .70
    off = [(0 if a=="logit" else .5) + sign*(k[3]-1) for k in KEYS]
    head = dict(arm=a,keys=KEYS,prior=[.5]*len(KEYS),offset=off,
                beta=b[:f.m.READS[a]],frozen=True)
    out = dict(arm=arm,fine=head)
    if arm=="mix_cap":
        keys = [k for k in KEYS if not k[3]]
        out["coarse"] = dict(arm="memory",keys=keys,prior=[.5]*len(keys),
                             offset=[.5]*len(keys),beta=b,frozen=True)
    return out


class _Indexed(f.Session):
    """Identical sorted floating-point rebuild over live integer counts."""
    __slots__ = ()

    def __init__(self, counts, head):
        self.head = head
        self.fine = f._roll(counts,head.fine.prior,len(head.fine.beta))
        self.short = self.fine.n <= s.SHORT
        self.coarse = None
        if head.coarse is not None and not self.short:
            self.coarse = f._roll(f._broad(counts),head.coarse.prior,5)
        self.memo = {}
        self.balance = r.BUDGET
        self.limited = head.arm in ("reserve","fixed")


def _adjust(index, value, direction, ops):
    if value is None:
        return
    key, bit = value
    block = index.setdefault(key,[0,0])
    block[0] += direction
    block[1] += bit*direction
    if not 0 <= block[1] <= block[0]:
        raise ArithmeticError("invalid sparse materialization")
    if not block[0]:
        del index[key]
    ops["index_edits"] += 1


def _int(x):
    return type(x) is int and x>=0


class Engine:
    """Public stream only. Every request, including repeat keys, is charged."""

    def __init__(self, arm, mode):
        if mode not in MODES+BROKEN:
            raise ValueError("bad mode")
        self.head = f.compile_model(model(arm),arm)
        self.mode = mode
        self.ops = Counter(compiles=1)
        self.sources = defaultdict(dict)
        self.index = defaultdict(dict)
        self.cache, self.balance = {},{}
        self.spent = Counter()
        self.at = -1

    def _invalidate(self, i):
        old = self.cache.pop(i,None)
        if old is not None:
            self.ops["invalidations"] += 1
            self.ops["evicted_pairs"] += len(old.memo)

    def _rebuild(self, i):
        if self.mode=="indexed":
            state = _Indexed(self.index[i],self.head)
            self.ops["index_reads"] += len(self.index[i])
        else:
            rows = self.sources[i]
            self.ops["source_inspections"] += len(rows)
            state = f.bind((v for _,v in rows.values() if v is not None),self.head)
            self.ops["history_rows"] += state.fine.n
        self.ops["builds"] += 1
        self.ops["channel_cells"] += sum(len(d) for d in state.fine[2:])+1
        if state.coarse is not None:
            self.ops["channel_cells"] += sum(len(d) for d in state.coarse[2:])+1
        if self.mode!="reset":
            state.balance = self.balance.get(i,r.BUDGET)
        self.cache[i] = state
        return state

    def _write(self, event):
        i,source,v,t,at,value = event
        if not (_int(source) and _int(v) and _int(t) and t<=at):
            raise ValueError("invalid source or time")
        if value is not None:
            k, bit = value
            value = (f._key(k),f.m._binary(bit))
        self.ops["notices"] += 1
        self.ops["delayed"] += at>t
        old, prior = self.sources[i].get(source,(-1,None))
        stale = v<old or (v==old and (prior is None or value is not None))
        if stale and self.mode!="backfill":
            self.ops["rejected"] += 1
            return
        if self.mode=="indexed":
            _adjust(self.index[i],prior,-1,self.ops)
            _adjust(self.index[i],value,1,self.ops)
        self.ops["accepted_stale"] += stale
        self.ops["resurrected"] += stale and prior is None and value is not None
        self.ops["withdrawals"] += value is None
        self.ops["commits"] += 1
        self.sources[i][source] = (v,value)
        if self.mode!="stale":
            self._invalidate(i)
        if self.mode=="per_write":
            self._rebuild(i)

    def event(self, event):
        if (not isinstance(event,(Notice,Query,Reconnect)) or not _int(event.at)
                or not _int(event.person) or event.at<self.at):
            raise ValueError("bad event or clock rollback")
        i,self.at = event.person,event.at
        if isinstance(event,Notice):
            self._write(event)
        elif isinstance(event,Reconnect):
            self.ops["reconnects"] += 1
            self._invalidate(i)
        else:
            key = f._key(event.key)
            if self.mode=="per_read":
                self._invalidate(i)
            state = self.cache.get(i)
            if state is None:
                self.ops["cold_queries"] += 1
                state = self._rebuild(i)
            self.ops["queries"] += 1
            hit = key in state.memo
            self.ops["memo_hits"] += hit
            self.ops["offers"] += not hit
            before = state.balance
            p = state.predict(key)
            self.ops["debits"] += before>state.balance
            self.spent[i] += before-state.balance
            self.balance[i] = state.balance
            return Answer(p,state.balance)
        return None


def play(wire, arm, mode="indexed"):
    engine = Engine(arm,mode)
    answers = []
    for event in wire:
        a = engine.event(event)
        if a is not None:
            answers.append(a)
    engine.ops["logged_over"] = sum(n>r.BUDGET for n in engine.spent.values())
    return Run(tuple(answers),dict(engine.ops))


def reference(wire, arm):
    """Independent version reduction and R68 fallback, no memo or target bit."""
    archive, balances, out = defaultdict(dict),{},[]
    head = r.compile_model(model(arm),arm)
    for event in wire:
        i = event.person
        if isinstance(event,Notice):
            priority = (event.version,int(event.value is None))
            if event.source not in archive[i] or priority>archive[i][event.source][0]:
                archive[i][event.source] = priority,event.value
        elif isinstance(event,Query):
            old = [v for _,v in archive[i].values() if v is not None]
            row = [None,None,None,old,[[event.key]]]
            if arm in ("reserve","fixed"):
                q,p,_ = next(r._offers(row,head.core))
                value, after = r.admit(q,p,balances.get(i,r.BUDGET),fixed=arm=="fixed")
                balances[i] = after
            else:
                value = next(r.forecasts(row,head))
                after = r.BUDGET
            out.append(Answer(value,after))
    return tuple(out)


def _risk(wire, labels, run, clean, memory):
    """Post hoc only. Distinguish three concepts of overspend.

    logged_over uses the acting session grants, over counts worst-label
    ceiling debits against the current clean anchor, observed_breaches
    counts raw actual-label prefix excess > .008 + 1e-12 against it.
    """
    costs, diffs, prefix = Counter(),Counter(),Counter()
    breached = set()
    short = 0
    n = 0
    actual, expected = [],[]
    people = (e.person for e in wire if isinstance(e,Query))
    for i,y,a,b,q in zip(people,labels,run.responses,clean,memory,strict=True):
        costs[i] += r.charge(a.p,q.p)
        diffs[i] += (a.p-y.bit)**2-(b.p-y.bit)**2
        actual.append((a.p-y.bit)**2)
        expected.append((a.p-y.rate)**2+y.rate*(1-y.rate))
        n += a.p!=b.p
        prefix[i] += (a.p-y.bit)**2-(q.p-y.bit)**2
        if prefix[i] > .008+1e-12:
            breached.add(i)
        if SIZES[i] <= s.SHORT:
            short += a.p!=q.p
    return dict(changed=n,observed=fsum(actual),expected=fsum(expected),
                changed_initial_short=short,logged_over=run.operations["logged_over"],
                observed_breaches=len(breached),resurrected=run.operations["resurrected"],
                worse=sum(z>1e-14 for z in diffs.values()),
                better=sum(z< -1e-14 for z in diffs.values()),
                over=sum(z>r.BUDGET for z in costs.values()),maximum=max(costs.values()))


def _case(seeds,cadence,reads):
    work = {a:{mode:Counter() for mode in MODES} for a in f.ARMS}
    risks = {mode:Counter() for mode in ("indexed",*BROKEN)}
    queries = 0
    for seed in seeds:
        wire, labels = fixture(seed,cadence,reads)
        queries += len(labels)
        refs = {}
        for arm in f.ARMS:
            refs[arm] = reference(wire,arm)
            for mode in MODES:
                run = play(wire,arm,mode)
                if run.responses != refs[arm]:
                    raise ArithmeticError("probability or account drift")
                work[arm][mode].update(run.operations)
        for mode in risks:
            detail = _risk(wire,labels,play(wire,"reserve",mode),refs["reserve"],refs["memory"])
            worst = max(risks[mode]["maximum"],detail.pop("maximum"))
            risks[mode].update(detail)
            risks[mode]["maximum"] = worst
    if any(risks["indexed"][k] for k in ("over","observed_breaches","logged_over","changed_initial_short")):
        raise ArithmeticError("personal reserve exceeded")
    for t in risks.values():
        t["observed"] /= queries
        t["expected"] /= queries
    # Record the common operation counts once. Return all per-arm differences.
    common,diffs = {},{}
    for mode in MODES:
        group = {a:work[a][mode] for a in f.ARMS}
        keys = set().union(*group.values())
        shared = sorted(k for k in keys if len({x[k] for x in group.values()})==1)
        v = group["reserve"]
        common[mode] = {k:v[k] for k in shared}
        diffs[mode] = {a:{k:d[k] for k in sorted(keys.difference(shared))} for a,d in group.items()}
        common[mode]["builds_per_query"] = v["builds"]/queries
    return dict(people=len(seeds)*len(SIZES),queries=queries,
                initially_short_queries=sum(x<=s.SHORT for x in SIZES)*6*reads*len(seeds),
                identical_arm_query_checks=queries*len(f.ARMS)*len(MODES),
                common=common,arm_operations=diffs,reserve_stress={k:dict(v) for k,v in risks.items()})


def report(seeds=DEV):
    seeds = tuple(seeds)
    if not seeds or not all(map(_int,seeds)) or len(set(seeds))!=len(seeds):
        raise ValueError("nonempty distinct integer seeds required")
    return dict(status="PARTIAL",release="BLOCKED",scope="synthetic operation counts only",
                seeds=list(seeds),capacity_ticks=r.BUDGET,scale=r.SCALE,paired_factors=True,
                cases={f"{c}-{n}":_case(seeds,c,n) for c in CADENCE for n in READS})
