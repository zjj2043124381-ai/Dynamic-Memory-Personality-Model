"""R73 serialized SQLite experiment. PARTIAL / BLOCKED. Synthetic only.

Each Store owns a fresh temporary directory, never an input database.
One transaction holds one beneficiary's command, version floor, generation,
reference, proposal cache, remaining balance and idempotent receipt. Queries
consume only visible keys. Labels are a separate retrospective evaluator.
The durable account outlives a connection, cache expiry and reference changes.

A stale backup is an untrusted source of old writes, never a replacement
for current authoritative floors or balances. An attacker able to roll
back the entire authoritative store is out of scope. Stopping a worker
process is not power-loss simulation. Byte searches for a synthetic marker
are neither forensics nor certification of media sanitization.
"""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
from random import Random
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import NamedTuple

from research.round68 import reserve as r
from research.round71 import lifecycle as life, fused as f


DEV = (73001,73002,73003)
FRESH = tuple(range(73071,73081))
TTL = 3
K = life.KEYS[0]
EXIT = {"before": 73, "after": 74}
DDL = """
CREATE TABLE person (
 i INTEGER PRIMARY KEY, seq INTEGER, clock INTEGER, model INTEGER,
 generation INTEGER, balance INTEGER CHECK(balance BETWEEN 0 AND 8000000000000));
CREATE TABLE source (
 i INTEGER, s INTEGER, v INTEGER, k TEXT, y INTEGER, token BLOB, PRIMARY KEY(i,s));
CREATE TABLE cache (
 i INTEGER PRIMARY KEY, model INTEGER, generation INTEGER,
 until_tick INTEGER, k TEXT, reference REAL, offer REAL);
CREATE TABLE receipt (
 i INTEGER, seq INTEGER, command TEXT, status TEXT, model INTEGER,
 generation INTEGER, p REAL, debit INTEGER, balance INTEGER,
 access TEXT, PRIMARY KEY(i,seq));
"""


class Event(NamedTuple):
    person: int
    seq: int
    tick: int
    kind: str
    source: int = 0
    version: int = 0
    key: tuple = ()
    bit: int = -1


class Answer(NamedTuple):
    status: str
    p: float | None
    debit: int
    remaining: int
    model: int
    generation: int
    access: str


def _check(ok):
    if not ok:
        raise ValueError("invalid R73 command or state")


def _json(obj):
    return json.dumps(obj,allow_nan=False,separators=(",",":"))


def _check_event(e):
    _check(isinstance(e,Event))
    _check(all(type(x) is int and 0<=x<2**60 for x in
               (e.person,e.seq,e.tick,e.source,e.version)))
    _check(e.seq>0 and e.kind in ("put","withdraw","reference","query","backup"))
    _check(type(e.key) is tuple and type(e.bit) is int)
    if e.kind in ("put","query","backup"):
        f._key(e.key)
    else:
        _check(not e.key)
    _check(e.bit in (0,1) if e.kind in ("put","backup") else e.bit==-1)
    _check(not e.source or e.kind in ("put","withdraw","backup"))
    _check(not e.version if e.kind=="query" else e.version>0)


def _canary(e):
    return b"R73:SYNTHETIC:"+sha256(_json(e).encode()).hexdigest().encode()


def _model(v):
    obj = life.model("reserve")
    shift = ((v-1)%3)*.025
    obj["fine"]["offset"] = [a+shift for a in obj["fine"]["offset"]]
    return obj


def _connect(path, *, create=False):
    mode = "rwc" if create else "rw"
    db = sqlite3.connect(path.resolve().as_uri()+"?mode="+mode,uri=True,isolation_level=None)
    try:
        if create:
            _check(db.execute("PRAGMA journal_mode=WAL").fetchone()==("wal",))
            db.executescript(DDL)
        _check(db.execute("PRAGMA journal_mode").fetchone()==("wal",))
        db.execute("PRAGMA synchronous=FULL")
        db.execute("PRAGMA secure_delete=ON")
        db.execute("PRAGMA wal_autocheckpoint=0")
        _check(db.execute("PRAGMA synchronous").fetchone()==(2,))
        _check(db.execute("PRAGMA secure_delete").fetchone()==(1,))
        return db
    except BaseException:
        db.close()
        raise


def _apply(db,e):
    i = e.person
    fingerprint = sha256(_json(e).encode()).hexdigest()
    current = db.execute("SELECT seq,clock,model,generation,balance FROM person WHERE i=?",(i,)).fetchone()
    seq,clock,m,g,b = current or (0,0,1,0,r.BUDGET)
    if e.seq <= seq:
        prior = db.execute("SELECT command,p,generation FROM receipt WHERE i=? AND seq=?",
                           (i,e.seq)).fetchone()
        _check(prior and prior[0]==fingerprint)
        stale = prior[2]!=g or (e.kind=="query" and clock>=e.tick+TTL)
        return Answer("superseded" if stale else "retry",None if stale else prior[1],0,b,m,g,"none")
    _check(e.seq==seq+1 and e.tick>=clock)
    status,p,spent,access = "ignored",None,0,"none"
    key = _json(e.key)
    if e.kind=="query":
        row = db.execute("SELECT model,generation,until_tick,k,reference,offer FROM cache WHERE i=?",
                         (i,)).fetchone()
        if row and row[0]==m and row[1]==g and row[2]>e.tick and row[3]==key:
            q,offer = row[4:]
            access = "hit"
        else:
            access = "cold" if not row else "expired" if row[2]<=e.tick else "miss"
            history = ((tuple(json.loads(k)),y) for k,y in db.execute(
                "SELECT k,y FROM source WHERE i=? AND k IS NOT NULL ORDER BY s",(i,)))
            q,offer = f.bind(history,f.compile_model(_model(m)))._offer(e.key)
            db.execute("INSERT OR REPLACE INTO cache VALUES(?,?,?,?,?,?,?)",
                       (i,m,g,e.tick+TTL,key,q,offer))
        p,left = r.admit(q,offer,b)
        spent,b = b-left,left
        status = "query"
    elif e.kind=="reference":
        if e.version>m:
            m = e.version
            status = "reference"
    else:
        prior = db.execute("SELECT v,k FROM source WHERE i=? AND s=?",(i,e.source)).fetchone()
        deleted = e.kind=="withdraw"
        newer = not prior or e.version>prior[0]
        tie = prior and e.version==prior[0] and deleted and prior[1] is not None
        # Positive authority is never restored from an old snapshot alone.
        if e.kind!="backup" and (newer or tie):
            content = (None,None,None) if deleted else (key,e.bit,_canary(e))
            db.execute("INSERT OR REPLACE INTO source VALUES(?,?,?,?,?,?)",
                       (i,e.source,e.version,*content))
            status = e.kind
    if status in ("put","withdraw","reference"):
        g += 1
        db.execute("DELETE FROM cache WHERE i=?",(i,))
        # Never use an old query receipt to read a revoked prediction.
        db.execute("UPDATE receipt SET p=NULL WHERE i=? AND p IS NOT NULL",(i,))
    db.execute("INSERT OR REPLACE INTO person VALUES(?,?,?,?,?,?)",(i,e.seq,e.tick,m,g,b))
    db.execute("INSERT INTO receipt VALUES(?,?,?,?,?,?,?,?,?,?)",
               (i,e.seq,fingerprint,status,m,g,p,spent,b,access))
    return Answer(status,p,spent,b,m,g,access)


def _transaction(db,e,abort=None):
    _check_event(e)
    db.execute("BEGIN IMMEDIATE")
    try:
        answer = _apply(db,e)
        if abort:
            abort("before")
        db.execute("COMMIT")
    except BaseException:
        if db.in_transaction:
            db.rollback()
        raise
    if abort:
        abort("after")
    return answer


def _child():
    """Called only in a dedicated worker rooted at a live Store sandbox."""
    endpoint = Path.cwd()
    point,data,guard = json.loads(sys.stdin.buffer.read())
    _check(point in EXIT and endpoint.name.startswith("r73-synthetic-"))
    _check((endpoint/"owner").read_bytes()==guard.encode())
    data[6] = tuple(data[6])
    _check((endpoint/"live.db").resolve().parent==endpoint.resolve())
    db = _connect(endpoint/"live.db")
    def exit_here(stage):
        if stage==point:
            os._exit(EXIT[point])
    _transaction(db,Event(*data),exit_here)
    raise RuntimeError("did not reach fault boundary")


class Store:
    def __init__(self):
        self._temp = TemporaryDirectory(prefix="r73-synthetic-")
        self.root = Path(self._temp.name)
        self.live = self.root/"live.db"
        self.snapshot = self.root/"old.db"
        self._guard = os.urandom(16).hex()
        self.db = None
        try:
            (self.root/"owner").write_bytes(self._guard.encode())
            self.db = _connect(self.live,create=True)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None
        self._temp.cleanup()

    def __exit__(self,*args):
        self.close()

    def reopen(self):
        self.db.close()
        self.db = _connect(self.live)
        _check(self.db.execute("PRAGMA integrity_check").fetchall()==[("ok",)])

    def apply(self,e):
        return _transaction(self.db,e)

    def crash(self,e,point):
        """Interrupt an isolated writer without allowing a reply."""
        _check_event(e)
        _check(point in EXIT)
        self.db.close()
        self.db = None
        env = dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[2]))
        try:
            cp = subprocess.run([sys.executable,"-B","-c",
                                 "from research.round73.store import _child; _child()"],
                                cwd=self.root,input=_json([point,e,self._guard]).encode(),
                                env=env,capture_output=True,timeout=45,check=False)
            if cp.returncode!=EXIT[point] or cp.stdout:
                raise RuntimeError(f"SQLite worker did not exit at {point}: {cp.returncode}")
        finally:
            self.db = _connect(self.live)
        _check(self.db.execute("PRAGMA integrity_check").fetchall()==[("ok",)])

    def checkpoint(self):
        _check(self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()==(0,0,0))

    def save_old(self):
        _check(not self.snapshot.exists())
        snap = sqlite3.connect(self.snapshot)
        try:
            self.db.backup(snap)
        finally:
            snap.close()

    def old_event(self,person,source,seq,tick):
        uri = self.snapshot.resolve().as_uri()+"?mode=ro&immutable=1"
        snap = sqlite3.connect(uri,uri=True)
        try:
            row = snap.execute("SELECT v,k,y FROM source WHERE i=? AND s=?",
                               (person,source)).fetchone()
        finally:
            snap.close()
        _check(row and row[1] is not None)
        return Event(person,seq,tick,"backup",source,row[0],tuple(json.loads(row[1])),row[2])

    def visible(self,e):
        token = _canary(e)
        paths = dict(main=self.live,wal=self.root/"live.db-wal",
                     shm=self.root/"live.db-shm",old=self.snapshot)
        return {k:int(p.exists() and token in p.read_bytes()) for k,p in paths.items()}

    def state(self):
        db = self.db
        people = db.execute("SELECT * FROM person ORDER BY i").fetchall()
        sources = [(i,s,v,tuple(json.loads(k)) if k else None,y)
                   for i,s,v,k,y in db.execute("SELECT i,s,v,k,y FROM source ORDER BY i,s")]
        seen = db.execute("SELECT i,seq,status,model,generation,p,debit,balance,access "
                          "FROM receipt ORDER BY i,seq").fetchall()
        cached = [(i,m,g,t,tuple(json.loads(k)),q,p) for i,m,g,t,k,q,p in db.execute(
            "SELECT * FROM cache ORDER BY i")]
        return people,sources,seen,cached


def fixture(seed):
    """Only R71 synthetic coefficients and non-identifying synthetic keys."""
    _check(type(seed) is int and seed>0)
    random = Random(seed)
    packets = []
    for i in (0,1):
        for s in range(6):
            k = K if s<3 else random.choice(life.KEYS)
            packets.append(Event(i,s+1,0,"put",s,1,k,(s+i)%2))
    packets.extend([
        Event(0,7,1,"query",key=K),
        Event(0,8,2,"query",key=K),
        Event(0,9,4,"query",key=K),
        Event(0,10,5,"withdraw",0,2),
        Event(1,7,5,"query",key=K),
        Event(0,11,6,"query",key=K),
        Event(0,12,7,"backup",0,1,K,0),
        Event(0,13,7,"put",0,1,K,0),
        Event(0,14,8,"reference",version=2),
        Event(0,15,9,"query",key=K),
        Event(0,16,10,"put",0,3,life.KEYS[2],1),
        Event(0,17,11,"backup",0,1,K,0),
        Event(0,18,12,"query",key=life.KEYS[2]),
        Event(0,19,13,"reference",version=1),
        Event(0,20,14,"query",key=life.UNSEEN),
        Event(1,8,15,"query",key=K)])
    labels = Random(f"R73-outcomes-{seed}")
    return tuple(packets),tuple(labels.randrange(2) for e in packets if e.kind=="query")


def _oracle(events):
    """Independent Python reduction. Recompute every offer even on hits.

    The R68 directional rule remains the prediction reference. Independently
    price its chosen move with rational arithmetic and check all prefixes.
    """
    people, entries, cache, book = {},{},{},{}
    totals = Counter()
    for e in events:
        i = e.person
        last,_,m,g = people.get(i,(0,-1,1,0))
        _check(e.seq==last+1)
        status,p,cost,access = "ignored",None,0,"none"
        if e.kind=="query":
            hist = [(k,y) for (j,_),(v,k,y) in entries.items() if j==i and k is not None]
            head = r.compile_model(_model(m))
            q,proposal,_ = next(r._offers([None]*3+[hist,[[e.key]]],head.core))
            p,_ = r.admit(q,proposal,r.BUDGET-totals[i])
            worst = max((Fraction(p)-y)**2-(Fraction(q)-y)**2 for y in (0,1))
            cost = ceil(worst*r.SCALE)
            totals[i] += cost
            _check(totals[i]<=r.BUDGET)
            present = cache.get(i)
            if present is None:
                access = "cold"
            elif e.tick>=present[2]:
                access = "expired"
            elif e.key!=present[3]:
                access = "miss"
            else:
                access = "hit"
                _check((q,proposal)==present[4:])
            if access!="hit":
                cache[i] = (m,g,e.tick+TTL,e.key,q,proposal)
            status = "query"
        elif e.kind=="reference" and e.version>m:
            m,status = e.version,e.kind
        elif e.kind in ("put","withdraw"):
            deleted = e.kind=="withdraw"
            v,k,_ = entries.get((i,e.source),(0,None,None))
            if (e.version,deleted)>(v,k is None):
                entries[i,e.source] = (e.version,None if deleted else e.key,None if deleted else e.bit)
                status = e.kind
        if status in ("put","withdraw","reference"):
            cache.pop(i,None)
            g += 1
        people[i] = e.seq,e.tick,m,g
        answer = Answer(status,p,cost,r.BUDGET-totals[i],m,g,access)
        book[i,e.seq] = answer
        state = (
            sorted((j,*info,r.BUDGET-totals[j]) for j,info in people.items()),
            sorted((j,s,*val) for (j,s),val in entries.items()),
            sorted((j,n,a.status,a.model,a.generation,
                    a.p if a.generation==people[j][3] else None,
                    a.debit,a.remaining,a.access) for (j,n),a in book.items()),
            sorted((j,*row) for j,row in cache.items()))
        yield answer,state


def _call(stage,fn,*args):
    return fn(*args)


def run(seed, observer=None):
    """Two true writer interruptions per seed. Status and loss are replayed.

    Observer(stage, function, *args) must call the function exactly once.
    This optional hook excludes answer validation and the marker scans.
    """
    wire,labels = fixture(seed)
    count, found = Counter(),{}
    def call(stage,fn,*args):
        count[stage] += 1
        return (observer or _call)(stage,fn,*args)

    def reject(e):
        before = store.state()
        try:
            call("rejected",store.apply,e)
        except ValueError:
            _check(before==store.state())
        else:
            raise ArithmeticError("permitted out-of-order command")

    choices, truth = [],[]
    committed, reference_counts = Counter(),Counter()
    with call("open",Store) as store:
        root = store.root
        for e,(want,after) in zip(wire,_oracle(wire),strict=True):
            reference_counts[want.status] += 1
            if e.kind=="backup" or (e.person==0 and e.seq==13):
                # A plain put from the backup exercises the current floor
                # independently of the no-authority snapshot flag.
                archived = call("read_snapshot",store.old_event,e.person,e.source,e.seq,e.tick)
                e2 = archived._replace(kind=e.kind)
                _check(e==e2)
                e = e2
            if e.person==0 and e.seq==7:
                reject(e._replace(seq=8))
                call("crash_after",store.crash,e,"after")
                _check(store.state()==after)
                retry = call("retry",store.apply,e)
                _check(retry==want._replace(status="retry",access="none",debit=0))
                # The lost reply is reconstructed from the committed query.
                observed = Answer("query",retry.p,r.BUDGET-retry.remaining,retry.remaining,
                                  retry.model,retry.generation,"cold")
                reject(e._replace(key=life.KEYS[1]))
            else:
                if e.kind=="withdraw":
                    call("snapshot",store.save_old)
                    call("checkpoint",store.checkpoint)
                    found["live"] = store.visible(wire[0])
                    before = store.state()
                    call("crash_before",store.crash,e,"before")
                    _check(store.state()==before)
                if e.person==0 and e.seq==11:
                    reject(e._replace(tick=2))
                observed = call(e.kind,store.apply,e)
            _check(observed==want and store.state()==after)
            committed[observed.status] += 1
            if e.kind=="query":
                choices.append(observed.p)
                truth.append(want.p)
                count[observed.access] += 1
            if e.kind=="withdraw":
                found["committed"] = store.visible(wire[0])
                call("reopen",store.reopen)
                found["reopened"] = store.visible(wire[0])
                _check(store.state()==after)
                retry = call("retry",store.apply,wire[12])
                _check(retry.status=="superseded" and retry.p is None and retry.debit==0)
                _check(store.state()==after)
                call("checkpoint",store.checkpoint)
                found["checkpoint"] = store.visible(wire[0])
            if observed.status=="ignored":
                count["blocked_revision"] += 1
        call("reopen",store.reopen)
        _check(store.state()==after)
        _check(found["live"]["main"] and found["checkpoint"]["old"])
        _check(len(choices)==len(labels))
        _check(reference_counts==committed==Counter(row[2] for row in after[2]))
        _check(sum(committed.values())==len(wire) and sum(count[x] for x in
               ("cold","hit","miss","expired"))==committed["query"])
        loss = sum((p-y)**2 for p,y in zip(choices,labels,strict=True))
        expected = sum((p-y)**2 for p,y in zip(truth,labels,strict=True))
        _check(loss==expected)
        ticks = max(r.BUDGET-row[-1] for row in after[0])
    _check(not root.exists())
    return dict(commands=len(wire),queries=len(labels),operations=dict(count),committed=dict(committed),
                visibility=found,
                squared_loss=loss,max_ticks=ticks,cleaned=True)


def report(seeds=DEV):
    """The primary seeds remain opt-in. No physical erasure claim."""
    seeds = tuple(seeds)
    _check(seeds and len(set(seeds))==len(seeds))
    operations, seen, committed = Counter(),{},Counter()
    commands = queries = max_ticks = 0
    errors = 0.
    for seed in seeds:
        one = run(seed)
        operations.update(one["operations"])
        committed.update(one["committed"])
        for phase,parts in one["visibility"].items():
            seen.setdefault(phase,Counter()).update(parts)
        commands += one["commands"]
        queries += one["queries"]
        max_ticks = max(max_ticks,one["max_ticks"])
        errors += one["squared_loss"]
    return dict(status="PARTIAL",release="BLOCKED",sqlite=sqlite3.sqlite_version,
                seeds=list(seeds),commands=commands,queries=queries,operations=dict(operations),
                committed=dict(committed),
                markers={k:dict(v) for k,v in seen.items()},cleaned=len(seeds),
                scope="synthetic WAL recovery, no media sanitization guarantee",
                budget_ticks=r.BUDGET,max_ticks=max_ticks,brier=errors/queries)
