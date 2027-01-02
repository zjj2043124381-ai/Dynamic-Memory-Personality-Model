"""Exploratory disk-backed access after the bounded-store failure.

Logical revocation only. Single writer, one transaction per batch, no page
cache flush. A cold restart discards the Python cache, not OS file caches.
"""
from collections import OrderedDict
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from . import storage as s


class Store:
    def __init__(self,path,capacity):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA journal_mode=DELETE")
        self.db.execute("CREATE TABLE IF NOT EXISTS current "
                        "(k INTEGER PRIMARY KEY,v INTEGER,p INTEGER,a INTEGER,b INTEGER)")
        self.cap = capacity
        self.hot = OrderedDict()
        self.fetches = 0

    def put(self,events):
        # Invalidate even on an ignored retry. Do not cache uncommitted writes.
        with self.db:
            for e in events:
                self.hot.pop(e[0],None)
                self.db.execute("INSERT INTO current VALUES (?,?,?,?,?) ON CONFLICT(k) "
                                "DO UPDATE SET v=excluded.v,p=excluded.p,a=excluded.a,b=excluded.b "
                                "WHERE excluded.v>current.v",e)

    def read(self,k,t):
        if k in self.hot:
            row = self.hot[k]
            self.hot.move_to_end(k)
        else:
            self.fetches += 1
            row = self.db.execute("SELECT * FROM current WHERE k=?",(k,)).fetchone()
            if row is None:
                return None
            if self.cap:
                if len(self.hot)==self.cap:
                    self.hot.popitem(last=False)
                self.hot[k] = row
        if row[2] is None or row[3]<=t<row[4]:
            return None
        return row[:3]


def trial(plan,capacity):
    out, reads, ns = {}, {}, {}
    with TemporaryDirectory() as d:
        p = Path(d)/"index.db"
        t = perf_counter_ns()
        engine = Store(p,capacity)
        ns["open"] = perf_counter_ns()-t
        try:
            for phase,items in plan.items():
                if phase=="late_write":
                    t = perf_counter_ns()
                    engine.db.close()
                    engine = Store(p,capacity)
                    ns["reopen"] = perf_counter_ns()-t
                before = engine.fetches
                t = perf_counter_ns()
                if phase in s.READS:
                    out[phase] = [engine.read(k,s.READS[phase]) for k in items]
                else:
                    engine.put(items)
                ns[phase] = perf_counter_ns()-t
                reads[phase] = engine.fetches-before
            t = perf_counter_ns()
            again = [engine.read(k,5) for k in s.KEYS]
            ns["repeat"] = perf_counter_ns()-t
            reads["repeat"] = engine.fetches-reads["reread"]
            if again!=out["reread"] or engine.db.execute("PRAGMA integrity_check").fetchone()!=("ok",):
                raise ValueError("restart mismatch")
            hot = len(engine.hot)
        finally:
            engine.db.close()
        size = p.stat().st_size
    return dict(slots=capacity,hot_records=hot,bytes_file=size,
                answer_sha256=s._digest(out),sql_reads=reads,wall_ns=ns)


def measure():
    rows = []
    for n in s.LOADS:
        plan = s.fixture(n)
        for turn in range(4):
            for cap in ((0,128) if turn%2==0 else (128,0)):
                rows.append(dict(extra=n,turn=turn,**trial(plan,cap)))
    result = dict(status="PARTIAL",release="BLOCKED",sqlite=sqlite3.sqlite_version,
                  scope="Post hoc, one batch per transaction, OS cache uncontrolled. Logical only.",
                  rows=rows)
    check(result)
    return result


def check(receipt):
    rows = receipt["rows"]
    if len(rows)!=24:
        raise ValueError("missing measurements")
    for i,r in enumerate(rows):
        n = s.LOADS[i//8]
        turn = (i//2)%4
        cap = 128*((i+turn)%2)
        exp = {phase:[s.expected(k,phase) for k in s.KEYS] for phase in s.READS}
        if ((n,turn,cap)!=(r["extra"],r["turn"],r["slots"]) or
                r["answer_sha256"]!=s._digest(exp) or r["hot_records"]!=min(112,cap)
                or r["bytes_file"]<=0 or r["sql_reads"]["reread"]!=128
                or r["sql_reads"]["repeat"]!=(16 if cap else 128)
                or set(r["wall_ns"])!=set(s.PHASES)|{"open","reopen","repeat"}
                or any(v<0 for v in r["wall_ns"].values())):
            raise ValueError("incorrect disk-backed replay")
    return True
