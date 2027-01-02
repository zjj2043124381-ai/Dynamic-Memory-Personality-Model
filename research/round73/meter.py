"""R73 wall, CPU, I/O and logical file-size receipts. PARTIAL / BLOCKED.

One fresh worker per synthetic seed, one store.run per worker. Never call
store.report again for these seeds. The equivalent report is in the bill.
Offline verification uses the memory oracle, no DB or fault injection.

Per-call clocks include function entry and exit. Sample file lengths after
each call, outside its clock. Include rejected calls via finally. Stages do
not include the outer oracle, state comparisons, marker scans, observer
overhead or final cleanup. Worker duration covers the whole instrumented
experiment. Parent elapsed includes launch, imports, stdout and shutdown.
Process counters cover the worker through the post-run counter sample.
They exclude the launcher and two deliberately terminated descendants.
Wall time includes those descendants. There is no process-tree CPU/RSS
or strict all-in price claim. File lengths are sampled logical lengths,
not allocated sectors, write volume, peak during a call or secure deletion.
A rehash detects accidental drift. It cannot attest to hardware or clocks.
"""
from collections import Counter
from hashlib import sha256
import json
from math import ceil, gcd
import os
from pathlib import Path
import subprocess
import sys
import time

from . import store as s


MODULE = "research.round73.meter"
FILES = ("main","wal","shm","old")
PHASES = ("live","committed","reopened","checkpoint")
ENV = ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS")
COUNTERS = ("read_bytes","write_bytes","read_count","write_count","peak_rss_bytes")
FIELDS = ("id","seed","environment","worker_cpu_ns","run_cpu_ns","run_wall_ns",
          "initial_cpu_ns","calls","answers","input","result","result_sha256",*COUNTERS)


def _check(ok):
    if not ok:
        raise ValueError("invalid R73 measurement")


def _encode(x):
    return json.dumps(x,allow_nan=False,sort_keys=True,separators=(",",":")).encode()


def _hash(x):
    return sha256(_encode(x)).hexdigest()


def _nat(x):
    return type(x) is int and x>=0


def _design(lock_id,fresh):
    _check(type(fresh) is bool and type(lock_id) is str and len(lock_id)==40
           and all(k in "0123456789abcdef" for k in lock_id))
    paths = [Path(__file__),*(Path(x.__file__) for x in (s,s.r,s.life,s.f,s.f.s,s.f.m))]
    source = {p.parent.name+"/"+p.name:sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
              for p in paths}
    return dict(lock=lock_id, fresh=fresh, seeds=list(s.FRESH if fresh else s.DEV),
                code=source, threads=1, workers_per_seed=1,
                unmetered_descendants_per_worker=2, file_order=list(FILES),
                call_fields=["stage","wall_ns","cpu_ns","raised","file_lengths"])


def _env():
    import psutil
    return dict(python=sys.version.split()[0],platform=sys.platform,
                sqlite=s.sqlite3.sqlite_version,psutil=psutil.__version__,
                wall_resolution_ns=ceil(time.get_clock_info("perf_counter").resolution*1e9),
                cpu_resolution_ns=ceil(time.get_clock_info("process_time").resolution*1e9))


def _size(root):
    sizes = []
    for name in ("live.db","live.db-wal","live.db-shm","old.db"):
        try:
            sizes.append((root/name).stat().st_size)
        except FileNotFoundError:
            sizes.append(None)
    return sizes


def _worker(tag,seed):
    import psutil
    _check(all(os.environ.get(k)=="1" for k in ENV))
    proc = psutil.Process()
    seed = int(seed)
    env = _env()
    root, calls, answers = None,[],[]

    def observe(stage,fn,*args):
        nonlocal root
        failed = True
        wall, cpu = time.perf_counter_ns(),time.process_time_ns()
        try:
            out = fn(*args)
            failed = False
        finally:
            dt = time.process_time_ns()-cpu
            elapsed = time.perf_counter_ns()-wall
            if not failed and stage=="open":
                root = out.root
            if root is not None:
                calls.append([stage,elapsed,dt,failed,_size(root)])
        if isinstance(out,s.Answer) and out.p is not None:
            # The first query's lost reply is recovered on retry, not twice.
            answers.append(out.p)
        return out

    wall,cpu = time.perf_counter_ns(),time.process_time_ns()
    result = s.run(seed,observe)
    run_cpu = time.process_time_ns()-cpu
    run_wall = time.perf_counter_ns()-wall
    _check(root is not None and not root.exists())
    peak = getattr(proc.memory_info(),"peak_wset",None)
    if peak is None and sys.platform.startswith("linux"):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    try:
        io = proc.io_counters()
    except (AttributeError,OSError,NotImplementedError,psutil.Error):
        io = None
    process_cpu = time.process_time_ns()
    obj = dict(id=tag,seed=seed,environment=env,worker_cpu_ns=process_cpu,
               run_cpu_ns=run_cpu,run_wall_ns=run_wall,initial_cpu_ns=cpu,
               calls=calls,answers=_hash(answers),input=_hash(s.fixture(seed)),
               result=result,result_sha256=_hash(result),peak_rss_bytes=peak,
               **{k:getattr(io,k,None) for k in COUNTERS[:-1]})
    sys.stdout.buffer.write(_encode(obj))


def _spawn(tag,seed):
    cmd = [sys.executable,"-B","-m",MODULE,tag,str(seed)]
    env = dict(os.environ,**dict.fromkeys(ENV,"1"),PYTHONHASHSEED="0")
    start = time.perf_counter_ns()
    child = subprocess.run(cmd,capture_output=True,env=env,timeout=180)
    wall = time.perf_counter_ns()-start
    if child.returncode:
        raise RuntimeError(f"R73 worker {tag} failed, no replacement trial")
    record = json.loads(child.stdout)
    _check(set(record)==set(FIELDS) and _encode(record)==child.stdout)
    record["elapsed_ns"] = wall
    return record


def _reference(seed,markers):
    """Operation order fixed independently of the measured wrapper."""
    wire,labels = s.fixture(seed)
    calls, decisions = ["open"],[]
    actions,extra = Counter(),Counter()
    for e,(a,state) in zip(wire,s._oracle(wire),strict=True):
        if e.kind=="backup" or (e.person==0 and e.seq==13):
            calls.append("read_snapshot")
        if e.person==0 and e.seq==7:
            calls.extend(("rejected","crash_after","retry","rejected"))
        else:
            if e.kind=="withdraw":
                calls.extend(("snapshot","checkpoint","crash_before"))
            if e.person==0 and e.seq==11:
                calls.append("rejected")
            calls.append(e.kind)
            if e.kind=="withdraw":
                calls.extend(("reopen","retry","checkpoint"))
        actions[a.status] += 1
        if a.status=="query":
            decisions.append(a.p)
            extra[a.access] += 1
        elif a.status=="ignored":
            extra["blocked_revision"] += 1
    calls.append("reopen")
    value = dict(commands=len(wire),queries=len(labels),
                 operations=dict(Counter(calls)+extra),committed=dict(actions),visibility=markers,
                 squared_loss=sum((p-y)**2 for p,y in zip(decisions,labels,strict=True)),
                 max_ticks=max(s.r.BUDGET-x[-1] for x in state[0]),cleaned=True)
    return _hash((wire,labels)),_hash(decisions),calls,value


def _verify_one(row,i,seed,env):
    _check(set(row)==set(FIELDS)|{"elapsed_ns"} and row["id"]==f"r73-{i:02}-{seed}"
           and type(row["seed"]) is int and row["seed"]==seed)
    _check(_encode(row["environment"])==_encode(env))
    for name in COUNTERS:
        _check(row[name] is None or _nat(row[name]))
    for k in ("worker_cpu_ns","run_cpu_ns","run_wall_ns","initial_cpu_ns","elapsed_ns"):
        _check(_nat(row[k]))
    _check(0<row["run_wall_ns"]<=row["elapsed_ns"])
    _check(row["initial_cpu_ns"]+row["run_cpu_ns"]<=row["worker_cpu_ns"])
    markers = row["result"]["visibility"]
    _check(set(markers)==set(PHASES))
    for phase in PHASES:
        x = markers[phase]
        _check(set(x)==set(FILES) and all(_nat(b) and b<=1 for b in x.values()))
    _check(markers["live"]["main"] and markers["checkpoint"]["old"])
    src,dest,order,value = _reference(seed,markers)
    _check(row["input"]==src and row["answers"]==dest and _encode(value)==_encode(row["result"])
           and row["result_sha256"]==_hash(value))
    old = False
    old_size = None
    for name,sample in zip(order,row["calls"],strict=True):
        stage,wall,cpu,raised,lengths = sample
        _check(stage==name and _nat(wall) and _nat(cpu) and raised is (name=="rejected"))
        _check(len(lengths)==4 and all(n is None or _nat(n) for n in lengths))
        _check(lengths[0] is not None and lengths[0]>0)
        if name=="snapshot":
            old = True
            old_size = lengths[3]
            _check(old_size is not None and old_size>0)
        _check(lengths[3]==(old_size if old else None))
        if name=="checkpoint":
            _check(lengths[1] in (0,None))
    for pos,k in ((1,"run_wall_ns"),(2,"run_cpu_ns")):
        _check(sum(c[pos] for c in row["calls"])<=row[k])


def _summary(rows,env):
    """Rebuild store.report from the unique runs, without rescoring."""
    totals,seen,actions = Counter(),{k:Counter() for k in PHASES},Counter()
    n = q = largest = 0
    loss = 0.
    for row in rows:
        x = row["result"]
        totals.update(x["operations"])
        actions.update(x["committed"])
        for phase in PHASES:
            seen[phase].update(x["visibility"][phase])
        n += x["commands"]
        q += x["queries"]
        loss += x["squared_loss"]
        largest = max(largest,x["max_ticks"])
    return dict(status="PARTIAL",release="BLOCKED",sqlite=env["sqlite"],
                seeds=[r["seed"] for r in rows],commands=n,queries=q,operations=dict(totals),
                committed=dict(actions),markers={k:dict(v) for k,v in seen.items()},
                cleaned=len(rows),scope="synthetic WAL recovery, no media sanitization guarantee",
                budget_ticks=s.r.BUDGET,max_ticks=largest,brier=loss/q)


def _pack(design,rows,env):
    _check(set(env)=={"python","sqlite","psutil","platform","wall_resolution_ns","cpu_resolution_ns"})
    _check(all(_nat(env[k]) and env[k]>0 for k in ("wall_resolution_ns","cpu_resolution_ns")))
    _check(all(type(env[k]) is str and env[k] for k in ("python","sqlite","psutil","platform")))
    phases, peak = {},Counter()
    simultaneous = 0
    ticks = []
    for i,(row,seed) in enumerate(zip(rows,design["seeds"],strict=True)):
        _verify_one(row,i,seed,env)
        ticks.extend((row["worker_cpu_ns"],row["run_cpu_ns"],row["initial_cpu_ns"]))
        for name,wall,cpu,err,lengths in row["calls"]:
            ticks.append(cpu)
            p = phases.setdefault(name,Counter())
            p.update(calls=1,wall_ns=wall,cpu_ns=cpu,zero_wall=int(wall==0),
                     zero_cpu=int(cpu==0),raised=int(err))
            simultaneous = max(simultaneous,sum(v or 0 for v in lengths))
            for k,v in zip(FILES,lengths,strict=True):
                peak[k] = max(peak[k],v or 0)
    total = {}
    for k in ("elapsed_ns","run_wall_ns","worker_cpu_ns","run_cpu_ns",*COUNTERS):
        v = [row[k] for row in rows]
        total[k] = None if None in v else max(v) if k=="peak_rss_bytes" else sum(v)
    stats = dict(stage_totals={k:dict(v) for k,v in phases.items()},worker_totals=total,
                 largest_sampled_files=dict(peak),largest_coexisting_sum=simultaneous,
                 observed_cpu_gcd_ns=gcd(*ticks),
                 required_worker_counters=all(all(row[k] for k in
                     ("worker_cpu_ns","peak_rss_bytes","read_bytes","write_bytes")) for row in rows))
    result = _summary(rows,env)
    bill = dict(status="PARTIAL",release="BLOCKED",all_process_cost="BLOCKED",
                design=design,environment=env,report=result,
                report_sha256=sha256(_encode(result)+b"\n").hexdigest(),rows=rows,summary=stats)
    bill["receipt"] = _hash(bill)
    return bill


def measure(lock_id, output=None, *, fresh=False):
    """Development by default. The exclusive formal file prevents overwrites.

    A partial receipt after interruption is not eligible for replacement.
    There is no automatic retry or worker substitution.
    """
    design,env = _design(lock_id,fresh),_env()
    if fresh and output is None:
        raise ValueError("fresh R73 requires an exclusive output path")
    target = None if output is None else Path(output).open("xb")
    rows = []
    try:
        for i,seed in enumerate(design["seeds"]):
            row = _spawn(f"r73-{i:02}-{seed}",seed)
            rows.append(row)
            _verify_one(row,i,seed,env)
        _check(_design(lock_id,fresh)==design)
        bill = _pack(design,rows,env)
        if target is not None:
            target.write(_encode(bill)+b"\n")
        return bill
    except BaseException:
        if target is not None and not target.tell():
            target.write(_encode(dict(status="PARTIAL",release="BLOCKED",aborted=True,
                                      design=design,rows=rows))+b"\n")
        raise
    finally:
        if target is not None:
            target.close()


def verify(bill,lock_id,*,fresh=False):
    """True means internal consistency, not attestation or cost parity."""
    try:
        design = _design(lock_id,fresh)
        _check(_encode(bill["design"])==_encode(design))
        _check(_encode(_pack(design,bill["rows"],bill["environment"]))==_encode(bill))
        return True
    except (KeyError,IndexError,TypeError,OverflowError,AttributeError) as exc:
        raise ValueError("malformed R73 ledger") from exc


if __name__=="__main__":
    _worker(*sys.argv[1:])
