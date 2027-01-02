"""Independent dev-only execution timer, no private data or production price."""
from collections import defaultdict
from hashlib import sha256
from statistics import median
from time import perf_counter_ns, process_time_ns

from . import options as o


def benchmark():
    train, cal, test = (tuple(c for seed in group for c in o.panel(seed))
                        for group in (o.TRAIN, o.CAL, o.CHECK))
    start = perf_counter_ns()
    model = o.fit(train)
    fitted = perf_counter_ns()-start
    start = perf_counter_ns()
    penalty = o.calibrate(model, cal)
    held = perf_counter_ns()-start
    rows = defaultdict(list)
    signatures = {}
    for r in range(len(o.ARMS)):
        for arm in o.ARMS[r:]+o.ARMS[:r]:
            t, cpu = perf_counter_ns(), process_time_ns()
            out = [tuple(o.run(c, model, arm, penalty)) for c in test]
            elapsed = process_time_ns()-cpu
            rows[arm].append((perf_counter_ns()-t, elapsed))
            token = sha256(repr(out).encode()).hexdigest()
            o.require(signatures.setdefault(arm, token) == token)
            del out
    return dict(status="PARTIAL", process_cost="BLOCKED", train_wall_ns=fitted,
                calibration_wall_ns=held, opportunities=sum(c.total for c in test),
                per_arm={a:dict(wall_median_ns=median(t for t, c in v),
                                cpu_sum_ns=sum(c for t, c in v), rotations=len(v),
                                cpu_zero=sum(c == 0 for t,c in v)) for a,v in rows.items()})
