"""R76 development-only isolated policy diagnostics.

One implementation of the streaming interface on a public sequence.
All events are materialized in this benchmark but the gate never looks ahead.
Each call does fresh binds including the necessary shadows. The timer omits
generation, process startup, compilation, external I/O and integrity checks.
No cost ranking, equivalent process price or privacy guarantee follows.
"""
from time import perf_counter_ns, process_time_ns

from . import policy as p


def single(arm, case, branch):
    p.require(arm in p.ARMS and type(branch) is int and branch in (0, 1, 2))
    n = len(case.history)

    def stream(i):
        return tuple(p._run(arm, p.offers(p.before(case, i), case.prefix),
                            p.B, 0, n, exposed=True))

    prefix = stream(branch)
    available, charged = p.end(prefix)
    if arm in ("repair", "refund"):
        shadow = p.end(stream(p.NONE))[0]
        available = min(available, shadow) if arm == "repair" else shadow
    if arm == "common":
        available = min([available] + [p.end(stream(i))[0] for i in range(3) if i != branch])
    if arm == "escrow":
        available = p.B//2
    if arm == "renew":
        available = 3*(p.B//4)
    rows = (x for j, (h, keys) in enumerate(p.epochs(case), 1) for x in p.offers(h, keys, j))
    return p.Path(prefix, available, tuple(p._run(arm, rows, available,
                                                charged, n, exposed=False)))


def benchmark():
    """Optional dev diagnostic only. No benchmark runs on the registered panel."""
    data = tuple(c for seed in p.DEV for c in p.panel(seed))
    runs = []
    for j in range(len(p.ARMS)):
        for arm in p.ARMS[j:] + p.ARMS[:j]:
            start, cpu = perf_counter_ns(), process_time_ns()
            outputs = [single(arm, case, b) for case in data for b in (1, 2)]
            elapsed = process_time_ns()-cpu
            wall = perf_counter_ns()-start
            runs.append(dict(arm=arm, rotation=j, wall_ns=wall, cpu_ns=elapsed))
            if j == 0:
                for i, case in enumerate(data):
                    expected = p.execute(arm, *p.prepare(case), len(case.history))
                    p.require(tuple(outputs[i*2:i*2+2]) == expected[1:])
            del outputs
    return dict(status="PARTIAL", all_process_cost="BLOCKED", runs=runs,
                exposed_paths_per_arm_per_rotation=2*len(data))
