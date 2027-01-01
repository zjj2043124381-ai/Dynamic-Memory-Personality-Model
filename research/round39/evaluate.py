"""R39 scientific report, with separate inference and metered worker paths."""
from collections import Counter
import json
from pathlib import Path
import platform
import sys
import tempfile

import numpy as np
import psutil

from dmpm.activation import LIMIT, WARM
from dmpm.activation_cost import encode
from dmpm.exit_policy import ARMS, EXITS, WORKERS, account, train
from dmpm.person_risk import cvar95, paired_risk
from .cost import run, timed
from .source import SHA, prepare

PROTOCOL = "1b85c1a79aa952cd0faa927f71731cb94cccfa45"


def assess(data, ledger, split, seed):
    if set(ledger) != set(WORKERS):
        raise ValueError("missing control")
    for p in (*EXITS, "dense"):
        if ledger[p]["weights"] != ledger["static"]["weights"]:
            raise ValueError("different default")
    a = np.asarray([ledger[p][split] for p in WORKERS], dtype=float)
    if (a.shape != (len(WORKERS), len(data), 7) or np.any(~np.isfinite(a))
            or np.any(a < 0) or np.any(a[:, :, 1] > 1)
            or np.any(a[:, :, 0] != [len(h)-WARM for h in data])
            or np.any(a[:, :, 5] > LIMIT+1e-12)
            or np.any(a[:, :, 3] > a[:, :, 0]) or np.any(a[:, :, 4] > a[:, :, 3])
            or np.any(a[:, :, 6] > a[:, :, 0])):
        raise ValueError("bad denominator, telemetry or score")
    if (not np.array_equal(a[0, :, :-1], a[-1, :, :-1])
            or not np.array_equal(a[-1, :, 0], a[-1, :, 6])
            or np.any(a[:len(EXITS), :, 2] != a[0, :, 2])):
        raise ValueError("offers, predictions or dense replay disagree")
    x = a[:-1, :, 1].T
    ref = x[:, ARMS.index("static")]
    outcomes = {}
    for p, rows in zip(WORKERS, a):
        n, loss, offers, active, mass, peak, calls = rows.T
        delta = loss-ref
        if p in (*EXITS, "dense") and np.any(n*delta > peak+1e-10):
            raise ValueError("path allowance exceeded")
        outcomes[p] = dict(harmed=int((delta > 1e-14).sum()),
                           helped=int((delta < -1e-14).sum()),
                           tail=float(cvar95(delta)), worst=float(delta.max()),
                           mean_delta=float(delta.mean()), offers=int(offers.sum()),
                           exposed=int((offers > 0).sum()), active=int(active.sum()),
                           mass=float(mass.sum()), calls=int(calls.sum()), peak=float(peak.max()))
    effects = {}
    harmed = x[:, 0]-ref > 1e-14
    for k in EXITS[1:]:
        other = x[:, ARMS.index(k)]-ref > 1e-14
        effects[k] = dict(new=int((harmed & ~other).sum()),
                          spared=int((~harmed & other).sum()),
                          net_rate=float(harmed.mean()-other.mean()))
    risk = paired_risk(x, ARMS, seed=seed, draws=4000, alpha=.025)
    passed = all(interval is not None and interval[1] < 0
                 for arm in risk["contrasts"].values()
                 for k in ("mean_harm", "delta_cvar95", "cvar95_harm")
                 for interval in (arm[k]["bootstrap_simultaneous"],))
    incidence = all(effects[k]["net_rate"] <= 0 for k in ("fixed8", "full32"))
    return dict(risk=risk, vs_static=outcomes, harm_switches=effects,
                intervals_pass=passed, incidence_pass=incidence, dense_parity=True)


def scenarios(n=512, seed=39001):
    rng = np.random.Generator(np.random.PCG64(seed))
    high = rng.integers(2, size=(n, 1)).astype(bool)
    u = rng.random((n, 110))
    cues = rng.integers(2, size=u.shape).tolist()
    t = np.arange(110)
    for name, flip in dict(stable=False, noise=(t >= 50) & (t < 53),
                           persistent=t >= 50, return70=(t >= 50) & (t < 70)).items():
        targets = (u < np.where(high ^ flip, .84, .16)).astype(int).tolist()
        yield name, [[[(c, y)] for c, y in zip(cs, ys)] for cs, ys in zip(cues, targets)]


def diagnostics(table, net):
    result = {}
    for name, sample in scenarios():
        ref = np.array([account(h, "static", table)[1] for h in sample])
        result[name] = {}
        for forced in (False, True):
            measures = {}
            for policy in EXITS:
                rows = []
                stats = Counter()
                delays = []
                for h in sample:
                    trace = []
                    rows.append(account(h, policy, table, net, force=forced, trace=trace))
                    flags = {t for t, on, *_ in trace if on}
                    stats["active_before50"] += int(any(t < 50 for t in flags))
                    stats["active_after50"] += int(any(t >= 50 for t in flags))
                    stats["active_by69"] += int(any(50 <= t < 70 for t in flags))
                    stats["active_at69"] += int(69 in flags)
                    stats["post_return_batches"] += sum(t >= 70 for t in flags)
                    if forced:
                        if 54 not in flags:
                            raise ValueError("forced onset mismatch")
                        stats["exit_before70"] += int(69 not in flags)
                    if 69 in flags:
                        delay = next((t-70 for t in range(70, 86) if t not in flags), None)
                        if delay is None:
                            stats["no_exit_before86"] += 1
                        else:
                            delays.append(delay)
                _, loss, offers, active, mass, _, calls = np.asarray(rows).T
                delta = loss-ref
                measures[policy] = dict(
                    accounts=len(rows), mean=float(loss.mean()), delta=float(delta.mean()),
                    harmed=int((delta > 1e-14).sum()), helped=int((delta < -1e-14).sum()),
                    tail=float(cvar95(delta)), offered=int((offers > 0).sum()),
                    active=int(active.sum()), calls=int(calls.sum()), mass=float(mass.sum()),
                    exited_by85=len(delays), no_exit_before86=stats["no_exit_before86"],
                    median_delay=float(np.median(delays)) if delays else None,
                    counts=dict(stats))
            result[name]["forced" if forced else "screened"] = measures
    return result


def report(payload, ledger):
    data = payload["data"]
    table, net = train(data["train"], "hybrid")
    if list(table.default) != ledger["hybrid"]["weights"]:
        raise ValueError("refit mismatch")
    out = dict(status="PARTIAL", release="BLOCKED", causal_effect="BLOCKED",
               protocol=PROTOCOL, archive=SHA, support=payload["support"],
               runtime=dict(python=platform.python_version(), numpy=np.__version__,
                            psutil=psutil.__version__, os=platform.system()),
               default=table.default)
    for i, s in enumerate(("test", "replication")):
        out[s] = assess(data[s], ledger, s, 39002+i)
    out["synthetic"] = diagnostics(table, net)
    return out


def main(archive, output, *extra):
    if extra not in ((), ("--replay",)):
        raise ValueError("usage: archive output [--replay]")
    path = Path(output)
    path.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as td:
        source = Path(td)/"cohorts.json"
        prepare(archive, source)
        payload = json.loads(source.read_bytes())
        if extra:
            ledger = {p: run(payload["data"], p) for p in WORKERS}
        else:
            ledger, cost = timed(source)
            (path/"budget.json").write_bytes(encode(cost)+b"\n")
        (path/"results.json").write_bytes(encode(report(payload, ledger))+b"\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
