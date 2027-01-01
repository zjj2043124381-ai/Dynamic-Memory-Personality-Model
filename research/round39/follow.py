"""R39b, same chronological split, previously unused account ranks."""
from pathlib import Path
import json
import sys
import tempfile

import numpy as np

from dmpm.activation_cost import encode
from dmpm.activation import Table, WARM
from dmpm.exit_policy import Episode, Value, account, screen
from dmpm.person_risk import cvar95
from research.round38.late import evidence
from .source import prepare
from .evaluate import scenarios

PROTOCOL = "8380fab542dfa3c71fb12226fad291faca0bcfc4"
POLICIES = ("confirm_return", "confirm_32", "hybrid", "full32",
            "static", "uniform", "window8", "adaptive")


class Confirm(Episode):
    """One likelihood calculation only when the cheap screen passes."""
    def __init__(self, policy, warm, force=False):
        super().__init__(policy, force=force)
        self.prefix = [0.]
        self.checks = 0
        for batch in warm:
            self.observe(batch)

    def observe(self, batch):
        self.prefix.append(self.prefix[-1]+sum(y for _, y in batch)/len(batch))

    def decide(self, t, early, recent, state):
        if len(self.prefix) != t+1:
            raise ValueError("unavailable past or access to future")
        if not self.force and self.start is None:
            if t < 30 or t < self.available or not screen(t, early, recent, *state[5:7]):
                return False
            self.checks += 1
            if evidence(self.prefix, state[2]-state[1]) < 6:
                return False
        return super().decide(t, early, recent, state)


def summarize(data, table, net, force=False):
    report = {}
    keys = POLICIES[:4] if force else POLICIES
    ref = np.array([account(h, "static", table)[1] for h in data])
    for p in keys:
        arm = {"confirm_return": "return", "confirm_32": "full32"}.get(p, p)
        rows, delays = [], []
        checks = unfinished = exposed69 = total_after = 0
        for h in data:
            gate = Confirm(arm, h[:WARM], force) if p.startswith("confirm") else None
            trace = [] if force else None
            rows.append(account(h, arm, table, net, force=force, trace=trace, gate=gate))
            if gate:
                checks += gate.checks
            if force:
                flags = {t for t, on, *_ in trace if on}
                total_after += sum(t >= 70 for t in flags)
                if 69 in flags:
                    exposed69 += 1
                    delay = next((t-70 for t in range(70, 86) if t not in flags), None)
                    if delay is None:
                        unfinished += 1
                    else:
                        delays.append(delay)
        _, loss, starts, active, mass, peak, calls = np.array(rows).T
        delta = loss-ref
        item = dict(mean=float(loss.mean()), vs_static=float(delta.mean()),
                    harmed=int((delta > 1e-14).sum()), helped=int((delta < -1e-14).sum()),
                    tail=float(cvar95(delta)), worst=float(delta.max()), peak=float(peak.max()),
                    offered=int((starts > 0).sum()), starts=int(starts.sum()),
                    checks=checks, active=int(active.sum()), calls=int(calls.sum()),
                    mass=float(mass.sum()))
        if force:
            item.update(active69=exposed69, still_on_at85=unfinished, after70=total_after,
                        median_delay=float(np.median(delays)) if delays else None)
        report[p] = item
    if report["confirm_return"]["starts"] != report["confirm_32"]["starts"]:
        raise ValueError("different starts")
    return report


def checkpoint():
    # Reuse the fitted readout even on machines with a different BLAS build.
    obj = json.loads(Path(__file__).with_name("readout.json").read_bytes())
    if obj["seed"] != 39000 or obj["fit_protocol"] != "1b85c1a79aa952cd0faa927f71731cb94cccfa45":
        raise ValueError("wrong model source")
    hidden = np.random.Generator(np.random.PCG64(obj["seed"])).normal(size=(16, 12))
    coef = np.array(obj["readout"], dtype=float)
    if coef.shape != (28,) or not np.isfinite(coef).all():
        raise ValueError("invalid readout")
    return Table(tuple(obj["default"]), (), (), ()), Value(hidden, coef)


def follow(data):
    if any(len(data[s]) < 2400 for s in ("test", "replication")):
        raise ValueError("incomplete holdout ranks")
    table, net = checkpoint()
    if table.default != (3, 3, 2, 2):
        raise ValueError("different past fit")
    result = dict(status="PARTIAL", release="BLOCKED", protocol=PROTOCOL)
    for s in ("test", "replication"):
        rows = data[s][1600:2400]
        result[s] = dict(accounts=len(rows), batches=sum(len(h)-10 for h in rows),
                         events=sum(len(b) for h in rows for b in h[10:]),
                         arms=summarize(rows, table, net))
    result["synthetic"] = {k: dict(screened=summarize(v, table, net),
                                   forced=summarize(v, table, net, True))
                           for k, v in scenarios(seed=39004)}
    return result


def main(path, output):
    with tempfile.TemporaryDirectory() as td:
        src = Path(td)/"data.json"
        prepare(path, src, size=2400)
        result = follow(json.loads(src.read_bytes())["data"])
        Path(output).write_bytes(encode(result)+b"\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
