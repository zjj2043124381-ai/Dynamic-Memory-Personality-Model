"""External evaluation and falsification checks. See research/round38/PROTOCOL.md."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import platform

import numpy as np
import psutil

from dmpm.activation import LIMIT, POLICIES, WARM, Table, fit, replay
from dmpm.activation_cost import encode, timed
from dmpm.movie_stream import HASHES, load
from dmpm.person_risk import cvar95, paired_risk

PROTOCOL = "a66ad63f809c684e9d995f0f73f257435ee606ca"


def matrix(ledger, split, data):
    if set(ledger) != set(POLICIES):
        raise ValueError("missing arm")
    x = np.array([ledger[p][split] for p in POLICIES], dtype=float)
    if (x.shape != (len(POLICIES), len(data), 6) or not np.isfinite(x).all()
            or np.any(x < 0) or np.any(x[:, :, 1] > 1)
            or np.any(x[:, :, 0] != [len(h)-WARM for h in data])
            or np.any(x[:, :, 2] > x[:, :, 0])
            or np.any(x[:, :, 3:5].sum(axis=2) > x[:, :, 2])
            or np.any(x[0, :, 5] > LIMIT+1e-12)):
        raise ValueError("incomplete or inconsistent score ledger")
    loss = x[:, :, 1].T
    if np.any((loss[:, 0]-loss[:, POLICIES.index("static")])*x[0, :, 0] > x[0, :, 5]+1e-10):
        raise ValueError("final excess not covered by prefix maximum")
    return loss


def quiet(history):
    means = [sum(y for _, y in b)/len(b) for b in history[:WARM]]
    return abs(sum(means[:5])-sum(means[5:])) <= 1+1e-12


def relative(x, ref="static"):
    out = {}
    for p, values in zip(POLICIES, x.T):
        delta = values-x[:, POLICIES.index(ref)]
        out[p] = dict(mean=float(values.mean()), harmed=int((delta > 1e-14).sum()),
                      helped=int((delta < -1e-14).sum()), mean_harm=float(delta.mean()),
                      cvar95_harm=float(cvar95(delta)), worst_harm=float(delta.max()))
    return out


def timing(data, table):
    cells = [Counter() for _ in range(16)]
    effects = []
    for history in data:
        trace = []
        replay(history, "guarded", table, trace=trace)
        n = len(trace)
        requests = sum(ask for _, ask, *_ in trace)
        chosen = sum(g for _, ask, _, g, _ in trace if ask)
        random = sum(g for _, _, _, g, _ in trace) * requests/n
        effects.append((chosen/n, random/n))
        for k, ask, f, g, _ in trace:
            cells[k].update(batches=1, requests=int(ask), admitted=int(f > 0),
                            person_mass=1/n, weighted_gain=g/n)
    actual, matched = np.mean(effects, axis=0)
    return dict(threshold_gain=float(actual), expected_matched_gain=float(matched),
                timing_gain=float(actual-matched), cells=[
                    dict(batches=c["batches"], requested=c["requests"], admitted=c["admitted"],
                         mass=c["person_mass"], observed_advice_gain=(
                             c["weighted_gain"]/c["person_mass"] if c["person_mass"] else None))
                    for c in cells])


def describe(rows):
    n, _, req, blocked, attenuated, _ = np.array(rows).sum(axis=0)
    return dict(batches=int(n), requested=int(req), blocked=int(blocked),
                attenuated=int(attenuated), admitted=int(req-blocked),
                accounts_with_request=sum(r[2] > 0 for r in rows),
                accounts_admitted=sum(r[2] > r[3] for r in rows),
                peak_excess=max(r[5] for r in rows))


def assess(data, ledger, split, table, seed):
    x = matrix(ledger, split, data)
    diagnostics = timing(data, table)
    expected = x[:, POLICIES.index("static")]-x[:, POLICIES.index("threshold")]
    if abs(diagnostics["threshold_gain"]-expected.mean()) > 1e-12:
        raise ValueError("timing replay mismatch")
    risk = paired_risk(x, POLICIES, seed=seed, draws=4000, alpha=.025)
    passed = all(interval is not None and interval[1] < 0
                 for arm in risk["contrasts"].values()
                 for key in ("mean_harm", "delta_cvar95", "cvar95_harm")
                 for interval in (arm[key]["bootstrap_simultaneous"],))
    subset = x[[quiet(h) for h in data]]
    return dict(risk=risk, all_intervals_pass=passed, timing=diagnostics,
                activation=describe(ledger["guarded"][split]),
                quiet_prefix=dict(accounts=len(subset), vs_static=relative(subset)),
                vs_static=relative(x))


def scenarios(seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    high = rng.integers(2, size=(512, 1)).astype(bool)
    u = rng.random((512, 110))
    cue = rng.integers(2, size=u.shape).tolist()
    t = np.arange(110)
    for name, flip in dict(stable=False, reversal=t >= 50, recurrence=(t >= 50) & (t < 80),
                           burst=(t >= 50) & (t < 53), null=False).items():
        probs = .5 if name == "null" else np.where(high ^ flip, .84, .16)
        y = (u < probs).astype(int).tolist()
        data = [[[(a, b)] for a, b in zip(cs, ys)] for cs, ys in zip(cue, y)]
        yield name, data


def stress(table):
    out = {}
    for name, data in scenarios(38003):
        scores = {p: [replay(h, p, table) for h in data] for p in POLICIES}
        x = np.array([scores[p] for p in POLICIES])[:, :, 1].T
        out[name] = dict(vs_static=relative(x), activation=describe(scores["guarded"]))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", action="store_true", help="skip timing, reproduce science only")
    args = parser.parse_args()
    data, support = load(args.folder)
    if args.replay:
        table = fit(data["train"])
        ledger = {p: {s: [replay(h, p, table) for h in data[s]]
                      for s in ("test", "replication")} for p in POLICIES}
        budget = None
    else:
        ledger, budget = timed(data)
        obj = ledger["guarded"]["fit"]
        if (any(ledger[p]["fit"] != obj for p in ("threshold", "conditional"))
                or ledger["static"]["fit"]["default"] != obj["default"]):
            raise ValueError("inconsistent fits")
        table = Table(**obj)
    result = dict(status="PARTIAL", release="BLOCKED", counterfactual="BLOCKED",
                  protocol=PROTOCOL, support=support, inputs=HASHES, fit=asdict(table))
    for i, s in enumerate(("test", "replication")):
        result[s] = assess(data[s], ledger, s, table, 38001+i)
    result["synthetic"] = stress(table)
    args.output.mkdir(parents=True, exist_ok=True)
    if budget is not None:
        budget.update(runtime=dict(python=platform.python_version(), os=platform.system(),
                                   machine=platform.machine(), numpy=np.__version__,
                                   psutil=psutil.__version__), status="PARTIAL", release="BLOCKED")
        (args.output/"budget.json").write_bytes(encode(budget)+b"\n")
    (args.output/"results.json").write_bytes(encode(result)+b"\n")
    print(json.dumps({s: result[s]["activation"] for s in ("test", "replication")}))


if __name__ == "__main__":
    main()
