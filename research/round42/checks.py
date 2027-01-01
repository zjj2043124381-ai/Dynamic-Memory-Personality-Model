"""Post hoc on spent panels. No update to the R42 gate or its timing."""
import json
import os
from math import exp, isfinite
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import psutil

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.repair import (WARM, features, frames, teacher, student, cell, choose,
                         score, clip)
from research.round41.source import decode
from .cost import PANELS, check_inputs, histories, models, summarize

SMALL = ("compact", "compact_hard", "compact_safe")
CONTROLS = ("student", "repair", "anchor", "fixed", "uniform", "window8")
ARMS = (*SMALL, *CONTROLS)
SCREEN = "40c19cd04b67905f530afa3da63d220ad4d7f67c"


def align(panel, co):
    stats = [[[0., 0.] for _ in range(2)] for _ in range(8)]
    seen = False
    for h in panel:
        if len(h) <= WARM:
            raise ValueError("short alignment history")
        seen = True
        for state in frames(h):
            t, s, f = state[:3]
            if (t-WARM) % 4 == 0:
                k = cell(state)
            scale = .75 if t < 30 else 1.
            anchor = clip(.055+.91*s+.68*(f-s))
            p = student(state, co)
            a, b, c, e = h[t]
            for row, expert in zip(stats[k], state[-2:]):
                for pos, count, v in ((a, b, p[0]), (c, e, p[1])):
                    base = anchor+scale*(v-anchor)
                    d = scale*(expert-v)
                    denom = (b+e)*(len(h)-WARM)
                    row[0] += d*(pos-count*base)/denom
                    row[1] += count*d*d/denom
    if not seen:
        raise ValueError("empty alignment panel")
    return [choose(z) for z in stats]


def compressed(panel, coef):
    """Both 8-column readouts share the weighted design, not the targets."""
    import numpy as np
    rows, targets, weights = [], [], []
    n = 0
    for h in panel:
        if len(h) <= WARM:
            raise ValueError("short compression history")
        n += 1
        for state, soft in zip(frames(h), teacher(h, coef), strict=True):
            a, b, c, e = h[state[0]]
            for cue, pos, size in ((0, a, b), (1, c, e)):
                if size:
                    rows.append(features(state, cue)[:8])
                    targets.append([soft[cue], pos/size])
                    weights.append(size/(b+e)/(len(h)-WARM))
    if not n:
        raise ValueError("empty compression panel")
    x = np.asarray(rows)
    xt = x.T*(np.asarray(weights)/n)
    reg = np.diag([0.]+[.0001]*7)
    return np.linalg.solve(xt@x+reg, xt@targets).T.tolist()


def compact(h, co, protect=False, trace=None):
    """Fused deployment. No Q state or recent batch buffer."""
    if len(h) <= WARM or len(co) != 8 or not all(map(isfinite, co)):
        raise ValueError("compact support or parameters")
    b0, bs, br, ba, bt, bl, bc, bp = co
    positive, total, pos0, n0 = 1, 2, 1, 2
    f = last = .5
    loss = 0.
    for t, (a, b, c, e) in enumerate(h):
        if t >= WARM:
            s = positive/total
            r = f-s
            v = b0+bs*s+br*r+ba*(r*abs(r))+bt*(r*t/100)+bl*(last-f)
            x = v+bp*(pos0/n0-s)
            y = v+bc+bp*((positive-pos0+1)/(total-n0+2)-s)
            x = .01 if x < .01 else .99 if x > .99 else x
            y = .01 if y < .01 else .99 if y > .99 else y
            if protect and t < 30:
                base = clip(.055+.91*s+.68*r)
                x = base+.75*(x-base)
                y = base+.75*(y-base)
            if trace is not None:
                trace.append((x, y))
            loss += (b*x*x+a*(1-2*x)+e*y*y+c*(1-2*y))/(b+e)
        positive += a+c
        total += b+e
        pos0 += a
        n0 += b
        last = (a+c)/(b+e)
        f += .13*(last-f)
    return loss/(len(h)-WARM)


def cases():
    """Mean vs sum of previous loss gaps. Charge TV of mixture weights."""
    out = {}
    for name, divisor in (("mean", True), ("sum", False)):
        gaps = []
        loss = equal = move = 0.
        prev = .5
        for t, y in enumerate([0, 1, 1, 0, 0]*100):
            b = (.9 if last else .1) if t else .5
            history = gaps[-8:]
            z = sum(history)/(len(history) if divisor and history else 1)
            w = 1/(1+exp(-z))
            loss += ((1-w)*.3+w*b-y)**2
            equal += ((.3+b)/2-y)**2
            move += abs(w-prev)
            gaps.append((.3-y)**2-(b-y)**2)
            prev, last = w, y
        out[name] = dict(loss=loss, equal=equal, movement=move, threshold=(equal-loss)/move)
    out["price_example"] = dict(replace=(1500-540)/1300, append=(1500-540)/1500)
    return out


def panel_scores(raw, arm, model):
    def one(h):
        if arm in SMALL:
            return compact(h, model, arm == "compact_safe")
        return score(h, arm, model)
    return {p: [one(h) for h in decode(raw[p])] for p in PANELS}


def worker(folder, arm, file):
    process = psutil.Process()
    raw = {p: (Path(folder)/p).read_bytes() for p in PANELS}
    artifact = Path(file).with_name(arm).read_bytes() if arm in (*SMALL, "student", "repair") else b""
    body = encode(panel_scores(raw, arm, json.loads(artifact) if artifact else ()))
    with open(file, "xb") as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    hashes = {p: digest(b) for p, b in raw.items()}
    output = digest(body)
    rss = getattr(process.memory_info(), "peak_wset", None)
    if rss is None and sys.platform.startswith("linux"):
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    io = process.io_counters() if hasattr(process, "io_counters") else None
    print(json.dumps(dict(cpu_ns=time.process_time_ns(), peak_rss_bytes=rss,
                          payload_bytes=sum(map(len, raw.values()))+len(artifact),
                          persisted_bytes=len(body), source=hashes, outcome=output,
                          read_bytes=getattr(io, "read_bytes", None),
                          write_bytes=getattr(io, "write_bytes", None))))


def measure(folder, params, budget):
    times = {p: [] for p in ARMS}
    scores = {}
    with tempfile.TemporaryDirectory() as td:
        for p in ARMS:
            if params[p]:
                (Path(td)/p).write_bytes(encode(params[p]))
        for trial in range(3):
            j = trial*4
            for pos, p in enumerate(ARMS[j:]+ARMS[:j]):
                file = Path(td)/f"{trial}-{pos}"
                cmd = [sys.executable, "-B", "-m", "research.round42.checks",
                       str(folder), p, str(file)]
                start = time.perf_counter_ns()
                run = subprocess.run(cmd, check=True, capture_output=True, timeout=180)
                ns = time.perf_counter_ns()-start
                row = json.loads(run.stdout)
                data = file.read_bytes()
                if (row.pop("outcome") != digest(data) or scores.setdefault(p, data) != data
                        or row.pop("source") != {k: budget["source"][k] for k in PANELS}
                        or p in CONTROLS and digest(data) != budget["scores"][p]):
                    raise ValueError("score disagreement")
                times[p].append(dict(row, position=pos, trial=trial, elapsed_ns=ns))
    return summarize(times, ARMS, CONTROLS), {p: digest(v) for p, v in scores.items()}


def analyze(folder, reference, target, replay=False):
    import numpy as np
    from dmpm.person_risk import cvar95
    from .evaluate import incidence
    budget = json.loads(Path(reference).read_bytes())
    if check_inputs(folder) != budget["source"]:
        raise ValueError("panel mismatch")
    params = models(folder)
    soft, hard = compressed(histories(folder, "student"), params["teacher"])
    params.update(compact=soft, compact_hard=hard, compact_safe=soft)
    aligned = dict(co=params["student"]["co"], table=align(
        histories(folder, "router"), params["student"]["co"]))
    if replay:
        reference = json.loads(Path(target).read_bytes())
        cost, hashes = reference["serve"], reference["scores"]
        runs = {p: [{k: v for k, v in r.items() if k not in ("complete", "violations", "units")}
                    for r in row["runs"]] for p, row in cost["arms"].items()}
        if summarize(runs, ARMS, CONTROLS) != cost:
            raise ValueError("bad counters")
    else:
        cost, hashes = measure(folder, params, budget)
    result = dict(status="PARTIAL", release="BLOCKED", post_hoc=True, plan=SCREEN, serve=cost,
                  scores=hashes, aligned_table=aligned["table"], soft=soft, hard=hard, cases=cases())
    raw = {p: (Path(folder)/p).read_bytes() for p in PANELS}
    rows = {p: panel_scores(raw, p, params[p]) for p in ARMS}
    if ({p: digest(encode(v)) for p, v in rows.items()} != hashes or
            any(hashes[p] != budget["scores"][p] for p in CONTROLS)):
        raise ValueError("reference mismatch")
    for k in PANELS:
        h = list(decode(raw[k]))
        values = {p: np.array(s[k]) for p, s in rows.items()}
        values["aligned"] = np.array([score(x, "repair", aligned) for x in h])
        anchor, uni = values["anchor"], values["uniform"]
        result[k] = {}
        short = np.array([len(x) <= 30 for x in h])
        early = [x[:30] for x in h]
        baseline = np.array([score(x, "anchor") for x in early])
        for p, v in values.items():
            first = np.array([compact(x, params[p], p == "compact_safe") if p in SMALL else
                              score(x, "repair", aligned) if p == "aligned" else score(x, p, params[p])
                              for x in early])
            result[k][p] = dict(loss=float(v.mean()), harmed=int((v-anchor > 1e-14).sum()),
                                cvar_vs_uniform=float(cvar95(v-uni)),
                                cvar_vs_anchor=float(cvar95(v-anchor)), short_n=int(short.sum()),
                                short_mean=float(v[short].mean()),
                                short_harm=int((v[short]-anchor[short] > 1e-14).sum()),
                                early_mean=float(first.mean()), early_harm=int((first-baseline > 1e-14).sum()))
        d = incidence(values["aligned"], values["repair"], anchor)
        result[k]["alignment_switch"] = {p: d[p] for p in ("new", "spared")}
    body = encode(result)+b"\n"
    if replay:
        if Path(target).read_bytes() != body:
            raise ValueError("exploratory replay mismatch")
    else:
        with Path(target).open("xb") as f:
            f.write(body)
    print(digest(body))


if __name__ == "__main__":
    if sys.argv[1] in ("run", "replay"):
        analyze(*sys.argv[2:], replay=sys.argv[1] == "replay")
    else:
        worker(*sys.argv[1:])
