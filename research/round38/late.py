"""R38b. Exploratory late-change detector and independent transfer check."""
from __future__ import annotations

from collections import defaultdict
import csv
import io
from math import isfinite, log, sqrt
from pathlib import Path
from statistics import median
import sys
import zipfile

import numpy as np

from dmpm.account_holdout import digest
from dmpm.activation import (LIMIT, WARM, Table, batch_loss, features, mix,
                             replay, safe_fraction)
from dmpm.activation_cost import encode
from dmpm.person_risk import cvar95
from dmpm.recovery_forecast import ARMS, SCALE, Forecast
from .evaluate import scenarios

SNAPSHOT = "696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436"
PROTOCOL = "2d27a20f497c0e13e8b50933d448be70ca19f491"
TABLE = Table((5, 1, 1, 3), (), (), ())
MOVES = ("continuous", "discrete", "uncapped")


def transfer(path):
    payload = Path(path).read_bytes()
    if digest(payload) != SNAPSHOT:
        raise ValueError("incorrect MovieLens snapshot")
    users = defaultdict(lambda: defaultdict(list))
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        def read(name):
            with archive.open("ml-latest-small/"+name+".csv") as raw:
                yield from csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"))

        cues = {r["movieId"]: int("Comedy" in r["genres"].split("|"))
                for r in read("movies")}
        for r in read("ratings"):
            users[r["userId"]][int(r["timestamp"])].append(
                (cues[r["movieId"]], int(float(r["rating"]) >= 4)))
    data = [[u[t] for t in sorted(u)] for u in users.values()
            if min(u) >= 1451606400 and len(u) > WARM]
    if len(users) != 610 or len(data) != 96:
        raise ValueError("support mismatch")
    return data


def nll(s, n):
    # Negative maximized log likelihood. Handle complete separation.
    p = s/n
    if not 0 < p < 1:
        return 0.
    return -s*log(p)-(n-s)*log(1-p)


def evidence(prefix, direction):
    t = len(prefix)-1
    if t < 30:
        return 0.
    best = 0.
    for k in (8, 16, 32):
        if t-k < 16:
            continue
        old, new = prefix[t-k], prefix[t]-prefix[t-k]
        if (new/k-old/(t-k))*direction > 0:
            best = max(best, nll(prefix[t], t)-nll(old, t-k)-nll(new, k))
    return best


def continuous(base, target, spent):
    """Positive root of the worst-case Brier increment for each binary cue."""
    if not isfinite(spent) or spent > LIMIT+1e-12:
        raise ValueError("overspent")
    room = max(0., LIMIT-spent)/2
    fraction = 1.
    for p, q in zip(base, target, strict=True):
        if p == q:
            continue
        a = p if q > p else 1-p
        # z^2 + 2*a*z <= room with z = fraction * abs(q-p).
        distance = room/(sqrt(a*a+room)+a) if room else 0.
        fraction = min(fraction, distance/abs(q-p))
    return fraction


def replay_alarm(history):
    if len(history) <= WARM:
        raise ValueError("no scored batches")
    model = Forecast("uniform")
    prefix = [0.]
    alarms = []
    spend = dict.fromkeys(MOVES, 0.)
    peak = dict.fromkeys(MOVES, 0.)
    count = dict.fromkeys(MOVES, 0)
    total = 0.
    for t, batch in enumerate(history):
        if t >= WARM:
            _, pair = features(model, t)
            base = [mix(x, TABLE.default) for x in pair]
            ref = batch_loss(base, batch)
            total += ref
            if evidence(prefix, pair[0][2]-pair[0][0]) >= 6:
                alarms.append(t)
                target = [x[2]/SCALE for x in pair]
                moves = dict(continuous=continuous(base, target, spend["continuous"]),
                             discrete=safe_fraction(base, target, spend["discrete"]),
                             uncapped=1.)
                for key, f in moves.items():
                    p = [a+f*(b-a) for a, b in zip(base, target)]
                    count[key] += int(f > 0)
                    spend[key] += batch_loss(p, batch)-ref
                    peak[key] = max(peak[key], spend[key])
                    if key != "uncapped" and peak[key] > LIMIT+1e-12:
                        raise ArithmeticError("prefix bound failed")
        model.update(batch)
        prefix.append(prefix[-1]+sum(y for _, y in batch)/len(batch))
    loss = {k: (total+v)/(len(history)-WARM) for k, v in spend.items()}
    return loss, peak, count, alarms


def summarize(data):
    rows = [replay_alarm(h) for h in data]
    alarms = [row[3] for row in rows]
    delays = [min(t for t in a if t >= 50)-50 for a in alarms if any(t >= 50 for t in a)]
    scores = {k: np.array([row[0][k] for row in rows]) for k in MOVES}
    for p in ("static", "hedge", *ARMS):
        scores[p] = np.array([replay(h, p, TABLE)[1] for h in data])
    stats = {}
    for p, loss in scores.items():
        excess = loss-scores["static"]
        item = dict(mean=float(loss.mean()), harm=float(excess.mean()),
                    harmed=int((excess > 1e-14).sum()), helped=int((excess < -1e-14).sum()),
                    paired_tail=float(cvar95(excess)), worst=float(excess.max()))
        if p in MOVES:
            item.update(peak=max(r[1][p] for r in rows), active=sum(r[2][p] for r in rows))
        stats[p] = item
    return dict(accounts=len(data), scored_batches=sum(len(h)-WARM for h in data),
                scored_records=sum(len(b) for h in data for b in h[WARM:]),
                any_alarm=sum(bool(a) for a in alarms), alarms=sum(map(len, alarms)),
                pre50=sum(any(t < 50 for t in a) for a in alarms),
                no_alarm_from50=len(rows)-len(delays),
                median_delay_from50=median(delays) if delays else None, vs_static=stats)


def main(path, target):
    out = dict(protocol=PROTOCOL, snapshot=SNAPSHOT, status="PARTIAL", release="BLOCKED",
               transfer=summarize(transfer(path)),
               simulations={name: summarize(data) for name, data in scenarios(38004)})
    Path(target).write_bytes(encode(out)+b"\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
