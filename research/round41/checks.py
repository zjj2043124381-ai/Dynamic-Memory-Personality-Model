"""Post-score accounting checks, not new holdout evidence."""
from math import exp
from pathlib import Path
import sys
import tempfile

from dmpm.activation_cost import encode
from dmpm.early_value import forecast
from dmpm.gain_cells import predict, train
from research.round39.evaluate import scenarios
from .cost import PANELS
from .source import prepare, decode, compress


def decompose(histories):
    accounts = skipped = missed = partial = 0
    lost = reduced = total = 0.
    for h in histories:
        a, b = [], []
        diff = forecast(h, "safe", a)-forecast(h, "value", b)
        if any(x[1:3] != y[1:3] for x, y in zip(a, b, strict=True)):
            raise ValueError("feedback mismatch")
        accounts += 1
        total += diff
        for x, y in zip(a, b):
            p, label, base = x[:3]
            q = y[0]
            gap = (p-q)*(p+q-2*label)/len(a)
            if p == base and q != base:
                skipped += 1
                missed += (base-q)*(base+q-2*label) > 0
                lost += gap
            elif abs(p-q) > 1.e-12:
                partial += 1
                reduced += gap
    if abs(lost+reduced-total) > 1.e-10:
        raise ArithmeticError("ledger imbalance")
    return dict(accounts=accounts, skipped=skipped, skipped_beneficial=missed, partial=partial,
                skipped_delta=lost/accounts, partial_delta=reduced/accounts, total=total/accounts)


def ambiguity(weights):
    # R39 synthetic probabilities before and after a switch are .84 and .16.
    # Recreate the first draw (initial high/low flag) from the frozen stream.
    import numpy as np
    initial = np.random.Generator(np.random.PCG64(41102)).integers(2, size=(512, 1))
    draws = dict(scenarios(seed=41102))
    result = {}
    for t, other in ((53, "noise"), (70, "return70")):
        opposite = 0
        totals = [0., 0.]
        for flag, left, right in zip(initial[:, 0], draws["persistent"], draws[other], strict=True):
            if left[:t] != right[:t] or left[t][0][0] != right[t][0][0]:
                raise ValueError("unmatched information")
            traces = []
            for h in (left, right):
                z = []
                predict([compress(batch) for batch in h[:t+1]], "cells", weights, z)
                traces.append(z[-1][:4])
            if traces[0] != traces[1]:
                raise ValueError("future information")
            _, p, x, y = traces[0]
            d = (y if left[t][0][0] else x)-p
            mu = .16 if flag else .84
            gains = [d*(2*(chance-p)-d) for chance in (mu, 1-mu)]
            opposite += gains[0]*gains[1] < 0
            totals = [a+b for a, b in zip(totals, gains)]
        result[str(t)] = dict(pairs=len(initial), opposite=int(opposite),
                              mean_expected_gains=[z/len(initial) for z in totals])
    return result


def chase(rate):
    """Known repeating labels. Same starting probabilities and two-step feedback."""
    past = []
    loss = 0.
    fast = .5
    for y in (0, 1, 1, 0, 0)*100:
        recent = past[-2:]
        w = 1/(1+exp(-rate*sum(recent)/len(recent))) if recent else .5
        pred = .3+w*(fast-.3)
        loss += (pred-y)**2
        past.append((.3-y)**2-(fast-y)**2)
        fast = .9 if y else .1
    return loss/len(past)


def headroom(histories, coef):
    """Post hoc optimum for each fixed cell and an unpriced two-forecast blend."""
    from dmpm.matched_exit import account
    from dmpm.gain_cells import frames, moments
    from .development import expand
    sums = [[0., 0.] for _ in range(8)]
    rows = []
    for h in histories:
        trace = []
        calibrated = account(expand(h), "calibrated", coef, trace=trace)[0]
        n = len(trace)
        cue_loss = mix_loss = distance = 0.
        for (cell, p, d0, d1, batch), (_, _, _, issued) in zip(frames(h), trace, strict=True):
            a, b = moments(p, d0, d1, batch)
            sums[cell][0] += a/n
            sums[cell][1] += b/n
            for (cue, label) in expand([batch])[0]:
                q = p+(d1 if cue else d0)
                other = issued[cue]/100000
                w = 1/(n*(batch[1]+batch[3]))
                cue_loss += w*(q-label)**2
                mix_loss += w*((q+other)/2-label)**2
                distance += w*(q-other)**2
        if abs(mix_loss-(calibrated+cue_loss)/2+distance/4) > 1.e-12:
            raise ArithmeticError("blend")
        rows.append((calibrated, cue_loss, mix_loss, distance))
    improved = 0.
    for a, b in sums:
        w = min(1., max(0., a/b)) if b > 0 else 0.
        improved += (2*w*a-w*w*b)-(2*a-b)
    n = len(rows)
    c, q, blend, distance = [sum(v)/n for v in zip(*rows)]
    return dict(accounts=n, cue=q, calibrated=c, oracle_gain_vs_cue=improved/n,
                oracle_minus_calibrated=q-c-improved/n, half=blend,
                mean_square_disagreement=distance,
                half_harmed_vs_calibrated=sum(m-k > 1.e-14 for k, _, m, _ in rows))


def report(folder):
    from .development import fit40
    weights = train(decode((Path(folder)/"fit").read_bytes()))
    result = {k: decompose(decode((Path(folder)/k).read_bytes())) for k in PANELS}
    result["headroom"] = headroom(decode((Path(folder)/"extension").read_bytes()), fit40(folder))
    result.update(ambiguity=ambiguity(weights), cyclic={str(k): chase(k) for k in (0, 1, 5, 10)},
                  status="PARTIAL", release="BLOCKED", post_hoc=True)
    return result


def main(archive, output):
    with tempfile.TemporaryDirectory() as td:
        prepare(archive, td, extended=True)
        Path(output).write_bytes(encode(report(td))+b"\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
