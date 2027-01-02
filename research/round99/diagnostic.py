"""R99 exploratory value of a paid audit, fixed development packets only."""
from dataclasses import replace
from itertools import product, combinations
from math import fsum
from statistics import fmean
from . import engine as m, replay, study as s


def polynomial(v):
    # Four patterns: 00, 01, 10, 11 with 1 meaning an accurate checking channel.
    w0, w1, w2, w3 = v
    return (w0, w1+w2-2*w0, w0-w1-w2+w3)


def value(coeff, reliability):
    if not 0 <= reliability <= 1:
        raise ValueError("reliability outside [0, 1]")
    c, b, a = coeff
    return c+reliability*(b+reliability*a)


def threshold(coeff):
    c, b, a = coeff
    if max(b, b+2*a) > 1e-12:
        raise ValueError("nonmonotonic, retain endpoints")
    if value(coeff, 0.) < 0:
        return 0.
    if value(coeff, 1.) >= 0:
        return None
    lo, hi = 0., 1.
    for _ in range(50):
        x = (hi+lo)/2
        if value(coeff, x) >= 0:
            lo = x
        else:
            hi = x
    return hi


def integrate(world="repeat", *, provisional=False):
    arm = 'guard'
    if world not in ("repeat", "hidden", "independent", "long", "late"):
        raise ValueError("need fixed offer and two independent paid bits")
    rows = []
    for seed, person in product(m.DEV, range(4)):
        trial = m.fixture(seed, person, "loop", world)
        indices = m.nominate(trial.tape.offer, arm)
        reference = {}
        if provisional and world != 'late':
            raise ValueError('provisional readout only for a delayed audit')
        for ref in ("hold", "veto"):
            raw = m.run(trial, ref)
            reference[ref] = {kind: s.scores(values, trial)[0] for kind, values in raw[1].items()}
            if ref == "veto":
                veto_values = raw[1]
        traces = []
        for flags in product((0, 1), repeat=2):
            bits = [None]*m.N
            for k, flag in zip(indices, flags, strict=True):
                bits[k] = trial.answers[k]*(2*flag-1)
            forced = replace(trial, receipts=tuple(bits))
            result = m.run(forced, arm)
            replay.check(forced, arm, result)
            # Hypothetical output switching only. Paying to prepare two state
            # branches is unpriced and could alter decisions with a live feedback loop.
            traces.append({name: s.scores(veto_values[name][:12]+v[12:] if provisional else v,
                                          trial)[0] for name, v in result[1].items()})
        rows.append((reference, traces, indices[0]%6 == indices[1]%6))
    out = {}
    for kind in m.MEMORY:
        means = [fmean(t[j][kind] for _, t, _ in rows) for j in range(4)]
        controls = {}
        for ref in ("hold", "veto"):
            base = fmean(a[ref][kind] for a, _, _ in rows)
            coeff = polynomial([v-base+s.FEE for v in means])
            for z in (0., .5, .86, 1.):
                independent = fsum(v*(1-z)**(2-sum(flags))*z**sum(flags)
                                   for v, flags in zip(means, product((0, 1), repeat=2), strict=True))
                if abs(value(coeff, z)-(independent-base+s.FEE)) > 1e-12:
                    raise ValueError("incorrect integration")
            controls[ref] = dict(threshold=threshold(coeff), gap86=value(coeff, .86),
                                 gap100=value(coeff, 1.), polynomial=coeff)
        out[kind] = controls
    return sum(v for _, _, v in rows), out



def uniform():
    """Enumerate every two-key set under the fixed *development* receipts."""
    from collections import Counter
    c = Counter()
    differences = {name: [] for name in m.MEMORY}
    for seed, person in product(m.DEV, range(4)):
        trial = m.fixture(seed, person)
        o = trial.tape.offer
        selected = m.nominate(o, "guard")
        c["targeted_slots"] += 2
        c["same_gate"] += sum(o.cue[k] != o.echo[k] for k in selected)
        for i, j in combinations(range(m.N), 2):
            # random_trace orders by a distinct priority only. Give the desired
            # two keys ranks 0 and 1. Each pair is evaluated once per person.
            order = [i, j]+[k for k in range(m.N) if k not in (i, j)]
            offer = replace(o, rank=tuple(order.index(k) for k in range(m.N)))
            tape = replace(trial.tape, offer=offer)
            eligible = replace(trial, tape=tape)
            c["pairs"] += 1
            for k in (i, j):
                if trial.receipts[k] != o.echo[k]:
                    c["candidate"] += 1
                    if trial.receipts[k] != o.cue[k]:
                        c["suppressed"] += 1
                        c["false_blocked"] += int(o.echo[k] == trial.answers[k])
            # Suppressing non-confirming actions, not freeing the slot or fee.
            masked = replace(eligible, receipts=tuple(v if v == o.cue[k] else None
                                                     for k, v in enumerate(trial.receipts)))
            versions = []
            for packet in (eligible, masked):
                result = m.run(packet, "random_trace")
                replay.check(packet, "random_trace", result)
                if result[0] != (i, j):
                    raise ValueError("selection changed")
                versions.append(result[1])
            for name, d in differences.items():
                a, b = [s.scores(v[name], trial)[0] for v in versions]
                d.append(b-a)
    return dict(counts=dict(c), mean_guard_minus_trace={k: fmean(v) for k, v in differences.items()})


if __name__ == "__main__":
    for mode, early in (("repeat", False), ("late", False), ("late", True)):
        count, values = integrate(mode, provisional=early)
        print(mode, "provisional", early, "shared collisions", count)
        for name in m.MEMORY:
            print(name, values[name]["veto"])
    print(uniform())
