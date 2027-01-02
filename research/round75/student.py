"""R75. Two-subject empirical linear shrinkage for anonymous transfers.

Treat a pupil's history as correlated measurements. Use fit-only moments
of responses across subjects and across distinct and repeated aliases.
The pure student sees only query subject. The prespecified "known" hybrid
adds an offset only if the fit schools supplied a target for this key.
No unknown key receives a fine intercept or a hidden topic.
A repeated alias need not mean the same item or an independent event.
The estimated covariance is associative, not evidence of a causal link.

This is a moment-based approximation to a linear random-effects model.
It has no sequence updates and no test feedback. Workbook order, person,
school, country, target count, and target answers never enter predictions.
Conditional transfer of prior evidence is distinct from borrowing another
subject's prior success rate. No individual or transport guarantee follows.
PARTIAL / BLOCKED.
"""
from collections import defaultdict
from math import fsum, isfinite
from statistics import fmean
from typing import NamedTuple

from research.round66 import anonymous as m
from research.round68 import reserve


LOCAL = ("known", "student", "own", "iid", "flat")
ARMS = (*LOCAL, "reserve", "memory", "logit", "logit_center", "pooled", "subject")
ANCHORS = ("memory", "logit", "pooled")
FLOOR = 1.e-6


def _subject(key):
    if (len(key) != 4 or type(key[0]) is not int or key[0] not in (0, 1)
            or type(key[1]) is not int or key[1] < 0 or type(key[2]) is not int or key[2] != -1
            or type(key[3]) is not int or key[3] < 0):
        raise ValueError("expected one of two anonymous school subjects")
    return key[0]


def _group(events):
    """Coalesce before floating point operations, without using position."""
    groups = ({}, {})
    for key, y in events:
        store = groups[_subject(key)]
        label = m._binary(y)
        tag = key[1], key[3]
        old = store.get(tag)
        if old is None:
            store[tag] = [1, label]
        else:
            old[0] += 1
            old[1] += label
    return tuple(sorted(g.values()) for g in groups)


def _totals(values):
    n = hits = within = both = residual = 0
    for size, y in values:
        n += size
        hits += y
        within += size*(size-1)
        both += y*(y-1)
        residual += y*(size-1)
    return n, hits, within, both, residual


def _moments(groups):
    """Equal eligible pupils per moment, not equal ordered item pairs.

    An alias with n valid responses contributes n(n-1) ordered pairs.
    Subtracting these from all distinct pairs leaves between-alias support.
    The covariance estimates are constrained for numerical safety. Actual
    booklet assignment can violate the exchangeability approximation.
    """
    records = [tuple(map(_totals, g)) for g in groups]
    means = []
    for s in (0, 1):
        rates = [row[s][1]/row[s][0] for row in records if row[s][0]]
        means.append((fsum(rates)+2)/(len(rates)+4))
    same, different, across = ([], []), ([], []), []
    for row in records:
        if row[0][0] and row[1][0]:
            across.append((row[0][1]/row[0][0]-means[0])*(row[1][1]/row[1][0]-means[1]))
        for s, (n, y, within, both, one) in enumerate(row):
            mu = means[s]
            all_pairs = n*(n-1)
            same_sum = both-2*mu*one+within*mu*mu
            total_sum = y*(y-1)-2*mu*y*(n-1)+all_pairs*mu*mu
            if within:
                same[s].append(same_sum/within)
            if all_pairs > within:
                different[s].append((total_sum-same_sum)/(all_pairs-within))
    variance, noise, rho = [], [], []
    for s, mu in enumerate(means):
        marginal = mu*(1-mu)
        between = fsum(different[s])/(len(different[s])+16)
        latent = min(.9*marginal, max(FLOOR, between))
        variance.append(latent)
        noise.append(marginal-latent)
        repeat = (fsum(same[s])+16*latent)/(len(same[s])+16)
        rho.append(min(.95, max(0., (repeat-latent)/noise[-1])))
    shared = min(*variance, max(0., fsum(across)/(len(across)+16)))
    return dict(mean=means, variance=variance, noise=noise, rho=rho, shared=shared)


def _evidence(values, mu, correlation):
    """Effective precision and centered signal. Exact aliases are exchangeable."""
    mass = residual = 0.
    for n, hits in values:
        denom = 1+correlation*(n-1)
        mass += n/denom
        residual += (hits-n*mu)/denom
    return mass, residual


def _estimate(grouped, moments, arm):
    # Fields are residual means scaled by effective support. For subject
    # s, the other subject j supplies a prior with center C*x_j/D_j and
    # variance V_s-C^2/D_j. Then update with s. This is the Schur complement
    # of the two-observation best linear predictor.
    var, noise = moments["variance"], moments["noise"]
    cells = [_evidence(grouped[s], moments["mean"][s], 0. if arm == "iid" else moments["rho"][s])
             for s in (0, 1)]
    if arm == "flat":
        value = (cells[0][1]+cells[1][1])/(cells[0][0]+cells[1][0]+sum(noise)/sum(var))
        return value, value
    result = []
    cov = 0. if arm == "own" else moments["shared"]
    for s in (0, 1):
        j = 1-s
        ny, effect = cells[s]
        nx, other = cells[j]
        scale = cov/(noise[j]+nx*var[j])
        prior = scale*other
        uncertainty = var[s]-scale*nx*cov
        result.append((noise[s]*prior+uncertainty*effect)/(noise[s]+ny*uncertainty))
    return tuple(result)


def _targets(targets):
    n, y = [0, 0], [0, 0]
    for key, value in targets:
        s = _subject(key)
        n[s] += 1
        y[s] += m._binary(value)
    return n, y


def _train(groups, outcomes, moments, arm):
    """Two affine transfer calibrations. Every pupil has one unit of mass.

    Penalize the slope about identity (unit penalty) and the offset about
    the preceding wave subject mean (four pseudo-pupils). No alias offsets.
    """
    totals = [[4., 0., 0., 4.*mu, 0.] for mu in moments["mean"]]
    eligible = 0
    for hist, (n, hits) in zip(groups, outcomes, strict=True):
        count = n[0]+n[1]
        if not count:
            continue
        eligible += 1
        for s, x in enumerate(_estimate(hist, moments, arm)):
            w, y = n[s]/count, hits[s]/count
            t = totals[s]
            t[0] += w
            t[1] += w*x
            t[2] += w*x*x
            t[3] += y
            t[4] += y*x
    if not eligible:
        raise ValueError("no fit target")
    weights = []
    for n, x, xx, y, xy in totals:
        slope = max(0., min(2., (1+xy-x*y/n)/(1+xx-x*x/n)))
        weights.append([(y-slope*x)/n, slope])
    return dict(arm=arm, moments=moments, coefficients=weights, frozen=True)


def _known(trained, groups, rows):
    """One fit-only correction per seen key; no intercept for unseen keys."""
    totals = defaultdict(lambda: [0., 4.])
    for hist, row in zip(groups, rows, strict=True):
        target = row[4]
        if not target:
            continue
        values = _probabilities(hist, trained["moments"], trained["coefficients"], "student")
        w = 1/len(target)
        for key, truth in sorted((tuple(key), y) for key, y in target):
            block = totals[key]
            block[0] += w*(truth-values[key[0]])
            block[1] += w
    return dict(trained, arm="known",
                offsets=[[list(key), total/n] for key, (total, n) in sorted(totals.items())])


def _other(packet, arm):
    if arm == "logit_center":
        return dict(arm=arm, fine=m.fit(packet, "logit"))
    return reserve.fit(packet, arm)


def fit(data, arm=None):
    """Train from R68 projected development format. No target-country fit."""
    if arm is not None and arm not in ARMS:
        raise ValueError("unknown arm")
    packet = m._packet(data, True)
    if arm is None or arm in LOCAL:
        groups = [_group(row[3]) for row in packet["rows"]]
        outcomes = [_targets(row[4]) for row in packet["rows"]]
        moments = _moments(groups)
        if arm is not None:
            if arm == "known":
                return _known(_train(groups, outcomes, moments, "student"), groups, packet["rows"])
            return _train(groups, outcomes, moments, arm)
        local = {a: _train(groups, outcomes, moments, a) for a in LOCAL[1:]}
        local["known"] = _known(local["student"], groups, packet["rows"])
        return {a: local[a] if a in LOCAL else _other(packet, a) for a in ARMS}
    return _other(packet, arm)


def subset(model, arm):
    if arm not in ARMS or arm not in model or model[arm].get("arm") != arm:
        raise ValueError("incorrect R75 arm")
    return model[arm]


class Compiled(NamedTuple):
    arm: str
    core: object


class _SubjectMeans(dict):
    """Control: preserve every known coefficient, improve OOV fallback only."""
    def __init__(self, values, default):
        super().__init__(values)
        sums = defaultdict(list)
        for key, val in values.items():
            sums[key[0]].append(val)
        self.means = {s: fmean(x) for s, x in sums.items()}
        self.default = default

    def get(self, key, default=None):
        return super().get(key, self.means.get(key[0], self.default))


def _centered(model, *, history=True, query=True):
    head = m.compile_model(model["fine"], "logit")
    return head._replace(prior=_SubjectMeans(head.prior, .5) if history else head.prior,
                         offsets=_SubjectMeans(head.offsets, 0.) if query else head.offsets)


def compile_model(model, arm="known"):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    if "arm" not in model:
        model = subset(model, arm)
    if model.get("arm") != arm:
        raise ValueError("wrong arm")
    if arm == "logit_center":
        return Compiled(arm, _centered(model))
    if arm not in LOCAL:
        return Compiled(arm, reserve.compile_model(model, arm))
    stats, weights = model["moments"], model["coefficients"]
    vectors = [stats[k] for k in ("mean", "variance", "noise", "rho")]
    scalars = [stats["shared"]]+[v for group in (*vectors, *weights) for v in group]
    if (model.get("frozen") is not True or len(weights) != 2 or
            any(len(v) != 2 for v in (*weights, *vectors)) or
            any(type(v) not in (int, float) or not isfinite(v) for v in scalars) or
            any(not 0 < x < 1 for x in stats["mean"]) or
            any(not 0 < x <= .25 for x in stats["variance"]+stats["noise"]) or
            not 0 <= stats["shared"] <= min(stats["variance"]) or
            any(not 0 <= x <= .95 for x in stats["rho"]) or any(not 0 <= w[1] <= 2 for w in weights)):
        raise ValueError("invalid empirical moments")
    offsets = {}
    if ("offsets" in model) != (arm == "known"):
        raise ValueError("unexpected key offsets")
    for key, shift in model.get("offsets", []):
        _subject(key)
        if tuple(key) in offsets or type(shift) not in (int, float) or not -1 <= shift <= 1:
            raise ValueError("invalid key offset")
        offsets[tuple(key)] = shift
    if arm == "known" and not offsets:
        raise ValueError("empty correction lookup")
    return Compiled(arm, (stats, weights, offsets))


def _probabilities(grouped, moments, weights, arm):
    centered = _estimate(grouped, moments, arm)
    return tuple(min(.99, max(.01, y+b*x)) for (y, b), x in zip(weights, centered, strict=True))


def forecasts(row, compiled):
    if compiled.arm == "logit_center":
        yield from m.forecasts(row, compiled.core)
        return
    if compiled.arm not in LOCAL:
        yield from reserve.forecasts(row, compiled.core)
        return
    moments, weights, offsets = compiled.core
    result = _probabilities(_group(row[3]), moments, weights, compiled.arm)
    for event in row[4]:
        key = event[0]
        value = result[_subject(key)]
        if offsets:
            value = min(.99, max(.01, value+offsets.get(tuple(key), 0.)))
        yield value


def losses(data, model, arm="known"):
    packet = m._packet(data, False)
    head = compile_model(model, arm)
    return [fmean((p-m._binary(event[1]))**2
                  for p, event in zip(forecasts(row, head), row[4], strict=True))
            for row in packet["rows"]]



def _italy(raw, omit=None):
    """Projected development rows for private reproduction. Never return test."""
    keys = [m.visible(x) for x in raw["items"]]
    seen, split, train, hold = set(), {}, [], []
    for school, pupil, fold, old, new in raw["rows"]:
        if (fold not in ("fit", "first", "recover") or pupil in seen
                or split.setdefault(school, fold) != fold):
            raise ValueError("expected disjoint development schools")
        seen.add(pupil)
        fitting = fold == "fit"
        history = [[list(keys[j]), y] for j, y in old
                   if not fitting or omit is None or keys[j][:2] != omit]
        target = [[list(keys[j]), y] for j, y in new
                  if omit is None or (keys[j][:2] != omit) == fitting]
        if target or (fitting and history):
            (train if fitting else hold).append([school, pupil, fold, history, target])
    return (dict(schema=m.SCHEMA, rows=train, stage="dev"),
            dict(schema=m.SCHEMA, rows=hold, stage="validation"))


def conflict(low, high):
    """Minimum worst regret for one shared p, against opposed anchors.

    A zero label favors the lower anchor; a one label favors the upper.
    At low >= high the feasible interval contains a zero-regret choice.
    """
    if any(type(p) not in (int, float) or not 0 <= p <= 1 for p in (low, high)):
        raise ValueError("anchor outside [0,1]")
    if low >= high:
        return 0.
    center = (low*low+high*(2-high))/2
    return (center-low)*(center+low)


def witness(data, models):
    """First prediction only. Includes a lower bound using realized labels.

    Each memory-equivalent group shares a score. With opposing labels and
    disjoint admissible score intervals, at least one pupil in that group
    necessarily fails. One counts only one failure per such group. Full
    canonical history + current key is the stricter collision condition.
    Counts cannot be added across representations. No identities emitted.
    """
    packet = m._packet(data, False)
    groups = {name: defaultdict(list) for name in ("same_input", "known", "student")}
    heads = [compile_model(models, a) for a in ANCHORS]
    before = 0
    for row in packet["rows"]:
        key, y = row[4][0]
        p = [next(forecasts(row, c)) for c in heads]
        before += conflict(min(p), max(p)) > .008+1e-10
        old = tuple(sorted((tuple(k), v) for k, v in row[3]))
        counts = tuple(tuple(map(tuple, g)) for g in _group(row[3]))
        for name, query in (("same_input", (old, tuple(key))), ("known", (counts, tuple(key))),
                            ("student", (counts, _subject(key)))):
            groups[name][query].append((m._binary(y), min(p), max(p)))
    result = dict(people=len(packet["rows"]), first_impossible_any_label=before,
                  threshold=.008, numerical_margin=1e-10, first_only=True)
    for name, bins in groups.items():
        repeated = opposite = impossible = 0
        for batch in bins.values():
            repeated += len(batch) > 1
            lo = [low for label, low, _ in batch if label == 0]
            hi = [high for label, _, high in batch if label == 1]
            if lo and hi:
                opposite += 1
                impossible += conflict(min(lo), max(hi)) > .008+1e-10
        result[name] = dict(groups=len(bins), repeated=repeated, opposing=opposite,
                            observed_failures_lower_bound=impossible)
    return result


def _scores(scores, indices):
    if not indices:
        return dict(people=0)
    output = {}
    n = len(indices)
    for arm, values in scores.items():
        gaps = [scores["known"][i]-values[i] for i in indices]
        order = sorted(gaps, reverse=True)
        tail = fsum(x*min(20, n-20*j) for j, x in enumerate(order[:(n+19)//20]))/n
        output[arm] = dict(brier=fmean(values[i] for i in indices), paired_tail5=tail,
                           harmed=sum(x > 1e-14 for x in gaps), helped=sum(x < -1e-14 for x in gaps))
    return dict(people=n, results=output)


def development(raw):
    """Italian calibration and leave-one-content-domain-out diagnostics.

    Each fit omits one domain in BOTH fit waves. The scored pupils retain
    their own entire historical wave, including otherwise untrained domains.
    Concatenate all held forecasts per pupil before averaging. These are
    dependent diagnostic refits, not six external replications.
    """
    train, hold = _italy(raw)
    models = fit(train)
    scores = {a: losses(hold, models[a], a) for a in ARMS}
    controls = {"history_center_only": (True, False), "query_center_only": (False, True)}
    domains = sorted({tuple(k[:2]) for k in raw["items"]})
    accum = {a: defaultdict(list) for a in (*ARMS, *controls)}
    for domain in domains:
        partial, sample = _italy(raw, domain)
        heads = fit(partial)
        for arm in accum:
            if arm in controls:
                history, query = controls[arm]
                core = _centered(heads["logit_center"], history=history, query=query)
                head = Compiled("logit_center", core)
            else:
                head = compile_model(heads[arm], arm)
            for row in sample["rows"]:
                accum[arm][row[1]].extend((p-y)**2 for p, (_, y) in
                                          zip(forecasts(row, head), row[4], strict=True))
    rows = hold["rows"]
    hidden = {a: [fmean(parts[pupil]) for _, pupil, _, _, _ in rows] for a, parts in accum.items()}
    if hidden["known"] != hidden["student"]:
        raise ArithmeticError("unseen alias correction")
    if any(len(parts[row[1]]) != len(row[4]) for parts in accum.values() for row in rows):
        raise ArithmeticError("missing or duplicated held forecast")
    out = {}
    for fold in ("first", "recover"):
        ids = [i for i, row in enumerate(rows) if row[2] == fold]
        short = [i for i in ids if len(rows[i][3]) <= 4]
        out[fold] = dict(known=_scores(scores, ids), masked_fit_domains=_scores(hidden, ids),
                         short_known=_scores(scores, short), short_masked=_scores(hidden, short),
                         forecasts=sum(len(rows[i][4]) for i in ids))
    return dict(status="PARTIAL", release="BLOCKED", development_only=True, domains=len(domains),
                fit_people=len(train["rows"]), fit_queries=sum(len(r[4]) for r in train["rows"]),
                first_witness=witness(hold, models), panels=out)

def _measure(phase, arm):
    """Development-only private stdin. Emit aggregate counters, never scores."""
    import json
    import psutil
    import sys
    import time
    from hashlib import sha256
    from dmpm.activation_cost import encode
    proc = psutil.Process()
    if phase not in ("serve", "full") or arm not in ARMS:
        raise ValueError("bad benchmark argument")
    header, data = sys.stdin.buffer.readline(), sys.stdin.buffer.read()
    cpu = time.process_time_ns()
    wall = time.perf_counter_ns()
    params = json.loads(header)
    if phase == "full":
        params = fit(params, arm)
    phase_ns = time.perf_counter_ns()-wall
    test = json.loads(data)
    if test.get("stage") != "validation":
        raise ValueError("development benchmark only")
    scores = losses(test, params, arm)
    output = encode(scores)
    elapsed = time.perf_counter_ns()-wall
    cpu = time.process_time_ns()-cpu
    peak = getattr(proc.memory_info(), "peak_wset", None)
    if peak is None and sys.platform.startswith("linux"):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    print(json.dumps(dict(people=len(scores), average=fmean(scores),
                          digest=sha256(output).hexdigest(), elapsed_ns=elapsed,
                          parameter_ns=phase_ns, cpu_ns=cpu, peak_rss=peak,
                          input_bytes=len(header)+len(data), output_bytes=len(output))))


def benchmark(raw, repeats=3, arms=ARMS):
    """Fresh workers over Italian calibration only. Not a formal R66 receipt.

    No files are written. The inner clock starts after loading byte buffers
    and covers decoding, optional full fitting, service and score encoding.
    Outer time includes child process startup and anonymous pipe transfer.
    Reproduction from the repository root uses the same Python interpreter.
    """
    import json
    import os
    import subprocess
    import sys
    import time
    from dmpm.activation_cost import encode
    if (type(repeats) is not int or repeats < 1 or not arms or
            len(set(arms)) != len(arms) or not set(arms).issubset(ARMS)):
        raise ValueError("invalid development meter")
    train, hold = _italy(raw)
    train_bytes, data = encode(train), encode(hold)
    payload = {a: encode(fit(train, a)) for a in arms}
    rows = []
    expected = {}
    for phase in ("serve", "full"):
        for trial in range(repeats):
            offset = 4*trial % len(arms)
            order = arms[offset:]+arms[:offset]
            for pos, arm in enumerate(order):
                body = (payload[arm] if phase == "serve" else train_bytes)+b"\n"+data
                cmd = [sys.executable, "-B", "-m", "research.round75.student", "--dev-worker", phase, arm]
                env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
                start = time.perf_counter_ns()
                output = subprocess.run(cmd, input=body, capture_output=True, env=env, check=True)
                result = json.loads(output.stdout)
                result.update(outer_ns=time.perf_counter_ns()-start, arm=arm, phase=phase, trial=trial, position=pos)
                if result["digest"] != expected.setdefault(arm, result["digest"]):
                    raise ArithmeticError("service drift")
                rows.append(result)
    return dict(status="PARTIAL", release="BLOCKED", strict_process_cost=False, clock="see benchmark",
                calibration_only=True, python=sys.version.split()[0], system=sys.platform,
                parameters_bytes={k: len(data) for k, data in payload.items()}, rows=rows)


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["--dev-worker"]:
        _measure(*sys.argv[2:])
    else:
        from research.round54.cost import worker
        worker(*sys.argv[1:], engine=sys.modules[__name__])
