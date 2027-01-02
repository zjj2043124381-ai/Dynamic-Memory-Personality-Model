"""Independent R81 replay and R75 historical diagnostics. PARTIAL / BLOCKED.

Build individual vectors from fractions and score by scanning groups of
eligible voters, not by subtracting a row from a production peer table.
The R75 independent dense head refit and its sanitized-key parser are
reused. No new independent data, causal identification or cost pass.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from math import fsum, isfinite, tanh
from statistics import fmean

from research.round75 import replay as prior


ARMS = ("raw_mixed", "raw_route", "raw_sham", "raw_sham_gate", "raw_pool",
        "raw_elsewhere", "route", "mixed", "dual", "mismatch", "mismatch_route",
        "school", "same_key", "personal", "offset", "logit_center", "logit")
ANCHORS = ("logit_center", "logit", "personal")
U = 1_000_000_000


def _assert(ok):
    if not ok:
        raise ValueError("R81 independent replay mismatch")


def _rates(events, base):
    answers = defaultdict(list)
    for k, y in events:
        answers[prior._key(k)].append(prior._bit(y))
    cells = {}
    for k, ys in answers.items():
        r = Fraction(sum(ys)*U, len(ys))
        cells[k] = (r+Fraction(1, 2))//1 - round(U*base(k))
    sub = {k[0] for k in cells}
    subject = {s: sum(v for k, v in cells.items() if k[0] == s)//
               sum(k[0] == s for k in cells) for s in sub}
    return cells, subject


def _sig(x):
    return min(.99, max(.01, .5+.5*tanh(x*.5)))


def _add(p, d):
    return max(.01, min(.99, p+max(-.05, min(.05, d))))


def _ballot(rates, k):
    cells, subjects = rates
    if k[0] not in subjects:
        return (0, 0, 0, 0)
    if k in cells:
        return (1, 1, cells[k], subjects[k[0]])
    return (1, 0, 0, subjects[k[0]])


def _combine(voters, k):
    """Count, matches, exact sum, same-subject sum and disjoint non-match sum."""
    broad, match, other = [], [], []
    for person in voters:
        n, m, exact, sub = _ballot(person, k)
        if n:
            broad.append(sub)
            if m:
                match.append(exact)
            else:
                other.append(sub)
    return len(broad), len(match), sum(match), sum(broad), sum(other)


def _minus(x, y):
    return tuple(a-b for a, b in zip(x, y, strict=True))


def _vote(aggregate, n):
    size, hits, key_sum, broad_sum, other_sum = aggregate
    if not size:
        stage = "no_subject"
    elif not hits:
        stage = "no_key"
    elif hits < 3 or size-hits < 4:
        stage = "thin"
    elif min(abs(key_sum), abs(other_sum)) <= U//2:
        stage = "weak"
    elif (key_sum > 0) != (other_sum > 0):
        stage = "conflict"
    else:
        stage = "agree"
    scale = 1/(U*(8+size))
    shrink = 1/(1+n/4)
    mix = scale*(key_sum+other_sum)*shrink
    return dict(stage=stage, blend=mix, gate=mix if stage == "agree" else 0.,
                dual=broad_sum*scale*shrink, broad=broad_sum*scale,
                exact=key_sum/(U*(8+hits)))


def traces(packet, models):
    """Private per-event iterator for tests. No production scoring imports."""
    target_rows = packet["rows"]
    registry = packet.get("peers", [(s, p, h) for s, p, _, h, _ in target_rows])
    head = models["logit"]["fine"]
    keys = list(map(tuple, head["keys"]))
    rates, offsets = [dict(zip(keys, head[v], strict=True)) for v in ("prior", "offset")]
    beta = head["beta"]
    prior_means, bias_means = [
        [fmean(tab[k] for k in tab if k[0] == s)
         if any(k[0] == s for k in tab) else default for s in (0, 1)]
        for tab, default in ((rates, .5), (offsets, 0.))]
    centers = (lambda k: rates.get(k, .5), lambda k: rates.get(k, prior_means[k[0]]))
    seen, groups = {}, defaultdict(dict)
    for s, p, h in registry:
        _assert(p not in seen)
        seen[p] = s, Counter((tuple(k), y) for k, y in h)
        if s is not None:
            groups[s][p] = tuple(_rates(h, center) for center in centers)
    order = sorted(groups, key=lambda i: sha256(("R81|school|%d" % i).encode()).hexdigest())
    next_school = {s: order[(i+1) % len(order)] for i, s in enumerate(order) if len(order) > 1}

    @lru_cache(None)
    def total(k):
        return _combine((x[0] for people in groups.values() for x in people.values()), k)

    @lru_cache(None)
    def school(s, k, center):
        return _combine((x[center] for x in groups.get(s, {}).values()), k)

    listed = set()
    for s, p, _, history, targets in target_rows:
        h = [(prior._key(k), prior._bit(y)) for k, y in history]
        _assert(p not in listed and seen[p] == (s, Counter(h)))
        listed.add(p)
        ref = _rates(h, centers[1])[0]
        base = ({k: f(k) for k, _ in h} for f in centers)
        raw_values, centered_values = base
        row = []
        for event in targets:
            key = prior._key(event[0])
            j = key[0]
            width = sum(k[0] == j for k in ref)
            intercept = offsets.get(key, bias_means[j])
            ps = {"offset": _sig(intercept)}
            for arm, init, lookup in (("logit", offsets.get(key, 0.), raw_values),
                                      ("logit_center", intercept, centered_values)):
                x = prior._features(h, lookup, key)
                ps[arm] = _sig(init+fsum(a*b for a, b in zip(x, beta, strict=True)))
            signal = [0.]*5
            counts = [0]*5
            for k, val in ref.items():
                for i, keep in enumerate((True, k[0] == j, k[:2] == key[:2], k[3] == key[3], k == key)):
                    if keep:
                        signal[i] += val
                        counts[i] += 1
            ps["personal"] = _sig(intercept+fsum(coef*v/U/(n+pen) for coef, v, n, pen in
                                                zip(beta, signal, counts, prior.SHRINK, strict=True)))
            own = [_combine((x[i] for q, x in groups.get(s, {}).items() if q != p), key)
                   for i in (0, 1)]
            raw, centered = [_vote(summary, width) for summary in own]
            donor, wrong = [_vote(school(next_school.get(s), key, i), width) for i in (0, 1)]
            if s is None:
                pool = away = _vote((0, 0, 0, 0, 0), width)
            else:
                other = _minus(total(key), school(s, key, 0))
                pool = _vote(tuple(x+y for x, y in zip(other, own[0], strict=True)), width)
                away = _vote(other, width)
            for arm, source, which in (
                    ("raw_route", raw, "gate"), ("raw_mixed", raw, "blend"),
                    ("raw_sham", donor, "blend"), ("raw_sham_gate", donor, "gate"),
                    ("raw_pool", pool, "blend"), ("raw_elsewhere", away, "blend")):
                ps[arm] = _add(ps["logit"], source[which])
            for arm, source, which in (
                    ("route", centered, "gate"), ("mixed", centered, "blend"),
                    ("dual", centered, "dual"), ("mismatch", wrong, "dual"),
                    ("mismatch_route", wrong, "gate")):
                ps[arm] = _add(ps["personal"], source[which])
            ps["school"] = _add(ps["offset"], centered["broad"])
            ps["same_key"] = _add(ps["offset"], centered["exact"])
            row.append((ps, dict(seen=key in offsets, status=raw["stage"],
                                 peers=own[0][0], matches=own[0][1])))
        yield row


def compare(train_packet_dict, test_packet_dict, models, scores):
    """Check shared head via an independent dense solve and all 17 loss vectors."""
    train = prior._rows(train_packet_dict, True)
    test = prior._rows(test_packet_dict, False)
    _assert(set(ARMS) == set(models) == set(scores))
    _assert(all(len(v) == len(test) for v in scores.values()))
    fine = prior._old_heads(train)["logit"]["fine"]
    gap = max(prior._gap(dict(arm=a, fine=fine), models[a]) for a in ARMS)
    _assert(gap <= prior.FIT_TOL and all(models[a]["fine"] == models["logit"]["fine"] for a in ARMS))
    support, count, by_user = Counter(), Counter(), defaultdict(list)
    breaches = dict.fromkeys((*ANCHORS, "any"), 0)
    max_gap = 0.
    for i, ((h, obs), row) in enumerate(zip(test, traces(test_packet_dict, models), strict=True)):
        count["people"] += 1
        count["short"] += len(h) <= 4
        count["cold"] += int(not h)
        count["few_aliases"] += len({k for k, _ in h}) <= 4
        count["repeated"] += len({k for k, _ in h}) < len(h)
        errors = {a: [] for a in ARMS}
        danger = set()
        balance = dict.fromkeys(ANCHORS, 0.)
        grouped = defaultdict(list)
        for (_, y), (forecast, details) in zip(obs, row, strict=True):
            count["forecasts"] += 1
            stage = details["status"]
            known = "seen" if details["seen"] else "unseen"
            support[known+"_"+stage] += 1
            for a in ARMS:
                errors[a].append((forecast[a]-y)**2)
            for a in ANCHORS:
                balance[a] += errors[ARMS[0]][-1] - errors[a][-1]
                if balance[a] > .008+1.e-12:
                    danger.add(a)
            for tag in (known, stage, "no_exact" if not details["matches"] else "exact"):
                grouped[tag].append(errors[ARMS[0]][-1]-errors["logit"][-1])
        for tag, gaps in grouped.items():
            by_user[tag].append(fmean(gaps))
        for a in ARMS:
            expected = scores[a][i]
            _assert(type(expected) in (float, int) and isfinite(expected) and 0 <= expected <= 1)
            max_gap = max(max_gap, abs(fmean(errors[a])-expected))
        for a in danger:
            breaches[a] += 1
        breaches["any"] += bool(danger)
    _assert(max_gap <= 1.e-12)
    return dict(counts=dict(count), fit_error=gap, score_error=max_gap, prefixes=breaches,
                support=dict(support), gap_vs_logit={k: dict(n=len(v), gap=fmean(v))
                                                    for k, v in by_user.items()},
                roster="supplied" if "peers" in test_packet_dict else "scored_only")


def development_frame(folder, country):
    """R75 development only. Add unfiltered history, preserve old projection.

    The locked official classroom frame and projected history answer columns
    are reused. The extra projection never indexes a target response column.
    """
    import pandas as pd
    from pathlib import Path
    from research.round50.source import read
    from research.round75 import source, reader
    from .context import require_full
    root = Path(folder)
    code, population, schools, _, mode, digest = source.PINS[country]
    path = root/("bsa"+country.lower()+"m7.sas7bdat")
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("wrong R75 input checksum")
    df = pd.read_sas(path, format="sas7bdat", encoding=None)
    if (not df.columns.is_unique or len(df) != population or not (df["IDCNTRY"] == code).all()
            or len(set(df["IDSCHOOL"])) != schools):
        raise ValueError("R75 population mismatch")
    cols = [(col, key, ans) for col, stage, key, ans in reader.column_map(root, mode)
            if not stage]
    if cols != [(col, key, ans) for col, stage, key, ans in source.mapping(root, mode)
                if not stage]:
        raise ValueError("history assignment disagreement")
    peer_rows = []
    raw = df[["IDSCHOOL", "IDSTUD"] + [c[0] for c in cols]]
    for sid, pid, *answers in raw.itertuples(index=False, name=None):
        if int(sid) != sid or int(pid) != pid or min(pid, sid) < 1:
            raise ValueError("bad membership")
        person = sha256(f"R75|{country}|{int(pid)}".encode()).hexdigest()
        h = [[k, int(x == ans)] for x, (_, k, ans) in zip(answers, cols, strict=True)
             if x in (1, 2, 3, 4)]
        peer_rows.append([int(sid), person, h])
    old = read(root/"r75"/country, "test")[1]
    new = dict(old, peers=peer_rows)
    roster = [[int(s), sha256(f"R75|{country}|{int(p)}".encode()).hexdigest()]
              for s, p in zip(df["IDSCHOOL"], df["IDSTUD"], strict=True)]
    require_full(new, roster)
    return new


def diagnostics(data, models, scores):
    """Descriptive, conditional on the roster. No cluster independence claim."""
    from research.round61.risk import _risk
    from dmpm.activation_cost import encode
    from . import context
    schools = defaultdict(list)
    samples = defaultdict(list)
    samples["cold"] = []
    samples["short"] = []
    samples["few_aliases"] = []
    samples["repeated"] = []
    total = 0
    for i, (s, _, _, h, _) in enumerate(data["rows"]):
        schools[s].append(i)
        distinct = len({tuple(k) for k, y in h})
        for tag, active in (("cold", not h), ("short", len(h) <= 4),
                            ("few_aliases", distinct <= 4), ("repeated", distinct < len(h)),
                            ("distinct", distinct == len(h))):
            if active:
                samples[tag].append(i)
        total += 1
    comps = {}
    for a in ("logit", "logit_center", "raw_route", "raw_sham", "raw_pool", "raw_elsewhere"):
        delta = [p-q for p, q in zip(scores["raw_mixed"], scores[a], strict=True)]
        means = [fmean(delta[i] for i in ids) for ids in schools.values()]
        comps[a] = dict(overall=_risk(delta), equal_school=fmean(means),
                        school_harmed=sum(d > 1.e-14 for d in means), worst_school=max(means),
                        short={tag: dict(n=len(ids), **(_risk([delta[i] for i in ids]) if ids else {}))
                               for tag, ids in samples.items()})
    # Sensitivity to selecting the school frame on target availability.
    # Recompute the score vector after deleting non-responders only.
    trimmed = {k: v for k, v in data.items() if k != "peers"}
    selection = {}
    for a in ("raw_mixed", "raw_sham", "raw_pool", "raw_elsewhere"):
        fewer = context.losses(trimmed, models, a)
        d = [p-q for p, q in zip(fewer, scores[a], strict=True)]
        selection[a] = dict(changed=sum(abs(x) > 1.e-14 for x in d), gap=fmean(d),
                            max_abs=max(map(abs, d)))
    frame = context.compile_model(models, "raw_mixed", data=data).frame
    table, broad, fine, _ = frame
    counts = dict(people=total, schools=len(schools), roster=len(table),
                  with_history=sum(bool(t[1]) for t in table.values()),
                  history_rows=sum(sum(n for _, n in t[1].values()) for t in table.values()),
                  capped_votes=sum(len(t[1]) for t in table.values()),
                  group_cells=len(broad), alias_cells=len(fine),
                  packet_bytes=len(encode(data)), unaugmented_bytes=len(encode(trimmed)),
                  params_bytes=len(encode(models["raw_mixed"])))
    return dict(counts=counts, mean={a: fmean(scores[a]) for a in ARMS},
                paired=comps, scored_only_minus_complete=selection)


def development(folder):
    """In-memory R75 checks. The output contains only aggregates."""
    from pathlib import Path
    from research.round50.source import read
    from . import context
    train = read(Path(folder)/"r68"/"dev", "dev")[1]
    models = context.fit(train)
    rows = {}
    for country in ("FIN", "CHL", "JPN"):
        data = development_frame(folder, country)
        scores = {a: context.losses(data, models, a) for a in ARMS}
        rows[country] = dict(replay=compare(train, data, models, scores),
                            diagnostics=diagnostics(data, models, scores))
    return dict(status="PARTIAL", release="BLOCKED", strict_cost=False,
                new_confirmation=False, panels=rows)


def support_match(data, models):
    """Exploratory falsifier. Replace only the two teacher-peer residual sums.

    Use mean foreign votes at the focal group's exact two counts, same
    prior, people, keys and shrinkage. Realized doses can change. This applies the loss to a
    deterministic plug-in prediction. It is NOT an exact expected score
    under random assignment or an equal-cost competitor. Refuse to fill
    an unsupported required stratum. Keep both selectors on every row,
    leaving the local prediction unchanged in unsupported cases.
    """
    from research.round61.risk import _risk
    from . import context
    if "peers" not in data:
        raise ValueError("history frame required for matching")
    lhead = context.compile_model(models, "logit")
    mhead = context.compile_model(models, "raw_mixed", data=data)
    ahead = context.compile_model(models, "raw_elsewhere", data=data)
    stats = Counter(people=len(data["rows"]), queries=0, no_local=0, unsupported=0,
                    other_prediction=0, changed_sign=0, neither_moved=0)
    local, null, base = [], [], []
    for row in data["rows"]:
        s, _, _, old, targets = row
        r, b = context._channel(context._hist(old), lhead.ref.prior)
        streams = [context.forecasts(row, h) for h in (lhead, mhead)]
        parts = ([], [], [])
        for (k, y), ref, current in zip(targets, *streams, strict=True):
            key = tuple(k)
            width = sum(tag[0] == key[0] for tag in r)
            n, _, m, _, _ = context._evidence(s, key, r, b, mhead.frame, "raw_mixed")
            u, _, v, hit, rest = context._evidence(s, key, r, b, ahead.frame, "raw_elsewhere")
            _assert(n >= m >= 0 and u >= v >= 0)
            stats["queries"] += 1
            stats["no_local"] += int(not n)
            if v < m or u-v < n-m:
                stats["unsupported"] += 1
                other = current
            else:
                blended = (m*hit/v if m else 0.)+((n-m)*rest/(u-v) if n-m else 0.)
                other = _add(ref, blended*4/(U*(4+width)*(8+n)))
                stats["other_prediction"] += abs(other-current) > 1.e-14
                stats["changed_sign"] += (other-ref)*(current-ref) < 0
                stats["neither_moved"] += abs(other-ref)+abs(current-ref) <= 1.e-14
            for dest, probability in zip(parts, (current, other, ref), strict=True):
                dest.append((probability-y)**2)
        for dest, losses in zip((local, null, base), parts, strict=True):
            dest.append(fmean(losses))
    return dict(counts=dict(stats), local=fmean(local), foreign_mean=fmean(null), base=fmean(base),
                local_minus_foreign=_risk([a-b for a, b in zip(local, null, strict=True)]))
