"""Post-score R68 transfer and interference diagnostics. PARTIAL / BLOCKED.

Replay every ordered path BEFORE stratification. First refers to first
occurrence in the registered workbook, not the pupil's first exposure.
A fitted alias is a key in the fitted table, not a claim of reliable support.
An alias repeated in prior history may denote entirely different questions.

The two sparse controls disable the domain-intercept shift. Both have
the same per-person worst-label cap as reserve, not necessarily the same
spend, move count, CPU time or service cost. Sparse open additionally
permits an exact-channel closure on an unfitted query. Fitted parameters
and lookup taxonomies are never updated from scored targets.

Context challenges zero only the selected old residuals in the frozen
memory forecast, preserving sample counts, all denominators and the exact
alias. They measure predictive interference, not causal irrelevance.
Remapping replays from a fresh balance on the full alternate path. Even
unchanged queries may be affected by other history or previous charges.
"""
from collections import Counter, defaultdict
from math import fsum
from statistics import fmean

from . import reserve as r


EPS = 1e-14
GROUPS = ("all", "short", "cold", "unfitted_first", "unfitted_repeat",
          "unfitted_prior", "unfitted_conflict", "fitted_no_prior",
          "fitted_prior", "fitted_conflict")
MASKS = ("same_domain", "other_domain", "other_subject")


def _classify(key, support, old, seen):
    if key not in support:
        if not old:
            return "unfitted_repeat" if key in seen else "unfitted_first"
        return "unfitted_conflict" if len(old) > 1 else "unfitted_prior"
    if not old:
        return "fitted_no_prior"
    return "fitted_conflict" if len(old) > 1 else "fitted_prior"


def _masked(core, history, key):
    """Stateless memory only. Sum nuisance terms once per distinct query."""
    head = core.fine
    terms = defaultdict(lambda: [0, defaultdict(float)])
    for old, value in history:
        k = tuple(old)
        group = ("exact" if k == key else "same_domain" if k[:2] == key[:2]
                 else "other_domain" if k[0] == key[0] else "other_subject")
        for channel in r.m._channels(k, head.arm):
            count = terms[channel]
            count[0] += 1
            count[1][group] += value-head.prior.get(k, .5)
    base = head.offsets.get(key, .5)
    scores = {}
    cells = [terms[c] for c in r.m._channels(key, head.arm)]
    for exclude in (None, *MASKS):
        parts = [fsum(v for category, v in residual.items() if category != exclude)
                 / (n+shrink) * b
                 for (n, residual), shrink, b in zip(cells, r.m.SHRINK, head.beta, strict=True)]
        scores[exclude] = r.s._clip(base+fsum(parts))
    return scores


def _replay(row, heads):
    # Remove outcomes/identity from all queries, even in the remapping.
    probe = (None, None, None, row[3], [[e[0]] for e in row[4]])
    paths = {name: list(r.forecasts(probe, h)) for name, h in heads.items() if name != "sparse"}
    raw = r.s.forecasts(probe, heads["sparse"])
    balances = dict(sparse=r.BUDGET, sparse_open=r.BUDGET)
    for name in (*balances, *MASKS):
        paths[name] = []
    cache = {}
    support = heads["reserve"].core.lookup
    for q, offer, event in zip(paths["memory"], raw, probe[4], strict=True):
        key = tuple(event[0])
        for name, balance in balances.items():
            proposal = q if name == "sparse" and key not in support else offer
            admitted, balances[name] = r.admit(q, proposal, balance)
            paths[name].append(admitted)
        if key not in cache:
            cache[key] = _masked(heads["memory"].core, row[3], key)
        if abs(cache[key][None]-q) > 1e-12:
            raise ArithmeticError("unmasked memory drift")
        for name in MASKS:
            paths[name].append(cache[key][name])
    paid = {}
    for name in ("reserve", "fixed", *balances):
        debits = [r.charge(p, q) for p, q in zip(paths[name], paths["memory"], strict=True)]
        if sum(debits) > r.BUDGET:
            raise ArithmeticError("person reserve exceeded")
        paid[name] = sum(debits), sum(d > 0 for d in debits)
    return paths, paid


def _aligned(row, alt, forward, inverse, support):
    # Numerical IDs of *other unseen domains* can also shift when one new
    # domain becomes known. Check a consistent, one-to-one relabeling.
    if row[:3] != alt[:3]:
        raise ValueError("pupil or fold changed")
    for i in (3, 4):
        for (a, y), (b, z) in zip(row[i], alt[i], strict=True):
            if type(z) is not int or y != z or a[0] != b[0] or a[2:] != b[2:]:
                raise ValueError("remapped outcome or key changed")
            old, new = tuple(a[:2]), tuple(b[:2])
            if (forward.setdefault(old, new) != new or inverse.setdefault(new, old) != old
                    or (tuple(a) in support and a != b)):
                raise ValueError("invalid domain relabeling")


def _summary(values):
    """Pupil-balanced within each stratum. Harm includes the full denominator."""
    if not values:
        return dict(people=0)
    by_name = {}
    for name, differences in values.items():
        # Outer average over pupils, inner over selected events per pupil.
        avg = [fmean(group) for group in differences]
        by_name[name] = dict(delta=fmean(avg), harmed=sum(x > EPS for x in avg),
                             helped=sum(x < -EPS for x in avg),
                             positive=fmean(max(0., x) for x in avg))
    first = next(iter(values.values()))
    return dict(people=len(first), events=sum(map(len, first)), contrasts=by_name)


def report(projected_test, models, remapped=None):
    """Return aggregates only. Optional second packet must be row-aligned."""
    packet = r.m._packet(projected_test, False)
    if not packet["rows"]:
        raise ValueError("empty transfer panel")
    other = r.m._packet(remapped, False) if remapped is not None else None
    if other is not None and packet["stage"] != other["stage"]:
        raise ValueError("different stages")
    heads = {a: r.compile_model(models, a) for a in ("memory", "reserve", "fixed")}
    if not all(heads[a].core.fine == heads["memory"].core.fine for a in ("reserve", "fixed")):
        raise ValueError("incompatible memory references")
    heads["sparse"] = r.s.compile_model(dict(arm="sparse", fine=models["memory"]["fine"]), "sparse")
    support = heads["reserve"].core.lookup
    groups = {k: defaultdict(list) for k in GROUPS}
    if other is not None:
        groups.update({k: defaultdict(list) for k in ("new_support", "same_support")})
    accounting = defaultdict(Counter)
    forward, inverse = {}, {}
    pairs = (other["rows"] if other is not None else [None]*len(packet["rows"]))
    for row, alt in zip(packet["rows"], pairs, strict=True):
        paths, paid = _replay(row, heads)
        for arm, (ticks, moves) in paid.items():
            accounting[arm].update(moves=moves, positive_spend=int(ticks > 0), total_ticks=ticks)
            accounting[arm]["max_ticks"] = max(ticks, accounting[arm]["max_ticks"])
        if alt is not None:
            _aligned(row, alt, forward, inverse, support)
            replacement, _ = _replay(alt, heads)
        old, seen = defaultdict(set), set()
        for k, y in row[3]:
            old[tuple(k)].add(y)
        own = defaultdict(lambda: defaultdict(list))
        for j, (k, y) in enumerate(row[4]):
            key = tuple(k)
            strata = ["all", _classify(key, support, old[key], seen)]
            seen.add(key)
            if len(row[3]) <= 4:
                strata.append("short")
            if not row[3]:
                strata.append("cold")
            loss = {a: (seq[j]-y)**2 for a, seq in paths.items()}
            delta = {a: loss["reserve"]-loss[a] for a in ("memory", "fixed", "sparse", "sparse_open")}
            delta.update({a: loss["memory"]-loss[a] for a in MASKS})
            if alt is not None:
                changed = key not in support and tuple(alt[4][j][0]) in support
                strata.append("new_support" if changed else "same_support")
                delta["remap"] = (replacement["reserve"][j]-y)**2-loss["reserve"]
            for group in strata:
                for name, value in delta.items():
                    own[group][name].append(value)
        for group, measures in own.items():
            for name, vector in measures.items():
                groups[group][name].append(vector)
    return dict(status="PARTIAL", release="BLOCKED", exploratory=True, process_cost_tested=False,
                definitions=dict(arms="reserve minus named control", masks="memory minus masked memory",
                                 remap="remapped reserve minus original reserve",
                                 positive="mean positive part of paired pupil gap, all pupils in stratum",
                                 history="unfitted_prior and fitted_prior exclude mixed historical answers"),
                cap_ticks=r.BUDGET, charges={k: dict(v) for k, v in accounting.items()},
                panels={k: _summary(v) for k, v in groups.items()})
