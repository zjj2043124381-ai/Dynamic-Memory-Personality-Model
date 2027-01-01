"""R48 tie-order stress on the reused cohort, independent of the frozen tests.

Keep the calendar, slots, targets and feedback batches. Reverse only the C
records sharing an exact logged 15-minute timestamp, optionally preserving
the entire prefix through the third distinct source. This deliberately
perturbs an arbitrary tie break. It cannot recover actual within-slot order.
No account-level records, timestamps or forecasts are written.
"""
from collections import Counter
from functools import lru_cache
from itertools import groupby
import json
from math import fsum, sqrt
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from dmpm.consensus_strength import ARMS as NEW, predict as proposal
from dmpm.guarded_exit import endpoint, priors
from dmpm.safe_strength import State, predict
from . import source
from .arrival import quarter

MANIFEST = "1d4046bf333fbb93b74439bcb935d1939344197c217ff3f56bda2cdde1177f73"
PREVIOUS = "b10710a46e7ec7ee8ce184fd541af3a3c2aff28dc604acd91071cd910da76e70"
MODES = ("original", "reverse", "fixed_prefix")
ARMS = ("switch", "person48", "q", "window", *NEW)
TAIL = ("q", "window", "person48", "switch")
_tick = lru_cache(maxsize=65536)(quarter)


def possible(batches):
    """Exact coefficient set for arbitrary permutations within each C slot.

    Only first-slot labels per new source can be first. At the cutoff any
    subset filling the remaining places can lead the other new sources.
    """
    seen = set()
    perfect, error = True, False
    for batch in batches:
        fresh = {}
        for src, _, y in batch:
            if y not in (0, 1):
                raise ValueError("binary C labels required")
            if src not in seen:
                fresh.setdefault(src, set()).add(y)
        need = 3-len(seen)
        perfect &= sum(1 in choices for choices in fresh.values()) >= min(need, len(fresh))
        error |= any(0 in choices for choices in fresh.values())
        if len(fresh) >= need:
            return frozenset(w for w, ok in ((.72, perfect), (.85, error)) if ok)
        seen.update(fresh)
    raise ValueError("three distinct C sources required")


def _caps(i, a):
    """Tightest Brier caps across both coefficients for labels 0 and 1."""
    if not (0 <= i <= 1 and 0 <= a <= 1):
        raise ValueError("probabilities required")
    return tuple(min((1-w)*(y-i)**2+w*(y-a)**2 for w in (.72, .85)) for y in (0, 1))


def overlap(i, a):
    """Closed intersection. Lower > upper means no common prediction."""
    u0, u1 = _caps(i, a)
    if i == a:
        return i, i
    return max(min(i, a), 1-sqrt(u1)), min(max(i, a), sqrt(u0))


RESOLUTIONS = ("original", "choose72", "choose85", "midpoint", "minimax")
IDENTIFIED = "9dec456cc86453312b4009a7935aad54616154e4b9bf2c26431d34b21eb42a06"


def resolve(i, a, strong, w, ambiguous):
    """Fix the original anchors. Vary only how an unidentified w is handled.

    Where possible choose the preferred end of the common feasible interval.
    If it is empty the compromise breaches at least one bound. No abstention.
    """
    base = endpoint(i, a, w, strong)
    if not ambiguous:
        return (base,)*len(RESOLUTIONS)
    lo, hi = overlap(i, a)
    if lo <= hi:
        robust = hi if (a > i) == strong else lo
    else:
        b0, b1 = _caps(i, a)
        robust = (1+b0-b1)/2
    return (base, endpoint(i, a, .72, strong), endpoint(i, a, .85, strong),
            endpoint(i, a, .785, strong), robust)


RESOLVED = "f8e3bc77141f13f97c6c9ab6aa0a884cb0e10b74a9f9be0c0e6af3b8f9f0457c"


def partial_order(rows, scores, prior, split):
    """Sharp account-level sensitivity, conditional on fixed anchors and controls.

    The two alternatives in each row are whole-account losses. They are
    identical for accounts whose coefficient is identified. Optimizing
    separately per item would let one account switch its coefficient.
    These are descriptive bounds, never a forecast using future labels.
    """
    n = len(rows)
    if (not 0 < split < n or len(prior) != n or
            any(k not in scores or len(scores[k]) != n for k in TAIL)):
        raise ValueError("inconsistent account counts or bank split")
    alternatives = [(loss[1], loss[2]) for loss, _, _ in rows]
    if any(x not in pair for x, pair in zip(scores["switch"], alternatives, strict=True)):
        raise ValueError("coefficient outside attainable set")
    bounds = {}
    for name, pick in (("lower", min), ("upper", max)):
        values = list(map(pick, alternatives))
        bounds[name] = dict(
            mean=fmean(values), A=fmean(values[:split]), B=fmean(values[split:]),
            above_prior=sum(x-i > 1e-14 for x, i in zip(values, prior, strict=True)),
            paired_tail={b: tail([x-y for x, y in zip(values, scores[b], strict=True)])
                         for b in TAIL})
    return bounds


def stress(history, model, options, rows):
    state = State()
    ambiguous = len(options) == 2
    sums = [0.]*len(RESOLUTIONS)
    outside = [0]*len(sums)
    worst = [0.]*len(sums)
    days = 0
    for ts, cs in history:
        if ts:
            losses = [[] for _ in sums]
            for k, y in ts:
                i, a, strong, _ = state.components(k, model)
                ps = resolve(i, a, strong, state.w, ambiguous)
                if ambiguous:
                    b0, b1 = _caps(i, a)
                for j, p in enumerate(ps):
                    if ambiguous:
                        over = max(0., p*p-b0, (1-p)**2-b1)
                        outside[j] += over > 1e-12
                        worst[j] = max(worst[j], over)
                    losses[j].append((p-y)**2)
            for j, v in enumerate(losses):
                sums[j] += sum(v)/len(ts)
            days += 1
        state.update(cs, model)
    rows.append(([x/days for x in sums], outside, worst))


def summarize_resolutions(rows, scores, prior, split):
    methods = {}
    base = scores["switch"]
    if [x[0] for x, _, _ in rows] != base:
        raise ValueError("different original anchor path")
    for j, name in enumerate(RESOLUTIONS):
        v = [loss[j] for loss, _, _ in rows]
        delta = [x-y for x, y in zip(v, base, strict=True)]
        crossed = [x-i > 1e-14 for x, i in zip(v, prior, strict=True)]
        old = [x-i > 1e-14 for x, i in zip(base, prior, strict=True)]
        methods[name] = dict(mean=fmean(v), A=fmean(v[:split]), B=fmean(v[split:]),
                             above_prior=sum(crossed), paired_tail=tail(delta),
                             spared=sum(x and not y for x, y in zip(old, crossed)),
                             new=sum(y and not x for x, y in zip(old, crossed)),
                             violations=sum(o[j] for _, o, _ in rows),
                             worst_excess=max(r[j] for _, _, r in rows))
    return dict(post_hoc=True, metered=False, previous_sha256=IDENTIFIED, methods=methods,
                scope="Hold original arithmetic and anchor fixed. Change ambiguous accounts only. "
                      "Violations are against the two possible coefficients and both labels. "
                      "Paired tail is relative to original switch.")


def _identify(history, options, w, reversed_w, model, stats, actions=None):
    if w not in options or reversed_w not in options:
        raise ValueError("observed order outside attainable set")
    if actions is not None:
        stress(history, model, options, actions)
    if len(options) == 1:
        stats["only_72" if w == .72 else "only_85"] += 1
        return
    stats["ambiguous_accounts"] += 1
    stats["ambiguous_same_reversed_weight"] += w == reversed_w
    state = State()
    empty, changed, severe = False, False, False
    for targets, context in history:
        for k, _ in targets:  # No observed target labels enter the diagnostic.
            i, a, strong, _ = state.components(k, model)
            lo, hi = overlap(i, a)
            gap = max(0., lo-hi)
            diff = abs(endpoint(i, a, .72, strong)-endpoint(i, a, .85, strong))
            stats["ambiguous_targets"] += 1
            stats["switch_changes"] += diff > 1e-12
            stats["max_switch_change"] = max(stats["max_switch_change"], diff)
            changed |= diff > 1e-12
            if gap:
                empty = True
                severe |= gap > 1e-12
                stats["empty_targets"] += 1
                stats["empty_above_tolerance"] += gap > 1e-12
                stats["max_gap"] = max(stats["max_gap"], gap)
                # Per item: min_p max_{w,y} of Brier minus its corresponding
                # cap. The label-0 excess increases, label-1 excess decreases.
                u0, u1 = _caps(i, a)
                p = min(max(i, a), max(min(i, a), (1+u0-u1)/2))
                bound = max(0., p*p-u0, (1-p)**2-u1)
                stats["max_minimax_brier_excess"] = max(stats["max_minimax_brier_excess"], bound)
        state.update(context, model)
    stats["empty_accounts"] += empty
    stats["empty_accounts_above_tolerance"] += severe
    stats["switch_change_accounts"] += changed


def _prefix(history):
    first, n = {}, 0
    for _, context in history:
        for src, _, y in context:
            n += 1
            first.setdefault(src, y)
            if len(first) == 3:
                return n, .72 if all(first.values()) else .85
    raise ValueError("missing prefix")


def variants(history, events, index, counts, *, audit=None):
    """source.scan numbers problems by sorted ASCII key. Use that same order."""
    rows = sorted(e for e in events if index[e[1]][2] == "C")
    size, w = _prefix(history)
    offset, tied = 0, False
    reverse, fixed, batches = [], [], []
    for targets, context in history:
        raw = rows[offset:offset+len(context)]
        expected = [[index[q][0], index[q][1], y] for _, q, y in raw]
        if expected != context or len({stamp[:10] for stamp, _, _ in raw}) > 1:
            raise ValueError("context packet mismatch")
        rev, keep = [], []
        for stamp, block in groupby(raw, key=lambda e: e[0]):
            _tick(stamp)  # Reject malformed or non-quarter-hour timestamps.
            n = sum(1 for _ in block)
            start = len(rev)
            batch = context[start:start+n]
            batches.append(batch)
            cut = max(0, min(n, size-offset))
            rev.extend(reversed(batch))
            keep.extend(batch[:cut])
            keep.extend(reversed(batch[cut:]))
            offset += n
            counts["slots"] += 1
            if n > 1:
                tied = True
                counts["tied_slots"] += 1
                counts["tied_context_steps"] += n
        reverse.append([targets, rev])
        fixed.append([targets, keep])
    if offset != len(rows) or _prefix(fixed) != (size, w):
        raise ValueError("prefix or context drift")
    counts["context_steps"] += offset
    counts["accounts_with_ties"] += tied
    reversed_w = _prefix(reverse)[1]
    if audit is not None:
        _identify(history, possible(batches), w, reversed_w, *audit)
    counts["reversed_weight_changes"] += reversed_w != w
    counts["reversed_accounts_changed"] += reverse != history
    counts["fixed_prefix_accounts_changed"] += fixed != history
    return history, reverse, fixed


def packets(archive, content, root, counts, *, audit=None):
    with ZipFile(archive) as logs:
        first, keys, index, _ = source.scan(content, logs, False)
        sides, records = source.stream(logs, first, keys, index, False, Counter())
    # Frozen training counts are common to all replays. No retraining.
    for u, bank in sides.items():
        if bank == "fit":
            records.pop(u, None)
    with (root/"test").open("rb") as test, (root/"calendar").open("rb") as calendar:
        for u in sorted(records, key=lambda person: (sides[person], person)):
            events = [(stamp, q, y) for q, (stamp, y) in records.pop(u).items()
                      if y is not None]
            h, dates = source.days(events, index, Counter())
            if not dates:
                continue
            if (test.readline() != encode(h)+b"\n" or
                    calendar.readline() != encode(dates)+b"\n"):
                raise ValueError("frozen account or calendar drift")
            counts[sides[u]] += 1
            counts["days"] += len(dates)
            counts["targets"] += sum(len(t) for t, _ in h)
            yield variants(h, events, index, counts, audit=audit)
        if test.read(1) or calendar.read(1):
            raise ValueError("incomplete packet coverage")


def tail(values):
    """Upper 5% of paired account differences, fractional last account."""
    order = sorted(values, reverse=True)
    k, j = divmod(len(order), 20)
    return (20*fsum(order[:k])+j*order[k])/len(order)


def _forecast(h, arm, model):
    trace = []
    fn = proposal if arm in NEW else predict
    loss = fn(h, arm, model, trace=trace)
    if arm in ("q", "window"):
        trace = [[row[0] for row in day] for day in trace]
    return loss, trace


def replay(rows, model, counts):
    scores = {m: {a: [] for a in ARMS} for m in MODES}
    changed, prior = Counter(), []
    for histories in rows:
        prior.append(predict(histories[0], "item", model))
        for arm in ARMS:
            for mode, h in zip(MODES, histories, strict=True):
                loss, trace = _forecast(h, arm, model)
                scores[mode][arm].append(loss)
                if mode == "original":
                    base = trace
                    continue
                moved = sum(abs(x-y) > 1e-12 for t, z in zip(base, trace, strict=True)
                            for x, y in zip(t, z, strict=True))
                changed[mode, arm, "targets"] += moved
                changed[mode, arm, "accounts"] += moved > 0
    return scores, changed, prior


def run(archive, content, root):
    if (source.checksum(archive) != source.ZIP or source.checksum(content) != source.META
            or source.checksum(root/"manifest") != MANIFEST):
        raise ValueError("unregistered input")
    meta = json.loads((root/"manifest").read_bytes())
    if any(source.checksum(root/key) != h for key, h in meta["hashes"].items()):
        raise ValueError("changed sealed files")
    model = priors(json.loads((root/"fit").read_bytes()))
    counts = Counter()
    stats = Counter()
    actions = []
    rows = packets(archive, content, root, counts, audit=(model, stats, actions))
    scores, changed, prior = replay(rows, model, counts)
    baseline = json.loads(Path(__file__).with_name("consensus.json").read_bytes())
    hashes = baseline["scores"]
    if (any(digest(encode(col)) != hashes[a] for a, col in scores["original"].items())
            or digest(encode(prior)) != hashes["item"]
            or any(counts[s] != meta["flow"][s] for s in ("A", "B"))
            or counts["targets"] != baseline["targets"] or len(prior) != baseline["accounts"]):
        raise ValueError("original score or sample drift")
    result = {}
    for mode, columns in scores.items():
        result[mode] = {}
        for a, values in columns.items():
            pairs = {b: tail([x-y for x, y in zip(values, columns[b], strict=True)])
                     for b in TAIL if b != a}
            result[mode][a] = dict(
                mean=fmean(values), A=fmean(values[:counts["A"]]), B=fmean(values[counts["A"]:]),
                harmed=sum(x-y > 1e-14 for x, y in zip(values, prior, strict=True)),
                changed_targets=changed[mode, a, "targets"],
                changed_accounts=changed[mode, a, "accounts"], paired_cvar95=pairs)
    report = dict(status="PARTIAL", release="BLOCKED", exploratory=True,
                  control="same logged slot only, no reconstruction of true order",
                  manifest=MANIFEST, original_rows_matched=len(prior), counts=counts,
                  change_tolerance=1e-12, results=result)
    if digest(encode(report)+b"\n") != PREVIOUS:
        raise ValueError("earlier tie report drift")
    report["identification"] = dict(
        previous_sha256=PREVIOUS, original_anchors_fixed=True, target_labels_used=False,
        scope="per target, worst coefficient and binary outcome, no realized loss claim",
        max_minimax_probability_distance=stats["max_gap"]/2, **stats)
    if digest(encode(report)+b"\n") != IDENTIFIED:
        raise ValueError("identification report drift")
    report["resolutions"] = summarize_resolutions(actions, scores["original"], prior, counts["A"])
    if digest(encode(report)+b"\n") != RESOLVED:
        raise ValueError("resolution report drift")
    report["account_bounds"] = dict(
        previous_sha256=RESOLVED, metered=False,
        scope="One admissible coefficient per account. Hold all references and anchors fixed. "
              "Ex post extrema use labels and are neither forecasts nor confidence intervals.",
        **partial_order(actions, scores["original"], prior, counts["A"]))
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    for key in ("archive", "content", "root"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    data = encode(run(args.archive, args.content, args.root))+b"\n"
    path = Path(__file__).with_suffix(".json")
    if args.replay:
        if path.read_bytes() != data:
            raise ValueError("tie replay mismatch")
    else:
        with path.open("xb") as f:
            f.write(data)
    print(digest(data))
