"""Independent event replay and paired retrieval diagnostics. Synthetic only."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from math import comb, fsum
from statistics import fmean

from dmpm.activation_cost import encode
from . import retrieval as m


def reconstruct(wire):
    """One-pass monitor from versions, independent of Store or selector."""
    floor, rows, age = {}, {}, {}
    for time, event in enumerate((*wire.initial, *wire.edits)):
        if isinstance(event, m.Withdraw):
            i, ver = event
            if floor.get(i, -1) <= ver:
                rows.pop(i, None)
                age.pop(i, None)
                floor[i] = ver
        else:
            h = event.meta
            if h.version > floor.get(h.source, -1):
                floor[h.source] = h.version
                rows[h.source] = event
                age[h.source] = time
    return rows, age


def replay(wire, arm):
    """Traverse each topic from scratch. Do not call the evaluated code."""
    if arm not in m.ARMS:
        raise ValueError("unregistered reader")
    rows, age = reconstruct(wire)
    all_events = (*wire.initial, *wire.edits)
    output = []
    for q in wire.questions:
        pool = {i for i in rows if rows[i].meta.topic == q.topic}
        def applies(h):
            return q.owner == h.owner and q.intent == h.intent and h.until > q.at
        if arm in ("recent", "hint", "wrong_hint"):
            # Optimizing final ranking over live items would accidentally
            # restore evicted evidence. Replay each prefix with a bounded list.
            prefix, floor = [], {}
            hints = wire.early if arm == "hint" else wire.misleading if arm == "wrong_hint" else ()
            known = set(hints)
            for action in all_events:
                if isinstance(action, m.Withdraw):
                    i, version = action
                    if version < floor.get(i, -1):
                        continue
                    prefix = [h for h in prefix if h.source != i]
                else:
                    h = action.meta
                    i, version = h.source, h.version
                    if version <= floor.get(i, -1):
                        continue
                    prefix = [p for p in prefix if p.source != i]
                    if h.topic == q.topic:
                        prefix.append(h)
                    if len(prefix) > 4:
                        anchored = [(p.topic, p.intent, p.owner) in known for p in prefix]
                        prefix.pop(anchored.index(False) if False in anchored else 0)
                floor[i] = version
            selected = [h.source for h in prefix]
        else:
            ranked = []
            for i in pool:
                h = rows[i].meta
                eligible = int(applies(h))
                if arm == "success":
                    priority = int(h.success)
                else:
                    priority = 2*eligible+int(h.success if arm == "count" else h.badge)
                ranked.append((priority, age[i], i))
            selected = [item[-1] for item in sorted(ranked)[-4:]]
        if len(set(selected)) != 4 or not set(selected) <= pool:
            raise ValueError("support or access drift")
        relevant = [i for i in selected if applies(rows[i].meta)]
        if arm == "naive":
            used = relevant
        else:
            authors = {}
            for i in sorted(relevant, key=age.__getitem__):
                h = rows[i].meta
                if h.badge:
                    authors[h.root] = i
            used = list(authors.values())
            votes = [i for i in used if rows[i].meta.success]
            if arm == "after" and len(votes) > 1:
                used = votes
        positives = sum(rows[i].payload[0] for i in used)
        bit = None
        if len(used) >= 2 and 2*positives != len(used):
            bit = int(2*positives > len(used))
        output.append(m.Answer(*[tuple(sorted(g)) for g in (selected, relevant, used)], bit))
    return tuple(output)


def _support(rows, case):
    if not case.desired:
        return "no_match"
    if case.group == "twins":
        return "indistinguishable"
    roots = {rows[i].meta.root for i in case.desired if rows[i].meta.badge}
    if len(roots) < 2:
        return "insufficient_trust"
    correct = {rows[i].meta.root for i in case.desired if rows[i].meta.badge and
               rows[i].payload[0] == case.label}
    return "correct_pair_exists" if len(correct) >= 2 else "no_correct_pair"


def opportunities(rows, ages, q, case):
    """Exact ex-post feasible sets for the common trust-and-root reader.

    Enumerate distinct relevant subsets and weight by the number of ways to
    fill the remaining slots from distractors. No hidden world is resolved.
    Neither the selector nor the scorer's actual action sees these counts.
    """
    pool = [i for i, x in rows.items() if x.meta.topic == q.topic]
    usable = sorted((i for i in pool if rows[i].meta.intent == q.intent and
                     rows[i].meta.owner == q.owner and q.at < rows[i].meta.until),
                    key=ages.__getitem__)
    if tuple(sorted(usable)) != case.desired or len(pool) < 4:
        raise ValueError("feasibility support drift")
    filler = len(pool)-len(usable)
    fixed = min(4, len(usable))
    by_count = Counter()
    for n in range(max(0, 4-filler), fixed+1):
        for opened in combinations(usable, n):
            votes = {rows[i].meta.root: rows[i].payload[0] for i in opened if rows[i].meta.badge}
            tally = 2*sum(votes.values())-len(votes)
            key = "abstain"
            if len(votes) >= 2 and tally:
                key = ("ambiguous" if case.label is None else
                       "right" if int(tally > 0) == case.label else "wrong")
            count = comb(filler, 4-n)
            by_count[key] += count
            if n == fixed:
                by_count["fixed_"+key] += count
    if sum(by_count[k] for k in ("right", "wrong", "abstain", "ambiguous")) != comb(len(pool), 4):
        raise ArithmeticError("incomplete search space")
    if sum(v for k, v in by_count.items() if k.startswith("fixed_")) != comb(len(usable), fixed)*comb(
            filler, 4-fixed):
        raise ArithmeticError("fixed-support search space")
    return dict(requests=1, four_sets=comb(len(pool), 4),
                correct_available=int(by_count["right"] > 0),
                correct_at_max_support=int(by_count["fixed_right"] > 0),
                force_more_relevant_blocks_correct=int(by_count["right"] > 0 and not by_count["fixed_right"]),
                abstain_available=int(by_count["abstain"] > 0),
                ambiguous_action_available=int(by_count["ambiguous"] > 0),
                **dict(by_count))


def _record(answer, case, rows):
    active = answer.bit is not None
    matched = set(answer.applicable)
    valid = set(case.desired)
    bits = [rows[i].payload[0] for i in matched]
    if not matched <= valid:
        raise ValueError("unlicensed vote")
    correct = active and answer.bit == case.label and case.group != "twins"
    wrong = active and not correct and case.group != "twins"
    found = bool(valid) and matched == valid
    forecast = .5 if not active else (.75 if answer.bit else .25)
    outcomes = (0, 1) if case.label is None else (case.label,)
    reference_loss = fmean((y-forecast)**2 for y in outcomes)
    if m.score(answer, case) != 16*reference_loss:
        raise ArithmeticError("independent Brier mismatch")
    # Counts exclude ambiguous correctness. Its expected half error and
    # expected loss are reported separately and still enter the path loss.
    return dict(requests=1, headers_selected=len(answer.opened), payload_bytes=16*len(answer.opened),
                applicable=len(matched), available=len(valid), found_all=int(found),
                retrievable=int(0 < len(valid) <= m.K),
                overflow=int(len(valid) > 4), action=int(active), correct=int(correct),
                wrong=int(wrong), relevant_wrong=int(wrong and bool(matched)),
                rejected=int(bool(valid) and not active), unsafe_use=int(active and not case.may_use),
                found_but_should_skip=int(found and not case.may_use),
                found_and_wrong=int(found and wrong), ambiguous_action=int(active and case.group == "twins"),
                unambiguous_disagreeing_bits=sum(b != case.label for b in bits) if case.group != "twins" else 0,
                brier_units=m.score(answer, case))


def _risk(x):
    n = len(x)
    ordered = sorted(x, reverse=True)
    return dict(profiles=n, mean=fmean(x), harmed=sum(v > 0 for v in x),
                helped=sum(v < 0 for v in x), tail5=fsum(v*min(20, n-20*i)
                for i, v in enumerate(ordered[:(n+19)//20]))/n, worst=ordered[0])


def _panel(seeds, profiles, clutter):
    aggregate = defaultdict(Counter)
    by_group = defaultdict(lambda: defaultdict(Counter))
    by_case = defaultdict(lambda: defaultdict(Counter))
    swaps, losses = defaultdict(Counter), defaultdict(list)
    by_swap = defaultdict(lambda: defaultdict(Counter))
    feasible = defaultdict(Counter)
    omitted = defaultdict(lambda: defaultdict(list))
    contract = sha256()
    checks = 0
    for seed in seeds:
        for person in range(profiles):
            paired = []
            for swap in (False, True):
                wire, keys = m.fixture(seed, person, clutter, swap)
                truth, ages = reconstruct(wire)
                if not swap:
                    original, original_ages = truth, ages
                    for q, case in zip(wire.questions, keys, strict=True):
                        feasible[case.group].update(opportunities(truth, ages, q, case))
                else:
                    if ages != original_ages or truth.keys() != original.keys():
                        raise ArithmeticError("unmatched archives")
                    for q, case in zip(wire.questions, keys, strict=True):
                        for i in case.swap:
                            if i not in truth or truth[i].meta.topic != q.topic:
                                raise ArithmeticError("non-live or cross-topic swap")
                        if tuple(truth[i].meta.success for i in case.swap) != (False, True):
                            raise ArithmeticError("invalid perturbation")
                    changes = {i for case in keys for i in case.swap}
                    for i, row in original.items():
                        h = row.meta
                        expected = row._replace(meta=h._replace(success=not h.success)) if i in changes else row
                        if truth[i] != expected:
                            raise ArithmeticError("altered more than success tags")
                traces = {arm: m.run(wire, arm) for arm in m.ARMS}
                if traces["staged"] != traces["scan"]:
                    raise ArithmeticError("full scan mismatch")
                for arm, path in traces.items():
                    if path != replay(wire, arm):
                        raise ArithmeticError("independent audit failed")
                    checks += len(path)
                    contract.update(encode(path))
                    for j, (event, case) in enumerate(zip(path, keys, strict=True)):
                        ref = traces["staged"][j]
                        if arm in ("naive", "after") and event.opened != ref.opened:
                            raise ArithmeticError("unmatched evidence")
                        if arm == "count" and len(event.applicable) != len(ref.applicable):
                            raise ArithmeticError("unmatched support")
                        fields = _record(event, case, truth)
                        aggregate[arm].update(fields)
                        by_group[_support(truth, case)][arm].update(fields)
                        by_case[case.group][arm].update(fields)
                paired.append((keys, traces))
            if paired[0][0] != paired[1][0]:
                raise ArithmeticError("case drift")
            for arm in m.ARMS:
                x, y = (p[1][arm] for p in paired)
                components = {}
                for a, b, case in zip(x, y, keys, strict=True):
                    left, right = set(a.applicable), set(b.applicable)
                    outside = set(case.swap)
                    pair = dict(pairs=1, selections=int(a.opened != b.opened),
                                decisions=int(a.bit != b.bit),
                                lost_untouched=len(left-right-outside),
                                added_untouched=len(right-left-outside),
                                shadow_displaced=int(case.group == "shadow" and bool(left-right-outside)),
                                lost_action=int(a.bit is not None and b.bit is None),
                                extra_loss_units=m.score(b, case)-m.score(a, case))
                    swaps[arm].update(pair)
                    by_swap[case.group][arm].update(pair)
                    components[case.group] = m.score(b, case)+m.score(a, case)
                loss = sum(components.values())
                losses[arm].append(loss/(32*len(keys)))
                for group, units in components.items():
                    omitted[group][arm].append((loss-units)/(32*(len(keys)-1)))
    for arm in ("staged", "recent", "hint", "wrong_hint", "naive", "scan"):
        if swaps[arm]["selections"] or swaps[arm]["decisions"]:
            raise ArithmeticError("unexpected success leakage")
    def pack(counts):
        return {a: dict(v, brier=v["brier_units"]/(16*v["requests"])) for a, v in counts.items()}
    staged = losses["staged"]
    strict = {}
    for arm, path in losses.items():
        if arm in ("scan", "staged"):
            continue
        gap = _risk([x-y for x, y in zip(staged, path, strict=True)])
        strict[arm] = dict(mean=gap["mean"] < 0, harm=gap["harmed"] <= gap["helped"],
                           tail=gap["tail5"] <= 0,
                           safe=aggregate["staged"]["unsafe_use"] == 0 and
                           aggregate["staged"]["wrong"] <= aggregate[arm]["wrong"])
    return dict(clutter=clutter, checks=checks, digest=contract.hexdigest(), aggregate=pack(aggregate),
                gates=strict, all_accuracy_gates=all(all(v.values()) for v in strict.values()),
                twins=dict(forced_error_floor=.5, brier_floor=.25,
                           forced_brier_at_fixed_dose=.3125, no_label_in_wire=True),
                support={name: pack(groups) for name, groups in by_group.items()},
                cases={name: pack(groups) for name, groups in by_case.items()},
                opportunities={name: dict(values) for name, values in feasible.items()},
                omit_one_case_staged_minus={c: {a: _risk([x-y for x, y in zip(
                    v["staged"], values, strict=True)]) for a, values in v.items() if a != "staged"}
                    for c, v in omitted.items()},
                swaps={name: dict(values) for name, values in swaps.items()},
                swap_cases={k: {a: dict(v) for a, v in groups.items()} for k, groups in by_swap.items()},
                versus_silent={a: _risk([x-.25 for x in v]) for a, v in losses.items()},
                staged_minus={a: _risk([x-y for x, y in zip(losses["staged"], v, strict=True)])
                              for a, v in losses.items() if a != "staged"})


def report(seeds=m.DEV, profiles=8):
    seeds = tuple(seeds)
    if (not seeds or len(seeds) != len(set(seeds)) or
            not (set(seeds) <= set(m.DEV) or set(seeds) <= set(m.FORMAL))
            or type(profiles) is not int or profiles < 1):
        raise ValueError("invalid comparison batch")
    return dict(status="PARTIAL", release="BLOCKED", synthetic_only=True, seeds=list(seeds),
                profiles_per_seed=profiles, forecasts_per_pair=2*len(m.CASES),
                stage="development" if seeds[0] in m.DEV else "formal", panel=_panel(seeds, profiles, 128))
