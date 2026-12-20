"""Diagnostics for retrieval, changing preferences and conflict timing. No raw text is emitted."""

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import fmean
from zipfile import BadZipFile, ZipFile


COMMIT = "4102e3ffccfea725f3d872cbed13eedb7514fc36"
MANIFEST = "2a6bdd97dd719c529ad4585f9e1b1d8d74027ae869bb1c5e8a870ba5f030b34b"
USERS = tuple(f"{i:05d}" for i in range(1, 101))
GRID = (None, 128, 32, 8, 2)
MAIN = ("mix_5_0", "4")
CHECKS = (("mix_5_0", "1"), ("mix_5_0", "2"), ("mix_5_0", "3"),
          ("mix_0_0", "4"), ("mix_20_0", "4"), ("mix_5_30", "4"))
TOKEN = re.compile(r"[a-z0-9]+")


def _path(uid, kind):
    return f"user/{uid}/data_{uid}_{kind}.json"


def read_release(file):
    """Read only the 302 needed JSON members, never extracting files."""
    paths = ["context_history_index.json", "random_conversation.json"]
    paths += [_path(u, k) for u in USERS for k in ("qa", "pref_conversation", "event_conversation")]
    raw = {}
    remaining = 29_866_458
    manifest = hashlib.sha256()
    with ZipFile(file) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("duplicate ZIP members")
        for path in sorted(paths):
            info = archive.getinfo(f"RealPref-{COMMIT}/test_data/{path}")
            remaining -= info.file_size
            if remaining < 0 or info.file_size > 4_500_000:
                raise ValueError("unexpected input size")
            data = archive.read(info)
            blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            manifest.update(f"{path}\t{blob}\n".encode())
            raw[path] = data
    if remaining or manifest.hexdigest() != MANIFEST:
        raise ValueError("unexpected RealPref member digest")
    return {name: json.loads(data) for name, data in raw.items()}


def split():
    order = sorted(USERS, key=lambda u: hashlib.sha256(u.encode()).digest())
    return order[:40], order[40:]


def words(text):
    return TOKEN.findall(text.lower())


def history(data, uid, mix, level):
    """The gold key never selects which histories are shown to the ranker."""
    labels = data["context_history_index.json"][mix][uid]
    prefs = data[_path(uid, "pref_conversation")]
    events = data[_path(uid, "event_conversation")]
    other = data["random_conversation.json"]
    if len(set(labels)) != len(labels) or set(prefs) != {k for k in labels if k.startswith("Pref_")}:
        raise ValueError("expected each preference once")
    docs = []
    for label in labels:
        if label in prefs:
            sessions = prefs[label][level].values()
        elif label.startswith("Random_"):
            sessions = [other[label.removeprefix("Random_")]]
        elif label.startswith("Event_"):
            _, stage, name = label.split("_", 2)
            sessions = [events[stage][name]]
        else:
            raise ValueError("unknown context label")
        docs.append(Counter(token for turns in sessions for r in turns for token in words(r["user"])))
    return labels, docs


def bm25(docs, query):
    """Local BM25 with binary query term frequencies, k1=1.2 and b=0.75."""
    n = len(docs)
    lengths = [d.total() for d in docs]
    avg = fmean(lengths) or 1
    inv = {}
    for w in sorted(set(words(query))):
        df = sum(w in d for d in docs)
        if df:
            inv[w] = math.log((n + 1) / (df + 0.5))
    return [math.fsum(inv[w] * 2.2 * doc[w] / (doc[w] + 1.2 * (0.25 + 0.75 * size / avg))
                      for w in inv if w in doc)
            for doc, size in zip(docs, lengths)]


def ranks(scores, gold, k=1):
    """Expected hit@k when ties spanning the cutoff are broken uniformly."""
    ahead = sum(x > scores[gold] for x in scores)
    tied = scores.count(scores[gold])
    return min(1.0, max(0, k - ahead) / tied)


def reweight(scores, ages, half):
    if (len(ages) != len(scores) or any(t < 0 or not math.isfinite(t) for t in ages)
            or (half is not None and (not math.isfinite(half) or half <= 0))):
        raise ValueError("check lengths and half-life")
    if half is None:
        return list(scores)
    return [x * 2 ** (-age / half) for x, age in zip(scores, ages)]


def _orders(uid, n):
    ids = list(range(n))
    stable = sorted(ids, key=lambda j: hashlib.sha256(f"{uid}/{j}".encode()).digest())
    return ids[::-1], ids, stable


def overlap(query, options, candidates):
    """Untrained lexical option scores. No target letter enters this function."""
    common = set(words(query))
    terms = [set(words(o)) - common for o in options]
    return [[len(t.intersection(d)) / math.sqrt(max(1, len(t))) for t in terms]
            for d in candidates]


def _top(scores, omit=None):
    best = max(x for j, x in enumerate(scores) if j != omit)
    return [j for j, x in enumerate(scores) if j != omit and x == best]


def _readout(query, answers, correct, docs, scores, source):
    labels = sorted(answers)
    gold = labels.index(correct)
    rows = overlap(query, [answers[k] for k in labels], docs)
    winners = _top(scores)
    alt = _top(scores, source)
    return {"retrieved": fmean(ranks(rows[j], gold) for j in winners),
            "source_only": ranks(rows[source], gold),
            "source_removed": fmean(ranks(rows[j], gold) for j in alt),
            "uniform_block": fmean(ranks(row, gold) for row in rows),
            "first_letter": float(gold == 0)}


def profile(data, uid, condition, half=None, tuning=False):
    labels, docs = history(data, uid, *condition)
    questions = data[_path(uid, "qa")]
    if set(questions) != {k for k in labels if k.startswith("Pref_")}:
        raise ValueError("question and history mismatch")
    ages, reverse, shuffled = _orders(uid, len(docs))
    rows = []
    for key, qa in questions.items():
        scores = bm25(docs, qa["Query"])
        gold = labels.index(key)
        if tuning:
            rows.append({h: ranks(reweight(scores, ages, h), gold) for h in GRID})
            continue
        weighted = reweight(scores, ages, half)
        row = {"plain": ranks(scores, gold), "selected": ranks(weighted, gold),
               "fixed32": ranks(reweight(scores, ages, 32), gold),
               "reverse32": ranks(reweight(scores, reverse, 32), gold),
               "shuffle32": ranks(reweight(scores, shuffled, 32), gold),
               "latest": float(ages[gold] == 0), "chance": 1 / len(docs),
               "top3": ranks(scores, gold, 3), "tie": float(scores.count(max(scores)) > 1),
               "blocks": len(docs)}
        if condition == MAIN:
            row.update(_readout(qa["Query"], qa["MCQ_options"], qa["Correct_Answer"],
                                docs, scores, gold))
        rows.append(row)
    return {k: fmean(row[k] for row in rows) for k in rows[0]}


def paired(rows, a, b, draws=1999):
    """Conditional on the frozen tuning sample, resampling profiles as units."""
    diff = [r[a] - r[b] for r in rows]
    rng = random.Random(20261220)
    means = sorted(fmean(rng.choices(diff, k=len(diff))) for _ in range(draws))
    return {"gain": fmean(diff), "low": means[int(draws * .025)],
            "high": means[int(draws * .975)], "better": sum(d > 1e-12 for d in diff),
            "worse": sum(d < -1e-12 for d in diff)}


def study(data):
    development, held = split()
    train = [profile(data, u, MAIN, tuning=True) for u in development]
    dev = {h: fmean(r[h] for r in train) for h in GRID}
    half = max(GRID, key=dev.get)
    report = {"release": COMMIT, "development": len(train), "held": len(held),
              "questions_per_condition": sum(len(data[_path(u, "qa")]) for u in held),
              "tuning": {"none" if h is None else str(h): v for h, v in dev.items()},
              "half_life": half, "conditions": {}}
    for cond in (MAIN,) + CHECKS:
        rows = [profile(data, u, cond, half) for u in held]
        scores = {k: fmean(r[k] for r in rows) for k in rows[0]}
        report["conditions"]["/".join(cond)] = scores
        if cond == MAIN:
            report["contrasts"] = {f"{a}-{b}": paired(rows, a, b) for a, b in (
                ("selected", "plain"), ("fixed32", "plain"), ("fixed32", "reverse32"),
                ("retrieved", "uniform_block"), ("source_only", "retrieved"),
                ("retrieved", "source_removed"))}
    return report



UPDATE_SHA256 = "7db0f062306a925f7cea9ea9cfb32cb94bbe2bb17999eff3e4a764aeabc4d498"


def similarities(history, question, candidate):
    """Cosine on word sets, with neither candidate status nor role metadata."""
    terms = set(words(candidate))

    def score(doc):
        tokens = set(words(doc))
        return len(tokens & terms) / math.sqrt(max(1, len(tokens) * len(terms)))
    return [score(doc) for doc in history], score(question), len(terms)


def support(similarity, direct, size):
    """Only the question-only diagnostic sees direct. Half-life is in user turns."""
    def weight(values):
        return max(v * 2 ** (-i/2) for i, v in enumerate(values))
    peak = max(similarity)
    last_peak = max(i for i, v in enumerate(similarity) if v == peak)
    return {"plain": peak, "discount": weight(reversed(similarity)), "reverse": weight(similarity),
            "question": direct, "last": similarity[-1], "short": -size, "peak_order": last_peak}


def compare(current, outdated):
    """The inputs are independently computed, anonymous score vectors."""
    return {k: .5 if v == outdated[k] else float(v > outdated[k]) for k, v in current.items()}


def update_case(item):
    history = tuple(m["content"] for m in item["dialogue"] if m["role"] == "user")
    candidates = item["memory"]["items"]
    if (not history or item["task"] != "valid_memory_selection" or
            sorted(c["status"] for c in candidates) != ["current", "outdated"]):
        raise ValueError("need exactly two candidates and at least one user turn")
    # This diagnostic deliberately supplies both proposed summaries. Neither their
    # order nor their status is available to the scoring rule.
    scores = [support(*similarities(history, item["question"], c["content"])) for c in candidates]
    correct = int(candidates[1]["status"] == "current")
    return history, item["metadata"]["source_id"], compare(scores[correct], scores[1-correct])


def _gain_by_cluster(groups, draws=1999):
    totals = [(math.fsum(ds), len(ds)) for ds in groups.values()]
    rng = random.Random(20261220)

    def draw():
        values, counts = zip(*rng.choices(totals, k=len(totals)))
        return math.fsum(values) / sum(counts)
    sample = sorted(draw() for _ in range(draws))
    return {"clusters": len(totals), "ci95": [sample[int(draws*.025)], sample[int(draws*.975)]]}


def update_report(cases):
    """The first inspected record is excluded before computing all rates."""
    dev_source = cases[0][1]
    rows = [s for _, _, s in cases[1:]]
    by_history, by_source = {}, {}
    for history, source, score in cases[1:]:
        gain = score["discount"] - score["plain"]
        by_history.setdefault(history, []).append(gain)
        by_source.setdefault(source, []).append(gain)

    def rates(items):
        return {k: fmean(x[k] for x in items) for k in rows[0]}
    unseen = [s for _, g, s in cases[1:] if g != dev_source]
    return {"tested": len(rows), "rates": rates(rows),
            "ties": {k: sum(s[k] == .5 for s in rows) for k in rows[0]},
            "primary_gain": fmean(s["discount"]-s["plain"] for s in rows),
            "history": _gain_by_cluster(by_history), "source": _gain_by_cluster(by_source),
            "excluding_first_source": {"n": len(unseen), "rates": rates(unseen)},
            "by_length": {k: {"n": len(part), "rates": rates(part)}
                          for k, v in (("longer", 0), ("tied", .5), ("shorter", 1))
                          if (part := [s for s in rows if s["short"] == v])}}


def updates(raw):
    if hashlib.sha256(raw).hexdigest() != UPDATE_SHA256:
        raise ValueError("unexpected MemSyco-Bench v1.2 selection file")
    items = [json.loads(line) for line in raw.splitlines()]
    if len(items) != 350 or len({x["id"] for x in items}) != 350:
        raise ValueError("expected 350 unique prompts")
    return update_report([update_case(x) for x in items])



def conflict_gaps(record):
    """Use the release's links, not language-model answers or generated questions."""
    chain = record["Full_Session_Chain"]
    index = {s["Session_ID"]: i for i, s in enumerate(chain)}
    if len(index) != len(chain):
        raise ValueError("duplicate session")
    static, dynamic = {}, set()
    for i, session in enumerate(chain):
        for info in session.get("Static_Conflict_Information") or []:
            static.setdefault(info["Conflict_ID"], []).append((i, info))
        for info in session.get("Others_Dynamic_Information") or []:
            left = index[info["Linked_Left_Session_ID"]]
            right = index[info["Linked_Right_Session_ID"]]
            if (info["Role"] != "Distractor" or not left < i < right or
                    chain[right]["Session_Type"] != "update"):
                raise ValueError("check the dynamic link")
            dynamic.add((info["Attribute"], left, right))
    stable = set()
    for entries in static.values():
        [(left, a)] = [x for x in entries if x[1]["Role"] == "Point_A"]
        [(right, b)] = [x for x in entries if x[1]["Role"] == "Point_B"]
        if (a["Target_Field_Path"] != b["Target_Field_Path"] or left >= right or
                a["Value"] == b["Value"]):
            raise ValueError("bad static conflict")
        if any(left < t < right and e["Role"] == "Distractor" for t, e in entries):
            stable.add((a["Target_Field_Path"], left, right))
    if not stable or not dynamic:
        raise ValueError("need both kinds per profile")
    return tuple(sorted(r-l for _, l, r in pairs) for pairs in (stable, dynamic))


def gap_report(profiles):
    """Each profile gets equal weight, then each class gets half within profile."""
    from fractions import Fraction

    if len(profiles) < 2 or any(not s or not d for s, d in profiles):
        raise ValueError("two or more complete profiles needed")
    n = len(profiles)
    counts = [(Counter(s), Counter(d)) for s, d in profiles]
    pooled, masses = [], []
    for k in (0, 1):
        total, mass = Counter(), Counter()
        for pair in counts:
            total.update(pair[k])
            for gap, count in pair[k].items():
                mass[gap] += Fraction(count, pair[k].total() * n)
        pooled.append(total)
        masses.append(mass)
    results, thresholds = [], []
    for held, (stable, dynamic) in enumerate(profiles):
        train = [p for i, p in enumerate(profiles) if i != held]
        candidates = sorted({0} | {h for pair in train for side in pair for h in side})

        def value(t):
            return sum(Fraction(sum(h > t for h in a), len(a)) +
                       Fraction(sum(h <= t for h in b), len(b)) for a, b in train)

        cutoff = max(candidates, key=value)
        thresholds.append(cutoff)
        results.append((sum(t > cutoff for t in stable)/len(stable),
                        sum(t <= cutoff for t in dynamic)/len(dynamic)))
    stat, dyn = (fmean(r[k] for r in results) for k in (0, 1))
    common = masses[0].keys() & masses[1].keys()
    overlap_mass = sum(min(masses[0][h], masses[1][h]) for h in common)
    return {"profiles": n, "counts": [p.total() for p in pooled],
            "thresholds": dict(sorted(Counter(thresholds).items())),
            "balanced": (stat + dyn)/2, "static": stat, "dynamic": dyn,
            "range": [min(map(fmean, results)), max(map(fmean, results))],
            "gap_ranges": [[min(p), max(p)] for p in pooled],
            "overlap_mass": float(overlap_mass),
            "in_sample_ceiling": float(1-overlap_mass/2),
            "gap_matches": (pooled[0] & pooled[1]).total(),
            "within_profile_matches": sum((a & b).total() for a, b in counts)}


def conflict_release(raw):
    digest = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if digest != "6dcbf9e536ea3e5d52f015ba75b15bdcd3377c94":
        raise ValueError("unexpected MemConflict release")
    lines = raw.splitlines()
    if len(lines) != 30:
        raise ValueError("expected 30 synthetic profiles")
    # Exclude the entire inspected first record.
    return gap_report([conflict_gaps(json.loads(line)) for line in lines[1:]])


RUBRIC_COUNTS = "c8fc08e7a15b1084fe454c6dfdb984fea9932795d30aa844bda3118ae7587e42"
PERIODS = ("monthly", "quarterly", "weekly")
TASKS = ("reasoning", "recommending", "remembering")


def rubric_rows(record, period, role):
    """Keep only the number of positive and negative criteria, never answers."""
    groups = record["questions"]
    if set(groups) != set(TASKS) or record["persona"] != role or period not in PERIODS:
        raise ValueError("wrong task, period or role")
    result = []
    seen = set()
    for task in TASKS:
        pairs = []
        for q in groups[task]:
            if q["question_id"] in seen:
                raise ValueError("repeated question")
            seen.add(q["question_id"])
            ev = q["evaluation"]
            checks = ev["evaluation_questions"]
            ids = {v["evaluation_question_id"] for v in checks}
            tags = Counter((v["evaluation_type"], v["expected_answer"]) for v in checks)
            p, f = tags["memory_presence", "yes"], tags["forgetting_absence", "no"]
            if (not p or len(ids) != len(checks) or p+f != len(checks)
                    or ev["total_evaluation_questions"] != p+f
                    or ev["memory_presence_questions"] != p
                    or ev["forgetting_absence_questions"] != f):
                raise ValueError("inconsistent evaluation criteria")
            pairs.append((p, f))
        result.append((period, role, task, pairs))
    return result


def _frontier(cost, n, threshold):
    """Maximize questions failing at least one absence check under a mean score floor."""
    budget = n * Fraction(100-threshold, 100)
    paid = Fraction(0)
    for i, penalty in enumerate(sorted(cost)):
        paid += penalty
        if paid > budget:
            return i
    return len(cost)


def rubric_summary(pairs):
    """Counterfactual criterion vectors, not measured model behavior."""
    if not pairs or any(type(p) is not int or p < 1 or type(f) is not int or f < 0
                        for p, f in pairs):
        raise ValueError("expected positive presence and nonnegative absence counts")
    mixed = [(p, f) for p, f in pairs if f]
    loss = [Fraction(1, p+f) for p, f in mixed]
    missed = [Fraction(1, p) for p, f in mixed]
    return dict(questions=len(pairs), mixed=len(mixed),
                presence=sum(p for p, _ in pairs), absence=sum(f for _, f in pairs),
                one_obsolete=1-fmean(loss) if mixed else None,
                one_omitted=1-fmean(missed) if mixed else None,
                all_questions=1-float(sum(loss)/len(pairs)),
                at_least_90=sum(v <= Fraction(1, 10) for v in loss),
                max_questions_with_obsolete={
                    str(t): _frontier(loss, len(pairs), t) for t in (90, 95, 99)})


def rubric_report(rows):
    # Pin only the inputs to the calculation, independent of whitespace or wording.
    payload = json.dumps(rows, separators=(",", ":")).encode()
    if hashlib.sha256(payload).hexdigest() != RUBRIC_COUNTS:
        raise ValueError("unexpected Memora count sequence")
    return {key: rubric_summary([v for period, _, task, pairs in rows
                                 if key in ("all", period, task) for v in pairs])
            for key in ("all", *PERIODS, *TASKS)}


def rubrics(folder):
    """Given the release's data directory, read evaluation files only."""
    rows = []
    for period in PERIODS:
        paths = sorted((Path(folder)/period).glob("*/evaluation_questions_*.json"),
                       key=lambda path: path.parent.name)
        if len(paths) != 10:
            raise ValueError("expected ten Memora evaluation files per period")
        for path in paths:
            record = json.loads(path.read_bytes())
            rows.extend(rubric_rows(record, period, path.parent.name))
    return rubric_report(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", help=f"RealPref-{COMMIT}.zip or diagnostic JSONL file or Memora data directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--updates", action="store_true", help="MemSyco valid_memory_selection.jsonl")
    group.add_argument("--gaps", action="store_true", help="MemConflict Step4_4.jsonl")
    group.add_argument("--rubrics", action="store_true", help="audit Memora criterion weights")
    args = parser.parse_args()
    try:
        if args.rubrics:
            report = rubrics(args.file)
        elif args.updates or args.gaps:
            with open(args.file, "rb") as source:
                if args.updates:
                    report = updates(source.read(3_952_823))
                else:
                    report = conflict_release(source.read(39_671_713))
        else:
            report = study(read_release(args.file))
    except (OSError, BadZipFile, KeyError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
