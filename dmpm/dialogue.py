"""Offline, all-candidate source retrieval on RealPref. No raw text is emitted."""

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", help=f"RealPref-{COMMIT}.zip")
    args = parser.parse_args()
    try:
        report = study(read_release(args.zip))
    except (OSError, BadZipFile, KeyError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
