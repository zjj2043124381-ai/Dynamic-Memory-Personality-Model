"""Private metadata join for the three previously scored systems only.

Only counts are publishable. No item identifiers, stems, answers, per-person
keys, weights or individual scores are written. Numeric families are NOT
reconstructed from the anonymous R75 aliases.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import re
from typing import NamedTuple

import numpy as np

from research.round50.source import read
from research.round75 import source as original, reader
from research.round87.model import fold


class Data(NamedTuple):
    schools: np.ndarray
    systems: np.ndarray
    folds: np.ndarray
    people: np.ndarray
    family: np.ndarray
    subject: np.ndarray
    numeric: np.ndarray
    semantic: np.ndarray
    labels: np.ndarray
    h_people: np.ndarray
    h_family: np.ndarray
    h_subject: np.ndarray
    h_labels: np.ndarray
    known: np.ndarray


def _clean(x):
    if x is None:
        raise ValueError("missing metadata")
    return " ".join(str(x).lower().split())


def _dice(x, y):
    return 2*len(x & y)/max(1, len(x)+len(y))


def relations(entries):
    """Union over forms AND all subparts. Include direct one-hop neighbors."""
    all_tags, reverse = defaultdict(lambda: defaultdict(set)), defaultdict(set)
    for fam, numeric, text, block, topic, title in entries:
        fields = all_tags[fam]
        fields["numeric"].add(numeric)
        fields["text"].add(text)
        fields["block"].add(block)
        fields["topic"].add(topic)
        fields["near"].add(fam[:-1])
        fields["labels"].add(frozenset(title))
        reverse[numeric].add(text)
    edges, support = {}, Counter()
    order = sorted(all_tags)
    for a in order:
        edges[a] = {a}
        for b in order:
            if a == b:
                continue
            hits = [k for k in ("numeric", "text", "block", "topic", "near")
                    if all_tags[a][k] & all_tags[b][k]]
            if any(_dice(u, v) >= .8 for u in all_tags[a]["labels"] for v in all_tags[b]["labels"]):
                hits.append("label")
            if hits:
                edges[a].add(b)
                support.update(hits)
    parts = []
    pool = set(order)
    while pool:
        left = [pool.pop()]
        size = 0
        while left:
            item = left.pop()
            more = edges[item] & pool
            pool.difference_update(more)
            left.extend(more)
            size += 1
        parts.append(size)
    return edges, dict(families=len(edges), components=sorted(parts),
                       ambiguous_numeric=sum(len(v) > 1 for v in reverse.values()),
                       numeric_aliases=len(reverse), semantic_aliases=len(set.union(*reverse.values())),
                       family_numeric_changes=sum(len(v["numeric"]) > 1 for v in all_tags.values()),
                       family_semantic_changes=sum(len(v["text"]) > 1 for v in all_tags.values()),
                       edges={k: n//2 for k, n in sorted(support.items())})


def catalog(folder):
    forms, descriptions = {}, []
    for mode in ("e", ""):
        mapping = original.mapping(folder, mode)
        if mapping != reader.column_map(folder, mode):
            raise ValueError("item projection mismatch")
        wb = original._book(Path(folder)/"t19_Item.zip", mode+original.PAPER)
        try:
            table = {}
            for sheet in wb:
                lines = iter(sheet.values)
                headings = [_clean(v) for v in next(lines)]
                if [headings[i] for i in (0, 1, 4, 8, 9, 11, 16)] != [
                        "item id", "block", "subject", "content domain", "topic area",
                        "cognitive domain", "label"]:
                    raise ValueError("metadata layout mismatch")
                for line in lines:
                    if line[0] in table:
                        raise ValueError("duplicate")
                    table[line[0]] = line
            forms[mode] = []
            for name, role, key, ans in mapping:
                raw = table[name]
                family = original.family(name)
                if len(family) != 5:
                    raise ValueError("unregistered digit width")
                fields = [_clean(raw[i]) for i in (4, 8, 11, 1, 9, 16)]
                subj, content, domain, block, topic, label = fields
                alias = (subj, content, domain)
                words = frozenset(re.findall(r"[a-z0-9]+", label))
                descriptions.append((family, tuple(key), alias, (subj, block),
                                     (subj, content, topic), words))
                forms[mode].append((name, role, key, ans, family, alias))
        finally:
            wb.close()
    edges, details = relations(descriptions)
    return forms, edges, details


def sources(folder, packets):
    """Rejoin exact family to every event by reopening only R75 SAS files."""
    import pandas as pd

    forms, links, summary = catalog(folder)
    families = {value: i for i, value in enumerate(sorted(links))}
    numeric, semantic, schools = {}, {}, {}
    school, system, folds, h, target = [], [], [], [], []
    for code in ("CHL", "FIN", "JPN"):
        specs = original.PINS[code]
        path = Path(folder)/("bsa"+code.lower()+"m7.sas7bdat")
        if sha256(path.read_bytes()).hexdigest() != specs[-1]:
            raise ValueError("unexpected source")
        known = read(Path(packets)/code, "test")[1]["rows"]
        frame = pd.read_sas(path, format="sas7bdat", encoding=None)
        data = forms[specs[-2]]
        if not frame.columns.is_unique or len(frame) != specs[1]:
            raise ValueError("incomplete frame")
        ids = frame[["IDSCHOOL", "IDSTUD"]].to_numpy()
        values = frame[[v[0] for v in data]].to_numpy(dtype=float)
        roster = sorted((int(s), sha256(f"R75|{code}|{int(identifier)}".encode()).hexdigest(), i)
                        for i, (s, identifier) in enumerate(ids))
        count = 0
        for s, key, pos in roster:
            check, row = [[], []], [[], []]
            for v, (_, which, alias, truth, fam, text) in zip(values[pos], data, strict=True):
                if v not in (1, 2, 3, 4):
                    continue
                y = int(v == truth)
                check[which].append([alias, y])
                row[which].append((len(school), families[fam], alias[0],
                                   numeric.setdefault(tuple(alias), len(numeric)),
                                   semantic.setdefault(text, len(semantic)), y))
            if not row[1]:
                continue
            if known[count] != [s, key, "test", *check]:
                raise ValueError("R75 packet mismatch")
            count += 1
            school.append(schools.setdefault((code, s), len(schools)))
            system.append(code)
            folds.append(fold(code, s))
            h.extend(row[0])
            target.extend(row[1])
        if count != len(known):
            raise ValueError("missing rows")
    hp, hf, hs, _, _, hy = np.array(h).T
    p, f, s, num, sem, y = np.array(target).T
    if np.intersect1d(hf, f).size or len(np.unique(f)) != 43 or len(families) != 87:
        raise ValueError("broken family isolation")
    original_aliases = {tuple(k) for row in read(Path(packets)/"dev", "dev")[1]["rows"] for k, _ in row[4]}
    hits = np.array([k in original_aliases for k in numeric])[num]
    data = Data(np.asarray(school), np.asarray(system), np.asarray(folds),
                p, f, s, num, sem, y, hp, hf, hs, hy, hits)
    edges = {families[a]: {families[b] for b in z} for a, z in links.items()}
    return data, edges, summary
