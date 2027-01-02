"""Second R75 projection. Shared SAS decoding and locked metadata bytes.

Recompute membership, digit groups, assignment and answers by column.
The public workbook taxonomy and Italian training map are shared.
"""
from hashlib import sha256
from pathlib import Path

from research.round68 import catalog


def column_map(folder, mode):
    from .source import _book, PAPER
    seen = set()
    for grade in (4, 8):
        for suffix, width in ((f"L_ItemInformation_G{grade}-{grade+1}", 2),
                              (f"_ItemInformation_G{grade}", 1)):
            z = _book(Path(folder)/("T23"+suffix+".xlsx"))
            try:
                for s in z:
                    for col in s.iter_rows(min_row=2, max_col=width, values_only=True):
                        for key in col:
                            if key:
                                seen.add("".join(c for c in str(key) if c.isdigit()))
            finally:
                z.close()
    entries, index = [], []
    b = _book(Path(folder)/"t19_Item.zip", mode+PAPER)
    try:
        for sheet in b:
            lines = iter(sheet.values)
            titles = [" ".join(label.lower().split()) for label in next(lines)]
            for line in lines:
                fields = dict(zip(titles, line, strict=True))
                v = fields["item id"]
                if fields["scaling status"] != "Yes" or fields["item type"] != "MC":
                    continue
                if fields["options"] != 4 or fields["maximum points"] != 1:
                    continue
                num = "".join(c for c in v if c.isdigit())
                if num in seen:
                    continue
                side = int(sha256(b"r75|"+num.encode()).hexdigest()[:2], 16) & 1
                answer = ord(fields["key"].strip())-ord("A")+1
                entry = catalog._Entry(fields["subject"], " ".join(fields["content domain"].lower().split()),
                                       " ".join(fields["cognitive domain"].lower().split()), "")
                entries.append(entry)
                index.append((v, side, answer))
    finally:
        b.close()
    # Derive integer vocabulary by first occurrence in the fit catalog.
    vocab = [{}, {}, {}]
    keymap = {}
    for e in catalog._load(folder)[0]+entries:
        values = (e.subject, (e.subject, e.content), e.cognition)
        a, b, c = [d.setdefault(x, len(d)) for d, x in zip(vocab, values, strict=True)]
        keymap[e] = [a, b, -1, c]
    return [(x, role, keymap[e], ans) for (x, role, ans), e in zip(index, entries, strict=True)]


def rebuild(df, folder, mode, country):
    import numpy as np
    rows = [[int(s), sha256(("R75|%s|%d" % (country, i)).encode()).hexdigest(), "test", [], []]
            for s, i in zip(df["IDSCHOOL"], df["IDSTUD"], strict=True)]
    for col, stage, key, answer in column_map(folder, mode):
        v = df[col].to_numpy(dtype=float)
        for index in np.flatnonzero(np.isin(v, [1, 2, 3, 4])):
            rows[index][3+stage].append([key, int(int(v[index]) == answer)])
    return sorted(r for r in rows if r[-1])
