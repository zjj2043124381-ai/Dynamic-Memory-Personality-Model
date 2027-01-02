"""Independent R61 packet reconstruction using the registered R members.

rdata loads whole frames. This reader indexes outcomes only after the school
split. Keys are private ordering tokens, not exportable anonymized identities.
Archive integrity checks belong to the primary reader.
"""
from hashlib import sha256
from math import isfinite
from pathlib import Path
import re


def _id(x):
    n = int(x)
    if n <= 0 or float(x) != n:
        raise ValueError("expected positive integral identifier")
    return n


def _assign(schools, country):
    def rank(s):
        return sha256(f"R61|{country}|{s}".encode("ascii")).digest()

    ids = sorted(set(schools), key=rank)
    a, b, c = (pct*len(ids)//100 for pct in (35, 50, 65))
    folds = ["fit"]*a+["first"]*(b-a)+["recover"]*(c-b)+["test"]*(len(ids)-c)
    return dict(zip(ids, folds, strict=True))


def _pisa(obj, subject):
    names = list(obj["item"]["item"])
    if (len(names) < 2 or len(set(names)) != len(names)
            or any(not re.fullmatch(subject+r"[0-9]+Q[0-9]+", s) for s in names)):
        raise ValueError("invalid item metadata")
    table = obj["data"]
    columns = [table[name] for name in names]
    groups = [s.partition("Q")[0] for s in names]
    ids = list(zip(map(_id, table["idstud"]), map(_id, table["idschool"]), strict=True))
    if len({i for i, _ in ids}) != len(ids):
        raise ValueError("duplicate within subject")
    return ids, columns, groups


def build(folder, stage):
    """Return filtered M, R, J records in their original physical order."""
    if stage not in ("dev", "test"):
        raise ValueError("unknown partition")
    from rdata import read_rda

    path = Path(folder)
    math = _pisa(read_rda(path/"data.pisaMath.rda")["data.pisaMath"], "M")
    reading = _pisa(read_rda(path/"data.pisaRead.rda")["data.pisaRead"], "R")
    jsp = read_rda(path/"jsp728.RData")["jsp728"]
    junior = (list(enumerate(map(_id, jsp["school"]), start=1)),
              [jsp["mathAge8"], jsp["mathAge11"]], ["J8", "J11"])
    enrolled = dict(math[0])
    pisa = _assign((s for records in (math, reading) for _, s in records[0]), "P")
    london = _assign((s for _, s in junior[0]), "J")

    rows = []
    for subject, (ids, columns, groups) in (("M", math), ("R", reading), ("J", junior)):
        for pos, (person, school) in enumerate(ids):
            if subject == "R" and person in enrolled:
                if enrolled[person] != school:
                    raise ValueError("inconsistent PISA school")
                continue
            fold = (london if subject == "J" else pisa)[school]
            if (stage == "test") != (fold == "test"):
                continue
            key = sha256(f"seat61|{subject}|{person}".encode("ascii")).hexdigest()
            values = [float(col.iloc[pos]) for col in columns]
            if not all(isfinite(v) for v in values):
                raise ValueError("nonfinite observation")
            if subject != "J" and any(v not in (0., 1.) for v in values):
                raise ValueError("expected binary PISA credits")
            rows.append([subject, school, key, fold, values, groups.copy()])
    return rows
