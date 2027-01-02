"""R81 complete peer roster, regardless of target availability."""
from hashlib import sha256
from pathlib import Path

from research.round54.source import packet
from research.round68.source import frame
from research.round75 import reader, source as core
from . import context


PINS = {
    "AUS": (36, 9060, 284, 75, "", "57678003d65436a2d57215dece5426fa969ab0b7405f75f1d5d546bfcc135858"),
    "TUR": (792, 4077, 181, 75, "e", "d20ed7ff80b7a715dd05e4e7196f6160be841a63a536ff35388006f13b55371d"),
    "NOR": (578, 4575, 157, 75, "e", "8ec4d7c69e1a40dbd29c44fda0612236f48be7e6e5fd03c632342c16e7a184f8"),
}
GRADES = {"AUS": 8, "TUR": 8, "NOR": 9}


def histories(df, country, columns):
    """Reject target columns even if accidentally marked as historical."""
    if not columns or any(phase or core.role(name) != 0 for name, phase, *_ in columns):
        raise ValueError("not a pure history frame")
    if len(set(c[0] for c in columns)) != len(columns):
        raise ValueError("duplicate history field")
    subset = df[["IDSCHOOL", "IDSTUD"]+[c[0] for c in columns]]
    peers = []
    for s, p, *v in subset.itertuples(index=False, name=None):
        if min(s, p) < 1 or int(s) != s or int(p) != p:
            raise ValueError("invalid roster")
        who = sha256(f"R75|{country}|{int(p)}".encode("ascii")).hexdigest()
        cells = [[key, int(a == truth)] for a, (_, _, key, truth) in
                 zip(v, columns, strict=True) if a in (1, 2, 3, 4)]
        peers.append([int(s), who, cells])
    return sorted(peers)


def build(folder, dest, country):
    import pandas as pd
    code, count, schools, zones, mode, digest = PINS[country]
    raw = Path(folder)/("bsa"+country.lower()+"m7.sas7bdat")
    if sha256(raw.read_bytes()).hexdigest() != digest:
        raise ValueError("archive mismatch")
    df = pd.read_sas(raw, format="sas7bdat", encoding=None)
    if not df.columns.is_unique or len(df) != count or not (df.IDGRADE == GRADES[country]).all():
        raise ValueError("changed assessment")
    fields = core.mapping(folder, mode)
    second = reader.column_map(folder, mode)
    if fields != second:
        raise ValueError("reader ordering")
    peers = histories(df, country, [c for c in fields if c[1] == 0])
    # Independent column-first traversal, including people without answers.
    history = [[] for _ in peers]
    for name, stage, key, truth in second:
        if stage == 0:
            for bucket, ans in zip(history, df[name], strict=True):
                if ans in {1., 2., 3., 4.}:
                    bucket.append([key, int(truth == ans)])
    roster, rows = core.project(df, country, PINS[country], fields)
    if (rows != reader.rebuild(df, folder, mode, country) or
            peers != sorted([int(s), sha256(f"R75|{country}|{int(p)}".encode()).hexdigest(), h]
                            for s, p, h in zip(df.IDSCHOOL, df.IDSTUD, history, strict=True))):
        raise ValueError("peer or score projection disagrees")
    data = dict(frame(rows, "test"), peers=peers)
    context.require_full(data, roster)
    provenance = sha256(("R81|"+digest+"".join(core.BOOKS.values())+
                         "".join(core.catalog.HASHES.values())).encode("ascii")).hexdigest()
    return packet(dest, "test", provenance, data, data["counts"]), roster
