"""Two-way transfer packet construction. No school or pupil exports."""
from hashlib import sha256
from pathlib import Path

from dmpm.activation_cost import encode
from research.round54.source import packet
from research.round75 import reader, source as core
from . import engine

PINS = {
    "SGP": (702, 4853, 153, 75, "e", "06cd1b88251861bedc2d1925b70f85116e0b685b2b976f4fba5b24f70426e092"),
    "MAR": (504, 8458, 251, 75, "", "ac71d9f30cc5340a5401025b0db665f849de424b92617968644c35fe75a74eec"),
}
DEV = "0295dceb64f3081256ef8ebc5459d988d3f911f3850bc14210ba2bed88de76e0"
MODEL = "7189fd7091384f5252efb582e3d337db1e790f341ccb61ffc5ec67b0e8f19981"


def _check(ok):
    if not ok:
        raise ValueError("R95 projection mismatch")


def development(folder, dest):
    data = engine.development(folder, Path(folder)/"r75")
    engine._columns(data)
    raw = encode(data)
    _check(len(raw) == 2989849 and sha256(raw).hexdigest() == DEV)
    info = dict(scored=7670, schools=458, forecasts=84214, history=86455)
    return packet(dest, "dev", DEV, data, info)


def _secondary(folder, mode):
    """Rebuild the family and semantic index from column headers, not row offsets."""
    forms, tables, tuples = {}, {}, {}
    for kind in ("", "e"):
        form = reader.column_map(folder, kind)
        forms[kind] = form
        book = core._book(Path(folder)/"t19_Item.zip", kind+core.PAPER)
        try:
            fields = {}
            for sheet in book:
                iterable = iter(sheet.values)
                labels = [str(x).strip().casefold() for x in next(iterable)]
                for raw in iterable:
                    row = dict(zip(labels, raw, strict=True))
                    key = row["item id"]
                    _check(key not in fields)
                    fields[key] = tuple(" ".join(str(row[field]).casefold().split())
                                        for field in ("subject", "content domain", "cognitive domain"))
            tables[kind] = {name: fields[name] for name, *_ in form}
        finally:
            book.close()
        tuples[kind] = {name: tuple(k) for name, _, k, _ in form}
    families = sorted({core.family(name) for view in forms.values() for name, *_ in view})
    numeric = sorted({k for view in tuples.values() for k in view.values()})
    semantic = sorted({k for view in tables.values() for k in view.values()})
    _check((len(families), len(numeric), len(semantic)) == (87, 20, 20))
    out = {name: [families.index(core.family(name)), key[0], numeric.index(tuple(key)),
                  semantic.index(tables[mode][name])] for name, role, key, answer in forms[mode]}
    return forms[mode], out


def _columnwise(df, country, fields, addresses):
    import numpy as np
    members = [[int(s), sha256(f"R75|{country}|{int(p)}".encode("ascii")).hexdigest(),
                "test", [], []] for s, p in zip(df.IDSCHOOL, df.IDSTUD, strict=True)]
    for name, side, _, truth in fields:
        answers = df[name].to_numpy(float)
        for i in np.flatnonzero(np.isin(answers, (1, 2, 3, 4))):
            members[i][3+side].append([addresses[name], int(int(answers[i]) == truth)])
    return sorted(members)


def project(df, country, fields, addresses, secondary, lookup):
    _check(fields == secondary and addresses == lookup)
    _check(len(addresses) == len(fields) and set(addresses) == {x[0] for x in fields})
    _check(all(core.role(name) == phase and addresses[name][1] == key[0]
               for name, phase, key, _ in fields))
    view = df[["IDSCHOOL", "IDSTUD"]+[item[0] for item in fields]]
    members = []
    for s, p, *obs in view.itertuples(index=False, name=None):
        _check(0 < int(s) == s and 0 < int(p) == p)
        person = sha256(("R75|%s|%d" % (country, p)).encode()).hexdigest()
        histories = [[], []]
        for v, (name, side, _, truth) in zip(obs, fields, strict=True):
            if v in (1., 2., 3., 4.):
                histories[side].append([addresses[name], int(v == truth)])
        members.append([int(s), person, "test", *histories])
    members.sort()
    _check(members == _columnwise(df, country, secondary, lookup))
    _check(len(members) == len({q[1] for q in members}))
    rows = [r for r in members if r[4]]
    others = [[s, h, old] for s, h, _, old, future in members if not future]
    _check(rows and len(rows)+len(others) == len(members))
    return dict(schema=engine.SCHEMA, stage="test", country=country, rows=rows, unscored=others)


def require_full(data, roster, country):
    rows = data["rows"]
    members = sorted([[s, p] for s, p, *_ in rows+data["unscored"]])
    _check(data["country"] == country and data["stage"] == "test" and data["schema"] == engine.SCHEMA)
    _check(len(members) == PINS[country][1] == len({r[1] for r in members}))
    _check(members == sorted([s, p] for s, p, *_ in roster))
    _check(all(r[2] == "test" and r[4] for r in rows))


def build(folder, dest, country):
    import pandas as pd
    mode, digest = PINS[country][-2:]
    datafile = Path(folder)/("bsa"+country.lower()+"m7.sas7bdat")
    _check(sha256(datafile.read_bytes()).hexdigest() == digest)
    df = pd.read_sas(datafile, format="sas7bdat", encoding=None)
    _check(df.columns.is_unique and (df.IDGRADE == 8).all())
    fields = core.mapping(folder, mode)
    address = engine.layout(folder, mode)
    roster, plain = core.project(df, country, PINS[country], fields)
    _check(plain == reader.rebuild(df, folder, mode, country))
    data = project(df, country, fields, address, *_secondary(folder, mode))
    require_full(data, roster, country)
    for a, b in zip(plain, data["rows"], strict=True):
        _check(a[:3] == b[:3])
        for i in (3, 4):
            _check([[k[0], y] for k, y in a[i]] == [[k[1], y] for k, y in b[i]])
    provenance = sha256(("R95|"+digest+"".join(core.BOOKS.values())+
                         "".join(core.catalog.HASHES.values())).encode("ascii")).hexdigest()
    counts = dict(roster=len(roster), scored=len(plain), schools=len({r[0] for r in plain}),
                  history=sum(len(r[3]) for r in plain), forecasts=sum(len(r[4]) for r in plain),
                  unscored_history=sum(len(r[2]) for r in data["unscored"]))
    return packet(dest, "test", provenance, data, counts), roster
