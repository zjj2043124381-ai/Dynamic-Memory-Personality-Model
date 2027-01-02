"""Grade transport, R68. Only locally authorized raw inputs enter this module."""
from hashlib import sha256
from pathlib import Path

from research.round54.source import packet
from research.round63 import source as italy, replay as alternate
from research.round66 import anonymous
from research.round66.source import _validate
from . import catalog, reader

PINS = {
    "JOR": (400, 7051, 225, 114, "dd0d6c524209602a96d06e470341a0bf1d01c351d9dddb575e06338cdea66b0f"),
    "KOR": (410, 4410, 176, 88, "ad76f837c0c21f0d623109400212aa0d5445a468f5876c22571e0901e9787efe"),
    "SWE": (752, 5303, 154, 78, "77179bc54bef6c1e66a8dffc3004a12c2c469b4619b013bf43fa28387baa14bf"),
}
BOOK = "T23L_ItemInformation_G8-9.xlsx"


def frame(rows, stage):
    if not rows or stage not in ("dev", "test"):
        raise ValueError("empty or unknown panel")
    if any(r[2] != ("fit" if stage == "dev" else "test") or not r[4] for r in rows):
        raise ValueError("ambiguous pupil fold or missing targets")
    if len({r[1] for r in rows}) != len(rows):
        raise ValueError("repeated pupil")
    counts = dict(scored=len(rows), schools=len({r[0] for r in rows}),
                  prior=sum(len(r[3]) for r in rows), forecasts=sum(len(r[4]) for r in rows),
                  cold=sum(not r[3] for r in rows), short=sum(len(r[3]) <= 4 for r in rows))
    return dict(stage=stage, rows=rows, counts=counts, schema=anonymous.SCHEMA)


def _pack(data, dest, signature):
    source = sha256(("R68|strict|"+signature+"".join(catalog.HASHES.values())).encode()).hexdigest()
    return packet(dest, data["stage"], source, data, data["counts"])


def development(folder, dest):
    raw, _, signature = italy.extract(folder, "dev")
    if raw["rows"] != alternate.rows(folder, "dev"):
        raise ValueError("development mismatch")
    keys, _ = catalog.project(folder)
    if keys != [list(anonymous.visible(k)) for k in raw["items"]]:
        raise ValueError("lower-grade mapping")
    rows = [[s, p, g, [[keys[i], y] for i, y in old], [[keys[i], y] for i, y in new]]
            for s, p, g, old, new in raw["rows"] if g == "fit"]
    data = frame(rows, "dev")
    if len(rows) != 2614 or data["counts"]["forecasts"] != 51356:
        raise ValueError("fit support")
    return _pack(data, dest, signature)


def _items(folder):
    import openpyxl
    path = Path(folder)/BOOK
    if sha256(path.read_bytes()).hexdigest() != catalog.HASHES[BOOK]:
        raise ValueError("workbook pin")
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = [r for r in book["T23L G8-9"].iter_rows(min_row=2, values_only=True)
                if (r[16], r[17], r[18], r[20]) == (1, "MC", 4, "Yes") and r[4] in ("M", "S")]
    finally:
        book.close()
    if (len(rows) != 131 or len({r[i] for r in rows for i in (0, 1)}) != 262 or
            any(r[5] != 8 or r[19].strip() not in ("A", "B", "C", "D") for r in rows)):
        raise ValueError("upper grade selection")
    return [[r[i] for r in rows] for i in (0, 1)], ["ABCD".index(r[19].strip())+1 for r in rows]


def _project(table, folder, country, code, modes):
    import numpy as np
    fields = ["IDCNTRY", "IDSCHOOL", "IDSTUD", "JKZONE", "JKREP", "TOTWGT"]
    (old, new), answers = _items(folder)
    raw = table[fields+old+new].to_numpy(dtype=float)
    if not np.isfinite(raw[:, :6]).all() or np.any(raw[:, :5] != np.trunc(raw[:, :5])):
        raise ValueError("invalid controls")
    width = len(answers)
    keys = {m: catalog.project(folder, mode=m)[1] for m in modes}
    profiles = {m: [] for m in modes}
    roster = []
    for values in raw:
        nation, sch, pupil, zone, unit = map(int, values[:5])
        w = float(values[5])
        if nation != code or min(sch, pupil, zone) <= 0 or unit not in (0, 1) or w <= 0:
            raise ValueError("invalid sampling ID")
        name = sha256(f"R68|{country}|{pupil}".encode()).hexdigest()
        roster.append([sch, name, zone, unit, w])
        waves = []
        for b in (6, 6+width):
            waves.append([(i, int(x == answers[i])) for i, x in enumerate(values[b:b+width])
                          if x in (1, 2, 3, 4)])
        if not waves[1]:
            continue
        for mode, mapping in keys.items():
            body = [[[mapping[i], y] for i, y in wave] for wave in waves]
            profiles[mode].append([sch, name, "test", *body])
    return sorted(roster), {k: sorted(v) for k, v in profiles.items()}


def build(folder, dest, country):
    import rdata
    if country not in PINS:
        raise ValueError("unregistered grade panel")
    code, n, schools, zones, checksum = PINS[country]
    path = Path(folder)/("bsa"+country.lower()+"m8l.rdata")
    if sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError("unexpected source")
    df = rdata.read_rda(path)[path.stem]
    if not df.columns.is_unique or len(df) != n:
        raise ValueError("file dimensions")
    roster, rows = _project(df, folder, country, code, ("strict", "geometry"))
    _validate(roster, n, schools, zones)
    for mode in rows:
        if rows[mode] != reader.project(df, folder, country, mode=mode):
            raise ValueError("row and column readers disagree: "+mode)
    info = _pack(frame(rows["strict"], "test"), dest, checksum)
    return info, roster, frame(rows["geometry"], "test")
