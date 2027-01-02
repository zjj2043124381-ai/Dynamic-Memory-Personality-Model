"""TIMSS 4–5 anonymous-topic packets. Project privately before service.

Only the data custodian sees original positions, all answers or survey fields.
A private pupil hash has no modeling role. The R65 namespace aligns the two
readers, country included. The countries in each round have disjoint codes.
"""
from hashlib import sha256
from pathlib import Path

from research.round54.source import packet
from research.round63 import source as ita, replay
from research.round65.source import _project
from . import anonymous

PINS = {
    "MKD": (807, 4866, 150, 87, "a8f33e0ee65aa99b15cc5af11c954581ca76487c6f2151b3940245669ee5838a"),
    "MNE": (499, 4559, 141, 125, "b6146478322aa416e0e15cf09e2b1bd4588e0d824b302867ef12c6cb943d8794")
}
EXPECTED = dict(items=140, held_items=20, families=19, held_families=4,
                aliases=5, held_multiplicity=[12, 3, 3, 1, 1], held_singletons=2)


def project(data, dest, stage, signature, *, projector=anonymous):
    if projector is anonymous:
        dimensions = projector.coverage(data["items"])
        if any(dimensions[k] != v for k, v in EXPECTED.items()):
            raise ValueError("topic assignment drift")
    clean = projector.prepare(data, stage)
    checksum = sha256((signature+ita.EXPECTED[ita.ITEMS]+projector.SCHEMA).encode()).hexdigest()
    return packet(dest, stage, checksum, clean, clean["counts"])


def development(folder, dest, *, projector=anonymous):
    raw, _, sig = ita.extract(folder, "dev")
    if raw["rows"] != replay.rows(folder, "dev"):
        raise ValueError("Italian record mismatch")
    return project(raw, dest, "dev", sig, projector=projector), raw


def _validate(roster, n, schools, zones):
    if (len(roster) != n or len({row[1] for row in roster}) != n or
            len({row[0] for row in roster}) != schools or
            len({row[2] for row in roster}) != zones or
            len({(row[2], row[3]) for row in roster}) != 2*zones):
        raise ValueError("ambiguous roster or incomplete sampling cells")


def build(folder, dest, country, *, pins=None, projector=anonymous):
    """Recreate a pinned panel via independent row and column traversals."""
    from math import isfinite
    import openpyxl
    import rdata

    pins = PINS if pins is None else pins
    if country not in pins:
        raise ValueError("unregistered panel")
    code, n, schools, zones, signature = pins[country]
    path = Path(folder)/("asa"+country.lower()+"m8l.rdata")
    if sha256(path.read_bytes()).hexdigest() != signature:
        raise ValueError("unexpected archive member")
    frame = rdata.read_rda(path)[path.stem]
    if len(frame) != n or not frame.columns.is_unique:
        raise ValueError("invalid frame")
    col, labels, items = ita.catalog(folder)
    fields = ["IDCNTRY", "IDSCHOOL", "IDSTUD", "JKZONE", "JKREP", "TOTWGT"]
    roster, rows = [], []

    def events(cells):
        return [[i, int(v == labels[i])] for i, v in enumerate(cells) if v in (1, 2, 3, 4)]

    matrix = frame[fields+col[0]+col[1]].to_numpy(dtype=float)
    for values in matrix:
        ids, weight = values[:5], float(values[5])
        if not all(isfinite(v) and float(v).is_integer() for v in ids):
            raise ValueError("bad survey ID")
        nation, school, pupil, zone, unit = map(int, ids)
        if (nation != code or min(school, pupil, zone) <= 0 or unit not in (0, 1)
                or not isfinite(weight) or weight <= 0):
            raise ValueError("invalid sampling control")
        key = sha256(f"R65|{country}|{pupil}".encode()).hexdigest()
        roster.append([school, key, zone, unit, weight])
        wave = 6+len(labels)
        target = events(values[wave:])
        if target:
            rows.append([school, key, "test", events(values[6:wave]), target])
    _validate(roster, n, schools, zones)
    book = openpyxl.load_workbook(ita.file(folder, ita.ITEMS), read_only=True, data_only=True)
    try:
        keys = replay._keys(book["T23L G4-5"].iter_rows(min_row=2, values_only=True))
    finally:
        book.close()
    rows.sort()
    if _project(frame, country, keys) != rows:
        raise ValueError("the two source readers disagree")
    raw = dict(rows=rows, items=items)
    return project(raw, dest, "test", signature, projector=projector), raw, sorted(roster)
