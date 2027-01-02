"""Independent in-memory reader for the frozen TIMSS 2023L R63 panel.

Only the selected country and item workbook enter this reader. rdata has to
materialize the whole selected R frame, including columns ignored downstream.
No R objects, keys, row-level data or private digests are written here.
"""
from hashlib import sha256
from io import BytesIO
from math import isfinite
from numbers import Real
from pathlib import Path
import warnings


ITEMS = "T23L_ItemInformation_G4-5.xlsx"
COUNTRY = {"dev": ("ITA", "asaitam8l.rdata"), "test": ("SWE", "asaswem8l.rdata")}
PINS = {
    ITEMS: "568954ab5b9155cbf0ee1f63f6cb934c0cb0905d568a17752489abae13b9b067",
    "asaitam8l.rdata": "0b8cc96021250c3953f3b74a1e3f04bf27a8559f2971e7b61f4783d02457509b",
    "asaswem8l.rdata": "a9bbf68307552dc615b560ddea9407a8f58f43df850955c3aab9a623e53aa759",
}


def _verified(folder, member):
    """Pin bytes before invoking either decoder, without opening the other country."""
    buf = (Path(folder)/member).read_bytes()
    if sha256(buf).hexdigest() != PINS[member]:
        raise ValueError("unregistered member")
    return BytesIO(buf)


def _keys(records):
    """Retain the workbook's relative row order. No deduplication by item name."""
    accepted = []
    for row in records:
        if not row or not any(row):
            continue
        if len(row) < 21:
            raise ValueError("short item row")
        if row[4] not in ("M", "S") or row[16:19] != (1, "MC", 4) or row[20] != "Yes":
            continue
        if not all(isinstance(v, str) and v.strip() for v in row[:2]):
            raise ValueError("missing item field")
        choice = {"A": 1, "B": 2, "C": 3, "D": 4}.get(row[19])
        if choice is None:
            raise ValueError("invalid choice key")
        accepted.append((row[0], row[1], choice))
    return accepted


def _id(value):
    if (not isinstance(value, Real) or isinstance(value, bool) or
            not isfinite(value) or value <= 0 or value != int(value)):
        raise ValueError("missing or invalid identifier")
    return int(value)


def _folds(schools, country):
    if country == "SWE":
        return dict.fromkeys(schools, "test")
    if country != "ITA":
        raise ValueError("unexpected country")
    ordered = sorted(set(schools), key=lambda s: sha256(f"R63|school|ITA|{s}".encode()).digest())
    a, b = 3*len(ordered)//5, 4*len(ordered)//5
    return {s: "fit" if i < a else "first" if i < b else "recover"
            for i, s in enumerate(ordered)}


def _project(frame, keys, country):
    """Column-major projection. Split on the full school universe before selection."""
    schools = list(map(_id, frame["IDSCHOOL"]))
    groups = _folds(schools, country)
    original = list(map(_id, frame["IDSTUD"]))
    if len(set(original)) != len(original):
        raise ValueError("duplicate student")
    roster = [[school, sha256(f"R63|{country}|{pupil}".encode()).hexdigest(),
               groups[school], [], []]
              for school, pupil in zip(schools, original, strict=True)]
    for number, (before, after, choice) in enumerate(keys):
        for target, field in ((3, before), (4, after)):
            for entry, answer in zip(roster, frame[field], strict=True):
                # TIMSS guide pp. 49–51. R nonresponses can be numeric.
                if (isinstance(answer, Real) and not isinstance(answer, bool)
                        and answer in (1, 2, 3, 4)):
                    entry[target].append([number, int(answer == choice)])
    return sorted(entry for entry in roster if entry[4])


def rows(folder, stage):
    """Return private rows for exactly one stage. Never publish the output."""
    if stage not in COUNTRY:
        raise ValueError("expected dev or test")
    country, member = COUNTRY[stage]
    item_bytes = _verified(folder, ITEMS)
    r_bytes = _verified(folder, member)
    import openpyxl
    import rdata

    book = openpyxl.load_workbook(item_bytes, read_only=True, data_only=True)
    try:
        keys = _keys(book["T23L G4-5"].iter_rows(min_row=2, values_only=True))
    finally:
        book.close()
    if len(keys) != 140:
        raise ValueError("wrong number of four-choice items")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Missing constructor for R class .*")
        tables = rdata.read_rda(r_bytes)
    if len(tables) != 1:
        raise ValueError("ambiguous country frame")
    table, = tables.values()
    if not table.columns.is_unique:
        raise ValueError("ambiguous variable")
    return _project(table, keys, country)
