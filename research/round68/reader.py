"""R68 second, column-wise projection. Only the caller loads a student file.

The caller is responsible for locking and checking the frame and country
before invoking this verifier. Share the audited catalog taxonomy, but
derive item eligibility and binary scoring again from workbook columns.
Return only the private 'rows' of a projected R66 test packet. Do not
archive those rows, raw column names, answer codes or person hashes.
"""
from hashlib import sha256
from io import BytesIO
from math import isfinite
from numbers import Real
from pathlib import Path

from . import catalog


def _items(rows):
    headings = [" ".join(str(v).lower().split()) for v in next(rows)]

    def field(name):
        if headings.count(name) != 1:
            raise ValueError("missing or ambiguous catalog header")
        return headings.index(name)

    cols = [field(name) for name in ("subject", "grade", "item type", "response options",
                                     "scaling status", "maximum points")]
    before, after, answer = [field(k) for k in ("item id (2023)", "item id (2024)", "key")]
    codes, seen = [], set()
    for row in rows:
        subject, grade, kind, options, scaled, points = (row[j] for j in cols)
        if subject not in ("M", "S") or (kind, options, scaled, points) != ("MC", 4, "Yes", 1):
            continue
        if grade != 8 or not isinstance(row[answer], str) or row[answer].strip() not in tuple("ABCD"):
            raise ValueError("unexpected grade or response mapping")
        for name in (row[before], row[after]):
            if not isinstance(name, str) or not name.strip() or name in seen:
                raise ValueError("ambiguous wave variable")
            seen.add(name)
        codes.append((row[before], row[after], 1+"ABCD".index(row[answer].strip())))
    return codes


def _mapping(folder):
    import openpyxl
    name = "T23L_ItemInformation_G8-9.xlsx"
    source = (Path(folder)/name).read_bytes()
    if sha256(source).hexdigest() != catalog.HASHES[name]:
        raise ValueError("unexpected high-grade catalog")
    workbook = openpyxl.load_workbook(BytesIO(source), read_only=True, data_only=True)
    try:
        codes = _items(workbook.active.iter_rows(values_only=True))
    finally:
        workbook.close()
    if len(codes) != 131:
        raise ValueError("incorrect eligible catalog size")
    return codes


def _ident(value):
    if (not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value)
            or value < 1 or int(value) != value):
        raise ValueError("invalid survey identifier")
    return int(value)


def _column(frame, name):
    try:
        return frame[name]
    except KeyError:
        raise ValueError("required survey variable absent") from None


def project(frame, folder, country, mode="strict"):
    """Read eligible columns in workbook order. No array materialization.

    Keep all valid historical observations, including repeated aliases.
    Omit unscorable follow-up only after validating the complete roster.
    """
    if (not isinstance(country, str) or len(country) != 3 or not country.isascii()
            or not country.isalpha() or not country.isupper()):
        raise ValueError("expected a three-letter country tag")
    if hasattr(frame, "columns") and not frame.columns.is_unique:
        raise ValueError("duplicate frame columns")
    _, keys = catalog.project(folder, mode)
    mapping = _mapping(folder)
    if not keys or len(keys) != len(mapping):
        raise ValueError("misaligned catalogs")
    rows, seen = [], set()
    for sch, stu in zip(_column(frame, "IDSCHOOL"), _column(frame, "IDSTUD"), strict=True):
        school, pupil = _ident(sch), _ident(stu)
        if pupil in seen:
            raise ValueError("duplicate pupil")
        seen.add(pupil)
        person = sha256(f"R68|{country}|{pupil}".encode()).hexdigest()
        rows.append([school, person, "test", [], []])
    if not rows:
        raise ValueError("empty frame")
    for key, (before, after, correct) in zip(keys, mapping, strict=True):
        if (len(key) != 4 or any(type(i) is not int for i in key) or key[2] != -1
                or min(key[0], key[1], key[3]) < 0):
            raise ValueError("unexpected key projection")
        for j, name in ((3, before), (4, after)):
            for row, value in zip(rows, _column(frame, name), strict=True):
                if isinstance(value, Real) and not isinstance(value, bool) and value in (1, 2, 3, 4):
                    row[j].append([list(key), int(value == correct)])
    return sorted(row for row in rows if row[4])
