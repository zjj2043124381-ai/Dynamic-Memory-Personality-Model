"""R75. Project IEA public-use files privately before scoring.

Keys omit all worksheet item identifiers. The caller owns the files. Neither
item metadata, numeric family IDs nor answer columns are public artifacts.
"""
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile

from research.round54.source import packet
from research.round66.source import _validate
from research.round68 import catalog, source as previous


PINS = {
    "FIN": (246, 4874, 154, 75, "e", "558ede16af347e4bb67d4ce3d85c8d6269c4ded6130e35cfeb250dc2eff7afa1"),
    "CHL": (152, 4115, 164, 75, "e", "5e05782defa35e136cfddf71ff81cd592e3feedaa5ad89b23365a89c2e5e232d"),
    "JPN": (392, 4446, 142, 72, "", "c4e686686866bc90cb325b2dda3e79ad49cd95e8899100824d258b80e2d6a6d6"),
}
PAPER = "T19_G8_Item Information.xlsx"
BOOKS = {
    "T23_ItemInformation_G4.xlsx": "d778bea731af52f6c01be75da674cab707dfa179e478414c3d47695d7b9b4a31",
    "T23_ItemInformation_G8.xlsx": "4b92e3b50e53ca981f79dc24f4149fbff7452541877c2d7ad4b39bd756acccb5",
    "t19_Item.zip": "3cb4b133baea9f4bcc40be4e8852485e3988fd8e84547913fe8537da279a4c06",
    "t19_Code.zip": "e0795d73503f0bfb16696caa5b0420ed45a41a45f3eeaf5046c5ba2327fb4a06",
}
FIELDS = ["IDCNTRY", "IDSCHOOL", "IDSTUD", "JKZONE", "JKREP", "TOTWGT"]


def _book(path, member=None):
    import openpyxl
    blob = path.read_bytes()
    expected = {**BOOKS, **catalog.HASHES}[path.name]
    if sha256(blob).hexdigest() != expected:
        raise ValueError("unexpected metadata file")
    if member is not None:
        with ZipFile(BytesIO(blob)) as z:
            if z.namelist().count(member) != 1:
                raise ValueError("missing or duplicated sheet")
            blob = z.read(member)
    return openpyxl.load_workbook(BytesIO(blob), read_only=True, data_only=True)


def family(raw):
    return "".join(re.findall(r"\d+", str(raw)))


def role(raw):
    tag = family(raw)
    if not tag or not tag.isascii():
        raise ValueError("invalid question family")
    return sha256(("r75|"+tag).encode("ascii")).digest()[0] % 2


def exclusion(folder):
    """Remove collisions even across subject, form, grade, and part suffix."""
    seen = set()
    for g in (4, 8):
        for n, width in ((f"T23_ItemInformation_G{g}.xlsx", 1),
                         (f"T23L_ItemInformation_G{g}-{g+1}.xlsx", 2)):
            wb = _book(Path(folder)/n)
            try:
                for sheet in wb.worksheets:
                    for row in sheet.iter_rows(min_row=2, max_col=width, values_only=True):
                        seen.update(family(x) for x in row if x)
            finally:
                wb.close()
    return seen


def mapping(folder, mode):
    if mode not in ("", "e"):
        raise ValueError("unregistered form")
    root = Path(folder)
    wb = _book(root/"t19_Code.zip", "T19_G8_Codebook.xlsx")
    try:
        fields = Counter(r[0] for r in wb["BSAM7"].iter_rows(min_row=2, max_col=1, values_only=True))
    finally:
        wb.close()
    prohibited = exclusion(root)
    taken = []
    workbook = _book(root/"t19_Item.zip", mode+PAPER)
    try:
        for name in ("MAT", "SCI"):
            sheet = workbook[name]
            rows = sheet.iter_rows(values_only=True)
            header = next(rows)
            if (header[0], header[8], header[11], header[15]) != ("Item ID", "Content Domain", "Cognitive Domain", "Key"):
                raise ValueError("unexpected item layout")
            for r in rows:
                if r[7] != "Yes" or r[12:15] != (1, "MC", 4) or family(r[0]) in prohibited:
                    continue
                if (str(r[3]) != "8" or r[4] != name[0] or fields[r[0]] != 1
                        or r[15].strip() not in ("A", "B", "C", "D")):
                    raise ValueError("ambiguous question")
                taken.append(r)
    finally:
        workbook.close()
    items = [catalog._Entry(r[4], catalog._text(r[8]).casefold(),
                            catalog._text(r[11]).casefold(), "") for r in taken]
    lower, high = catalog._project(catalog._load(root)[0], items, "strict")
    address = [(r[0], role(r[0]), key, "ABCD".index(r[15].strip())+1)
               for r, key in zip(taken, high, strict=True)]
    known = set(map(tuple, lower))
    verify_map(address, known, prohibited, 91 if mode else 92)
    return address


def verify_map(address, known, prohibited, count):
    old, new = [{family(name) for name, j, _, _ in address if phase == j} for phase in (0, 1)]
    if (len(address) != count or len({r[0] for r in address}) != count
            or len(new | old) != 87 or old & new or (old | new) & prohibited
            or sum(j == 1 for _, j, _, _ in address) != 45
            or sum(j == 1 and tuple(k) not in known for _, j, k, _ in address) != 31
            or any(role(x) != split for x, split, _, _ in address)):
        raise ValueError("broken family separation or support")


def project(df, country, specs, address):
    import numpy as np
    code, count, schools, zones, _, _ = specs
    if (not df.columns.is_unique or len(df) != count or
            any(name not in df for name, *_ in address)):
        raise ValueError("missing response field or person")
    items = df[FIELDS+[a[0] for a in address]].to_numpy(dtype=float)
    if (not np.isfinite(items[:, :6]).all() or not (items[:, 5] > 0).all()
            or not np.equal(items[:, :5], np.floor(items[:, :5])).all()):
        raise ValueError("invalid survey fields")
    rows, roster = [], []
    for line in items:
        nation, school, ident, zone, copy = map(int, line[:5])
        if nation != code or min(school, ident, zone) < 1 or copy not in (0, 1):
            raise ValueError("outside population")
        person = sha256(f"R75|{country}|{ident}".encode()).hexdigest()
        roster.append([school, person, zone, copy, float(line[5])])
        lists = [[], []]
        for v, (_, which, k, correct) in zip(line[6:], address, strict=True):
            if v in (1, 2, 3, 4):
                lists[which].append([k, int(v == correct)])
        if lists[1]:
            rows.append([school, person, "test", *lists])
    _validate(roster, count, schools, zones)
    return sorted(roster), sorted(rows)


def build(folder, dest, country, *, pins=None):
    """Override pins only in separately registered replications."""
    import pandas as pd
    from . import reader
    table = PINS if pins is None else pins
    if country not in table:
        raise ValueError("not registered")
    specs = table[country]
    mode, sig = specs[-2:]
    path = Path(folder)/("bsa"+country.lower()+"m7.sas7bdat")
    if sha256(path.read_bytes()).hexdigest() != sig:
        raise ValueError("raw file mismatch")
    inputs = pd.read_sas(path, format="sas7bdat", encoding=None)
    address = mapping(folder, mode)
    roster, rows = project(inputs, country, specs, address)
    if rows != reader.rebuild(inputs, folder, mode, country):
        raise ValueError("second projection failed")
    data = previous.frame(rows, "test")
    provenance = sha256(("R75|"+sig+"".join(BOOKS.values())+"".join(catalog.HASHES.values())).encode()).hexdigest()
    return packet(dest, "test", provenance, data, data["counts"]), roster
