"""R64 country-fenced, column-wise replay with a separate survey roster.

Reuse the *secondary* R63 item filter, never the primary R64 row reader.
extract() materializes the selected country frame. Call only after the
appropriate score lock. Neither of its private outputs belongs in a report.
"""
from collections import Counter
from hashlib import sha256
from io import BytesIO
from math import isfinite
from numbers import Real
from pathlib import Path
import warnings

from research.round63.replay import ITEMS, _id, _keys, _verified


_SOURCES = {
    "JOR": (400, "asajorm8l.rdata",
            "f756deb9bb13e25eec7d74f4c898a030539316b06998e10b23d390be23c21631"),
    "SVN": (705, "asasvnm8l.rdata",
            "2e88269c8c544f4f96256bd10f82b866685c6a21242d2a72de4840e5d0467753"),
}
_DESIGN = ("IDCNTRY", "IDSCHOOL", "IDSTUD", "JKZONE", "JKREP", "TOTWGT")


def _roster(frame, country):
    """Preserve both quasi-schools even when their IDSCHOOL is identical."""
    if country not in _SOURCES:
        raise ValueError("unknown country")
    try:
        columns = [frame[name] for name in _DESIGN]
    except KeyError as error:
        raise ValueError("missing design field") from error
    seen = set()
    roster = []
    for nation, school, student, zone, unit, weight in zip(*columns, strict=True):
        if _id(nation) != _SOURCES[country][0]:
            raise ValueError("country mismatch")
        school, student, zone = map(_id, (school, student, zone))
        if student in seen:
            raise ValueError("duplicate student")
        seen.add(student)
        if not isinstance(unit, Real) or isinstance(unit, bool) or unit not in (0, 1):
            raise ValueError("invalid JKREP")
        if (not isinstance(weight, Real) or isinstance(weight, bool)
                or not isfinite(weight) or weight < 0):
            raise ValueError("invalid TOTWGT")
        key = sha256(f"R64|{country}|{student}".encode()).hexdigest()
        roster.append([school, key, zone, int(unit), float(weight)])
    if not roster:
        raise ValueError("empty roster")
    return roster


def _project(frame, keys, country):
    roster = _roster(frame, country)
    panel = [[s, k, "test", [], []] for s, k, *_ in roster]
    for j, (past, current, correct) in enumerate(keys):
        for slot, col in ((3, past), (4, current)):
            for row, value in zip(panel, frame[col], strict=True):
                if (isinstance(value, Real) and not isinstance(value, bool)
                        and value in (1, 2, 3, 4)):
                    row[slot].append([j, int(value == correct)])
    return sorted(row for row in panel if row[4]), sorted(roster)


def extract(folder, country):
    """Return (scorable panel, full roster) for exactly one locked country."""
    if country not in _SOURCES:
        raise ValueError("expected JOR or SVN")
    _, name, pin = _SOURCES[country]
    buf = (Path(folder)/name).read_bytes()
    if sha256(buf).hexdigest() != pin:
        raise ValueError("unregistered country file")
    workbook = _verified(folder, ITEMS)
    import openpyxl
    import rdata

    book = openpyxl.load_workbook(workbook, read_only=True, data_only=True)
    try:
        keys = _keys(book["T23L G4-5"].iter_rows(min_row=2, values_only=True))
    finally:
        book.close()
    if len(keys) != 140:
        raise ValueError("unexpected item count")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Missing constructor for R class .*")
        frames = rdata.read_rda(BytesIO(buf))
    if len(frames) != 1:
        raise ValueError("ambiguous country frame")
    frame, = frames.values()
    if not frame.columns.is_unique:
        raise ValueError("ambiguous variable")
    return _project(frame, keys, country)


def followup(cells):
    """Aggregate a follow-up audit. One iterable of cells per roster member.

    Cells are (value, assigned, attended). Flags are independent metadata
    about this particular item/session or None when unknown. The R file's
    NA code alone cannot separate an unassigned item, absence, malfunction,
    deletion or translation issue (TIMSS 2023L User Guide, pp. 50–51).
    Pass raw NaN/None for NA, with no automatic wrong-answer recoding.
    """
    counts = Counter()
    members = unscored = 0
    for person in cells:
        members += 1
        valid = False
        for value, assigned, attended in person:
            if any(flag is not None and type(flag) is not bool
                   for flag in (assigned, attended)):
                raise ValueError("status needs binary metadata or None")
            if value is None or (isinstance(value, Real) and value != value):
                if assigned is False:
                    status = "not_assigned"
                elif assigned is True and attended is False:
                    status = "absent"
                else:
                    status = "unknown_na"
            elif not isinstance(value, Real) or isinstance(value, bool):
                raise ValueError("invalid item type")
            elif value in (1, 2, 3, 4, 6, 96, 9, 99):
                if assigned is False or attended is False:
                    raise ValueError("observed response contradicts metadata")
                if value in (1, 2, 3, 4):
                    status = "scorable"
                    valid = True
                else:
                    status = "not_reached" if value in (6, 96) else "omitted_or_invalid"
            else:
                status = "unknown_code"
            counts[status] += 1
        unscored += not valid
    return {"roster": members, "no_scorable": unscored, "cells": dict(counts)}
