"""Independent, local-only R56 reconstruction. Never log or serialize its rows."""
import csv
from contextlib import ExitStack
from io import TextIOWrapper
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile


_KEYS = ("school_id", "user_id", "problem_id", "template_id")
_ARCHIVE_MEMBER = "2012-2013-data-with-predictions-4-final.csv"


def _number(value):
    return int(value) if value.isascii() and value.isdecimal() else 0


def _columns(stream, fields):
    rows = csv.reader(stream, strict=True)
    names = next(rows, ())
    if any(names.count(key) != 1 for key in fields):
        raise ValueError("missing or ambiguous CSV column")
    positions = [names.index(key) for key in fields]
    for row in rows:
        if not row:
            continue
        if len(row) != len(names):
            raise ValueError("CSV width mismatch")
        yield tuple(row[i] for i in positions)


def _exclude(base):
    # Independent namespaces, including IDs in rows never eligible for training.
    banned = [set() for _ in _KEYS]
    with ExitStack() as stack:
        skill = stack.enter_context((base / "skill.dat").open(encoding="latin1", newline=""))
        arc = stack.enter_context(ZipFile(base / "r47.zip"))
        if arc.namelist().count(_ARCHIVE_MEMBER) != 1:
            raise ValueError("expected one R47 source table")
        raw = stack.enter_context(arc.open(_ARCHIVE_MEMBER))
        past = stack.enter_context(TextIOWrapper(raw, encoding="latin1", newline=""))
        for table in (skill, past):
            for row in _columns(table, _KEYS):
                for i, value in enumerate(row):
                    key = _number(value)
                    if key:
                        banned[i].add(key)
    return banned


def _eligible(base, banned):
    fields = _KEYS + ("order_id", "original", "answer_type", "correct")
    with (base / "non-full.csv").open(encoding="latin1", newline="") as stream:
        for row in _columns(stream, fields):
            if row[5] != "1" or row[6] == "open_response":
                continue
            school, pupil, problem, template, order = map(_number, row[:5])
            ids = (school, pupil, problem, template)
            if not order or not all(ids) or any(v in banned[i] for i, v in enumerate(ids)):
                continue
            if row[7] not in ("0", "1"):
                raise ValueError("nonbinary first correctness")
            yield school, pupil, order, int(row[7])


def rebuild(folder):
    """Build the held-out packet by sorting eligible logs independently of training."""
    base = Path(folder)
    old = csv.field_size_limit()
    try:
        csv.field_size_limit(max(old, 16_000_000))
        ordered = sorted(_eligible(base, _exclude(base)))
    finally:
        csv.field_size_limit(old)
    used, packet = set(), []
    for (school, pupil), group in groupby(ordered, key=lambda row: row[:2]):
        if pupil in used:
            raise ValueError("cross-school pupil")
        used.add(pupil)
        history = []
        previous = None
        for _, _, order, correct in group:
            if previous == order:
                raise ValueError("duplicate pupil order")
            previous = order
            history.append([len(history), 0, correct])
        if len(history) >= 2:
            packet.append([school, history])
    return packet
