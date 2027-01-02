"""R57 private question-level reassembly from the original held-out export."""
import csv
import io
from itertools import groupby
import tarfile


_SOURCE = "XES3G5M/question_level/test_quelevel.csv"
_FIELDS = ("uid", "questions", "concepts", "timestamps", "responses")


def _sequence(questions, concepts, timestamps, responses):
    axes = [s.split(",") for s in (questions, concepts, timestamps, responses)]
    timeline = []
    for order, (q, concept, t, y) in enumerate(zip(*axes, strict=True)):
        time, question = int(t), int(q)
        if time <= 0 or question < 0 or not question % 2:
            continue
        if y not in ("0", "1"):
            raise ValueError("nonbinary answer")
        skill = min(int(part) for part in concept.split("_"))
        if skill < 0:
            raise ValueError("invalid concept")
        timeline.append((time, question, order, skill, int(y)))
    # The input position, never a response or KC, breaks a question tie.
    out = []
    for _, tied in groupby(sorted(timeline), key=lambda event: event[0]):
        _, question, _, skill, answer = next(tied)
        out.append([question, skill, answer])
        if len(out) == 40:
            break
    return out


def _read(fileobj):
    table = csv.reader(fileobj, strict=True)
    header = next(table, ())
    if any(header.count(k) != 1 for k in _FIELDS):
        raise ValueError("missing or ambiguous columns")
    pos = [header.index(k) for k in _FIELDS]
    by_user = {}
    for row in table:
        if len(row) != len(header):
            raise ValueError("unexpected row width")
        uid, *values = (row[i] for i in pos)
        key = int(uid)
        if key < 0 or key in by_user:
            raise ValueError("invalid or duplicate user")
        by_user[key] = _sequence(*values)
    return [[uid % 2, by_user[uid]] for uid in sorted(by_user) if len(by_user[uid]) >= 2]


def rebuild(path):
    """Return a local ordinal packet, with parity for audit only. Do not export."""
    previous = csv.field_size_limit()
    try:
        csv.field_size_limit(max(previous, 16_000_000))
        with tarfile.open(path, "r:gz") as archive:
            matches = [item for item in archive if item.name == _SOURCE]
            if len(matches) != 1 or not matches[0].isfile():
                raise ValueError("expected exactly one original test table")
            with archive.extractfile(matches[0]) as stream:
                with io.TextIOWrapper(stream, encoding="utf-8-sig", newline="") as text:
                    return _read(text)
    finally:
        csv.field_size_limit(previous)
