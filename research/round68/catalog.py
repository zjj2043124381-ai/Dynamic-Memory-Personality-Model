"""Grade transfer by shared *names*. No item text, answer or pupil inputs.

The strict scheme aligns subject, content-domain spelling and cognition.
These are catalog overlaps, not evidence of equivalence in difficulty or
even comparable constructs. The optional geometry sensitivity only reverses
the order of two nouns. Never infer equivalence of life science with biology,
physical science with chemistry or physics, or data with data and probability.
No evidence here supports equating individual assessment items across grades.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple


HASHES = {
    "T23L_ItemInformation_G4-5.xlsx": "568954ab5b9155cbf0ee1f63f6cb934c0cb0905d568a17752489abae13b9b067",
    "T23L_Codebook_G4-5.xlsx": "1a5110c2ad0dc1babb4bb1337227f7af462ff912c998d124f00d9a841e060419",
    "T23L_ItemInformation_G8-9.xlsx": "48ad925bdc14e3b56e0137f15844e104075aacfc5befcdae6950962e2c7be248",
    "T23L_Codebook_G8-9.xlsx": "efef8f2bd208ca8d3ded471b1492b5ea89f135c5a548fc54fa5dc365c372c28e",
}
# Zero-based, deliberately omit answer, question description and secure fields.
HEADERS = {0: "item id (2023)", 1: "item id (2024)", 4: "subject", 5: "grade",
           10: "content domain", 11: "topic area", 13: "cognitive domain",
           16: "maximum points", 17: "item type", 18: "response options", 20: "scaling status"}


class _Entry(NamedTuple):
    subject: str
    content: str
    cognition: str
    area: str  # case-sensitive topic area, audit only


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("missing category or field")
    return " ".join(value.split())


def _select(rows, grade, names):
    """Private crosswalk check. Only four descriptive fields survive."""
    header = next(rows)
    if any(_text(header[i]).casefold() != title for i, title in HEADERS.items()):
        raise ValueError("item worksheet schema changed")
    result, seen = [], set()
    for row in rows:
        if (row[4] not in ("M", "S") or (row[16], row[17], row[18], row[20]) != (1, "MC", 4, "Yes")):
            continue
        if row[5] != grade or type(row[16]) is not int or type(row[18]) is not int:
            raise ValueError("incorrect grade or category type")
        for code in (row[0], row[1]):
            if not isinstance(code, str) or not code.strip() or code in seen or names.get(code) != 1:
                raise ValueError("missing or ambiguous variable in item or codebook")
            seen.add(code)
        result.append(_Entry(row[4], _text(row[10]).casefold(),
                             _text(row[13]).casefold(), _text(row[11])))
    if not result:
        raise ValueError("empty catalog")
    return result, seen


def _load(folder):
    from openpyxl import load_workbook
    paths = {name: Path(folder)/name for name in HASHES}
    for name, path in paths.items():
        if sha256(path.read_bytes()).hexdigest() != HASHES[name]:
            raise ValueError("catalog source drift: "+name)
    all_ids, catalogs = set(), []
    for grade, size in ((4, 140), (8, 131)):
        tag = f"G{grade}-{grade+1}.xlsx"
        book = load_workbook(paths["T23L_Codebook_"+tag], read_only=True, data_only=True)
        try:
            sheet = book.worksheets[1]
            col = sheet.iter_rows(max_col=1, values_only=True)
            if next(col) != ("Variable",):
                raise ValueError("expected variable column")
            names = Counter(r[0] for r in col)
        finally:
            book.close()
        book = load_workbook(paths["T23L_ItemInformation_"+tag], read_only=True, data_only=True)
        try:
            if len(book.worksheets) != 1 or book.active.max_column != 22:
                raise ValueError("unexpected item sheet")
            rows = book.active.iter_rows(max_col=21, values_only=True)
            entries, ids = _select(rows, grade, names)
        finally:
            book.close()
        if len(entries) != size or all_ids.intersection(ids):
            raise ValueError("catalog support or disjointness changed")
        all_ids.update(ids)
        catalogs.append(entries)
    return catalogs


def _project(lower, upper, mode):
    if mode not in ("strict", "geometry"):
        raise ValueError("unknown domain alignment")
    subjects, domains, cognition = {}, {}, {}

    def key(e):
        d = e.content
        if mode == "geometry" and e.subject == "M" and d == "geometry and measurement":
            d = "measurement and geometry"
        return [subjects.setdefault(e.subject, len(subjects)),
                domains.setdefault((e.subject, d), len(domains)), -1,
                cognition.setdefault(e.cognition, len(cognition))]

    # First occurrence, lower grades first, preserving R63 low-grade
    # numbering for the three visible fields. No upper-grade re-indexing.
    return [key(e) for e in lower], [key(e) for e in upper]


def project(folder, mode="strict"):
    """Return private (lower, upper) visible-key lists in eligible row order.

    Each entry is [subject, subject-specific domain, -1, cognition].
    The sentinel means unobserved topic. Do not pass to a raw-topic split.
    """
    return _project(*_load(folder), mode)


def _support(lower, upper):
    def counts(key):
        a, b = Counter(map(key, lower)), Counter(map(key, upper))
        return dict(lower=len(a), upper=len(b), common=len(a.keys() & b.keys()),
                    unseen_keys=len(b.keys()-a.keys()), unseen_items=sum(b[k] for k in b.keys()-a.keys()),
                    upper_singletons=sum(v == 1 for v in b.values()))
    return dict(visible=counts(tuple), content=counts(lambda k: tuple(k[:2])),
                cognition=counts(lambda k: k[-1]), subject=counts(lambda k: k[0]))


def report(folder):
    """Aggregate support only. No private item lists or answer keys."""
    lower, upper = _load(folder)
    areas = {}
    for mode in ("original", "casefold", "casefold_with_content"):
        def topic(e):
            context = (e.content,) if mode == "casefold_with_content" else ()
            return (e.subject, *context, e.area if mode == "original" else e.area.casefold())
        a, b = set(map(topic, lower)), set(map(topic, upper))
        areas[mode] = dict(lower=len(a), upper=len(b), common=len(a & b),
                           unseen_upper_items=sum(topic(e) not in a for e in upper))
    return dict(status="PARTIAL", release="BLOCKED", lower_items=len(lower), upper_items=len(upper),
                cross_grade_id_overlap=0, area_names=areas,
                **{mode: _support(*_project(lower, upper, mode)) for mode in ("strict", "geometry")})
