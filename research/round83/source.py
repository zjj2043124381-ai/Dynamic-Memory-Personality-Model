"""R83. Pinned, dual projection of two CRAN R2MLwiN educational panels.

PARTIAL / BLOCKED. No download, fitting, decision, scoring or disclosure.
Pre-lock: use inspect() only. Post-lock: build() small PRIVATE packets.
The outcome-free metadata path skips all target fields in the direct reader
and blanks them in the buffer *before* generic R-object deserialization.
The analyst controls access to the archive. This is not cryptographic sealing.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path
import lzma
import struct
import tarfile

from research.round54.source import packet


FILE = "R2MLwiN_0.8-10.tar.gz"
ARCHIVE = "35e52d28767fd2a3c956a6b8b93a2223909307c6c614a8597128e74d58d67235"
DESCRIPTION = "3d9c474d053e079621135ca9e062268d3e0be1f14b89c23c590c3abb24d8526d"
PANELS = ("tutorial", "alevchem")
# School/pupil pairs (in source order) pinned independently of scores.
SPEC = {
    "tutorial": {
        "rda": "970ff65406206117f13e8f3b369e182fc111e8c7b37e47cd92b89b12d673e3e1",
        "xdr": "f6ebec57510dba1c2b5aa2352db9f1bf79f5fca35dcf01b92eb033e3c7e93a14",
        "manual": "1c513e879afed224693b59b12158218a24979004a057b17950cc9e9ac2cfc93c",
        "registry": "f12eea6a3ebbdb23a8c85fd5abd018b7e15160e780b867db84d7c75c78f364d8",
        "n": 4059, "schools": (25, 10, 30), "people": (1621, 686, 1752),
        "types": ((51, 781), (17013, 781), (35377, 14), (100337, 14)),
        "cols": ("school", "student", "normexam", "cons", "standlrt", "sex",
                 "schgend", "avslrt", "schav", "vrband"),
    },
    "alevchem": {
        "rda": "8b620ec952b34f64cd3fd40363f30fd10fa650ff6ebffbbcad40ca090fab33ee",
        "xdr": "efa63767c70b11d2a70ed6f6a49642797cd6713c5a08055e63b1d93b909119dd",
        "manual": "469c8d1f66aeb1e7e656fb692d44eb20cf796fd743e72b9575d2982ecb6300e1",
        "registry": "a367ce194a43f3174ed1b8f4eb6dc8da026c84ede447e27a7e697e64b5ed1bdf",
        "n": 2166, "schools": (90, 30, 100), "people": (1021, 214, 931),
        "types": ((51, 13), (8723, 13), (17395, 14), (34731, 781), (43549, 13)),
        "cols": ("lea", "estab", "pupil", "a_point", "gcse_tot", "gcse_no",
                 "cons", "gender"),
    },
}
TAGS = ("fit", "cal", "test")
STAGES = {"dev": ("fit", "cal"), **{k: (k,) for k in TAGS}, "metadata": ()}


def _check(value, detail="metadata"):
    if not value:
        raise ValueError("R83 validation failure: "+detail)


def _spec(panel):
    _check(panel in PANELS, "panel")
    return SPEC[panel]


def _pin(blob, signature):
    _check(sha256(blob).hexdigest() == signature, "source hash")
    return blob


def _load(folder, panel):
    spec = _spec(panel)
    blob = _pin((Path(folder)/FILE).read_bytes(), ARCHIVE)
    with tarfile.open(fileobj=BytesIO(blob), mode="r:gz") as archive:
        def member(path, signature):
            entries = [a for a in archive if a.name == "R2MLwiN/"+path]
            _check(len(entries) == 1 and entries[0].isreg(), "member")
            return _pin(archive.extractfile(entries[0]).read(), signature)
        member("DESCRIPTION", DESCRIPTION)
        member("man/"+panel+".Rd", spec["manual"])
        rda = member("data/"+panel+".rda", spec["rda"])
    raw = _pin(lzma.decompress(rda), spec["xdr"])
    _check(raw.startswith(b"RDX2\nX\n"), "serialization")
    for off, kind in spec["types"]:
        _check(struct.unpack_from(">II", raw, off) == (kind, spec["n"]), "vector layout")
    return raw


def _number(raw, start, fmt, i):
    return struct.unpack_from(fmt, raw, start+8+struct.calcsize(fmt)*i)[0]


def _id(v):
    n = int(v)
    _check(0 < n == v, "unknown identifier")
    return n


def _index(raw, panel):
    # Version-specific XDR field vector reader. The two factor levels
    # in tutorial are exactly the strings 1..65 and 1..198 respectively.
    n = SPEC[panel]["n"]
    if panel == "tutorial":
        return [(_id(_number(raw, 51, ">i", i)), _id(_number(raw, 17013, ">i", i)))
                for i in range(n)]
    institutions = [(_id(_number(raw, 51, ">i", i)), _id(_number(raw, 8723, ">i", i)))
                    for i in range(n)]
    codes = {k: i for i, k in enumerate(sorted(set(institutions)), 1)}
    return [(codes[k], _id(_number(raw, 17395, ">d", i))) for i, k in enumerate(institutions)]


def assign(schools, panel="tutorial"):
    """Only integer school codes enter the whole-school split."""
    fit, cal, test = _spec(panel)["schools"]
    unique = set(schools)
    _check(len(unique) == fit+cal+test and all(type(s) is int and s > 0 for s in unique),
           "school population")
    order = sorted(unique, key=lambda s: sha256(f"R83|{panel}|school|{s}".encode("ascii")).digest())
    return {s: ("fit" if i < fit else "cal" if i < fit+cal else "test") for i, s in enumerate(order)}


def _population(index, panel):
    spec = _spec(panel)
    _check(len(index) == len(set(index)) == spec["n"], "duplicate identity")
    labels = "".join(f"{s}|{p}\n" for s, p in index).encode("ascii")
    _pin(labels, spec["registry"])
    plan = assign((s for s, _ in index), panel)
    persons = Counter(plan[s] for s, _ in index)
    _check(tuple(persons[t] for t in TAGS) == spec["people"], "participant support")
    return plan


def token(panel, school, pupil):
    # Identity binding only. Never interpret the digest as a numeric feature.
    return sha256(f"R83|{panel}|person|{school}|{pupil}".encode("ascii")).hexdigest()


def _source_pair(raw, i, panel):
    if panel == "tutorial":
        x = _number(raw, 100337, ">d", i)
        y = _number(raw, 35377, ">d", i)
        _check(isfinite(x) and isfinite(y), "non-finite linked score")
        return x, int(y >= 0.)
    x = _number(raw, 43549, ">i", i)
    y = _number(raw, 34731, ">i", i)
    _check(x != -(2**31) and y in range(1, 7), "missing GCSE or grade")
    return float(x), int(y >= 4)


def _select(index, plan, stage, panel, read_pair):
    selected = []
    for i, (s, p) in enumerate(index):
        if plan[s] in STAGES[stage]:
            x, y = read_pair(i)
            selected.append([s, token(panel, s, p), plan[s], x, y])
    return sorted(selected)


def _mask(raw, panel, selected):
    """Replace *all* out-of-stage x and y before the independent decoder.

    This never selects a row by outcome availability. Even a malformed
    target in the retained partition must stop processing rather than be
    dropped. Neutral placeholders have no analytic use.
    """
    output = bytearray(raw)
    slots = ((35377, ">d", 0.), (100337, ">d", 0.)) if panel == "tutorial" else (
             (34731, ">i", 1), (43549, ">i", 0))
    for header, fmt, dummy in slots:
        size = struct.calcsize(fmt)
        for i, keep in enumerate(selected):
            if not keep:
                struct.pack_into(fmt, output, header+8+i*size, dummy)
    return output


def _second(raw, panel, stage, selected):
    """Independent generic R deserialization after masking unopened fields."""
    import rdata
    frame = rdata.read_rda(BytesIO(_mask(raw, panel, selected)))[panel]
    spec = SPEC[panel]
    _check(tuple(frame.columns) == spec["cols"] and len(frame) == spec["n"], "R layout")
    if panel == "tutorial":
        for name, n in (("school", 65), ("student", 198)):
            _check(list(frame[name].cat.categories) == list(map(str, range(1, n+1))), "ID levels")
        index = [(int(s), int(p)) for s, p in zip(frame.school, frame.student, strict=True)]
    else:
        _check(frame.a_point.cat.ordered and list(frame.a_point.cat.categories) == list("FEDCBA"),
               "ordinal levels")
        ranks = frame[["lea", "estab"]].drop_duplicates().sort_values(["lea", "estab"])
        keys = {k: i+1 for i, k in enumerate(ranks.itertuples(index=False, name=None))}
        index = [(keys[s, e], _id(p)) for s, e, p in zip(frame.lea, frame.estab, frame.pupil, strict=True)]
    labels = sorted(set(s for s, _ in index), key=lambda s: sha256(
        b"R83|"+panel.encode()+b"|school|"+str(s).encode()).hexdigest())
    tags = [t for t, n in zip(TAGS, spec["schools"], strict=True) for _ in range(n)]
    folds = dict(zip(labels, tags, strict=True))
    rows = []
    for i, (s, p) in enumerate(index):
        _check((folds[s] in STAGES[stage]) == selected[i], "independent partition")
        if not selected[i]:
            continue
        if panel == "tutorial":
            x, v = float(frame.standlrt.iat[i]), float(frame.normexam.iat[i])
            _check(isfinite(v), "missing normalized examination")
            y = int(not v < 0)
        else:
            x, grade = float(frame.gcse_tot.iat[i]), frame.a_point.iat[i]
            _check(grade in ("F", "E", "D", "C", "B", "A"), "invalid grade")
            y = int(grade in ("A", "B", "C"))
        _check(isfinite(x), "missing entry score")
        uid = sha256(("R83|%s|person|%d|%d" % (panel, s, p)).encode()).hexdigest()
        rows.append([s, uid, folds[s], x, y])
    return index, sorted(rows)


def _project(folder, panel, stage):
    _check(stage in STAGES, "stage")
    raw = _load(folder, panel)
    index = _index(raw, panel)
    plan = _population(index, panel)
    chosen = tuple(plan[s] in STAGES[stage] for s, _ in index)
    entries = _select(index, plan, stage, panel, lambda i: _source_pair(raw, i, panel))
    other_index, replayed = _second(raw, panel, stage, chosen)
    _check(index == other_index and entries == replayed, "dual reader disagreement")
    return index, plan, entries


def inspect(folder, panel="tutorial"):
    """Metadata-only stage. Neither x nor y is decoded by either path."""
    index, plan, rows_ = _project(folder, panel, "metadata")
    _check(not rows_, "metadata opened a score")
    size = Counter(s for s, _ in index)
    result = {}
    for tag in TAGS:
        cells = [size[s] for s in size if plan[s] == tag]
        result[tag] = dict(schools=len(cells), people=sum(cells), singletons=cells.count(1))
    return result


def rows(folder, stage, panel="tutorial"):
    """Open ONLY the commissioned stage. dev contains fit and cal schools."""
    _check(stage in ("dev", "fit", "cal", "test"), "unavailable stage")
    return _project(folder, panel, stage)[2]


def build(folder, dest, stage, panel="tutorial"):
    """R54-compatible private packet. dest must be new."""
    _check(stage in ("dev", "test"), "packet stage")
    values = rows(folder, stage, panel)
    counts = dict(scored=len(values), forecasts=len(values), schools=len({r[0] for r in values}))
    for tag in STAGES[stage]:
        subset = [r[0] for r in values if r[2] == tag]
        counts[tag] = dict(scored=len(subset), schools=len(set(subset)))
    source = sha256(("R83|"+ARCHIVE+"|"+panel+"|"+SPEC[panel]["rda"]).encode("ascii")).hexdigest()
    return packet(dest, stage, source, values, counts)


def visible(records, when="enrolled"):
    """Clock controls on an intact cohort. Labels are never dereferenced.

    before: historical x only, since the destination school may be unknown.
    enrolled: add the leave-self-out count and mean at a roster snapshot.
    peers_only: mask own evidence, keeping the exact same peer census.
    No destination or person fields are accessed in the before branch.
    """
    _check(when in ("before", "enrolled", "peers_only"), "clock")
    if when == "before":
        out = []
        for row in records:
            x = row[3]
            _check(type(x) in (int, float) and isfinite(x), "invalid entry evidence")
            out.append([x, 0, None])
        return out
    seen, part, amounts = set(), {}, defaultdict(list)
    for row in records:
        s, person, fold, x = row[:4]
        _check(type(s) is int and s > 0 and fold in TAGS and
               isinstance(person, str) and bool(person) and person not in seen and
               part.setdefault(s, fold) == fold and type(x) in (int, float) and isfinite(x),
               "invalid snapshot")
        seen.add(person)
        amounts[s].append(x.as_integer_ratio())
    # Exact sums in binary units remove any trace of the focal score in
    # a peers-only snapshot, including the last bit of a rounding error.
    totals = {}
    for s, values in amounts.items():
        den = max(q for _, q in values)
        totals[s] = sum(p*(den//q) for p, q in values), den
    out = []
    for row in records:
        s, _, _, x = row[:4]
        n = len(amounts[s])-1
        num, den = totals[s]
        p, q = x.as_integer_ratio()
        out.append([None if when == "peers_only" else x, n,
                    (num-p*(den//q))/(n*den) if n else None])
    return out
