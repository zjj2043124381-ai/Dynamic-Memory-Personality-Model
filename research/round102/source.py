"""Fife study, double group holdout. No raw materials are released."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import lzma
from math import isfinite
from pathlib import Path
from statistics import fmean
import struct
import tarfile

from research.round54.source import packet
from research.round83.source import FILE, ARCHIVE, DESCRIPTION

MEMBERS = {"DESCRIPTION": DESCRIPTION,
           "man/xc.Rd": "f7853ad25087eed7a83939e25be4d61c1e99504a27a73c67b45bc941c992c0b1",
           "data/xc.rda": "e7bbacbd5520320739f6e306707d3d530dbac3a8947063bb8aaac230501c6879"}
XDR = "49f01da9fb4773011a27f4d2e50326c3beded9bbfc7bda57f54f5057a9572d03"
REGISTRY = "d93ff2d820cb46251f10d37378043477a89ce7b839816dd2d1fa655076deb067"
SIZES = {"fit": (724, 8, 31), "cal": (339, 3, 31), "test": (1349, 8, 86)}
FIELDS = {"vrq": (45, 14), "attain": (27533, 14), "pid": (55021, 781),
          "sid": (111678, 781), "pupil": (235609, 781)}
N = 3435


def require(ok):
    if not ok:
        raise ValueError("unverified Fife projection")


def _load(folder):
    contents = (Path(folder)/FILE).read_bytes()
    require(sha256(contents).hexdigest() == ARCHIVE)
    with tarfile.open(mode="r:gz", fileobj=BytesIO(contents)) as archive:
        for name, digest in MEMBERS.items():
            rows = [f for f in archive if f.name == "R2MLwiN/"+name and f.isfile()]
            require(len(rows) == 1)
            value = archive.extractfile(rows[0]).read()
            require(sha256(value).hexdigest() == digest)
            if name.endswith(".rda"):
                raw = lzma.decompress(value)
    require(sha256(raw).hexdigest() == XDR)
    for off, kind in FIELDS.values():
        require(struct.unpack_from(">II", raw, off) == (kind, N))
    return raw


def value(raw, name, index):
    off, kind = FIELDS[name]
    fmt = ">d" if kind == 14 else ">i"
    return struct.unpack_from(fmt, raw, off+8+index*struct.calcsize(fmt))[0]


def plan(index):
    """A primary institution belongs to its latest destination split."""
    schools = sorted(set(s for s, _, _ in index),
                     key=lambda s: sha256(f"R102|xc|school|{s}".encode()).digest())
    require(len(schools) == 19)
    levels = {s: int(i >= 8)+int(i >= 11) for i, s in enumerate(schools)}
    rank = {}
    for s, p, _ in index:
        rank[p] = max(levels[s], rank.get(p, -1))
    return [("fit", "cal", "test")[levels[s]] if rank[p] == levels[s] else "drop"
            for s, p, _ in index]


def _token(s, p, person):
    return sha256(f"R102|member|{s}|{p}|{person}".encode("ascii")).hexdigest()


def _check_rows(index, groups):
    require(len(index) == N and len(set((p, i) for _, p, i in index)) == N)
    require(sha256("".join(f"{s}|{p}|{i}\n" for s, p, i in index).encode()).hexdigest() == REGISTRY)
    links = [{}, {}]
    for stage, size in SIZES.items():
        ids = [row for row, g in zip(index, groups, strict=True) if g == stage]
        require((len(ids), len(set(x[0] for x in ids)), len(set(x[1] for x in ids))) == size)
        for row in ids:
            for axis in range(2):
                require(links[axis].setdefault(row[axis], stage) == stage)
    require(groups.count("drop") == 1023)


def _obscure(raw, keep):
    if len(keep) != N:
        raise ValueError("wrong population")
    copy = bytearray(raw)
    for name in ("vrq", "attain"):
        start = FIELDS[name][0]+8
        for i, ok in enumerate(keep):
            if not ok:
                struct.pack_into(">d", copy, start+8*i, 0.)
    return copy


def _second(raw, keep, stage):
    import rdata
    table = rdata.read_rda(BytesIO(_obscure(raw, keep)))["xc"]
    require(list(table.columns) == "vrq attain pid sex sc sid fed choice med cons pupil".split())
    for name, count in (("sid", 19), ("pid", 148), ("pupil", 72)):
        require(list(table[name].cat.categories) == [str(i) for i in range(1, count+1)])
    labels = sorted(range(1, 20),
                    key=lambda i: sha256(b"R102|xc|school|"+str(i).encode("ascii")).hexdigest())
    sec = dict(zip(labels, ["fit"]*8+["cal"]*3+["test"]*8, strict=True))
    table["split"] = [sec[int(x)] for x in table.sid]
    p = table["pid"].astype(int)
    plan2 = {}
    for tag in ["fit", "cal", "test"]:
        for key in set(p[table["split"] == tag]):
            plan2[int(key)] = tag
    other = []
    for i, (s, f, j, tag, x, y) in enumerate(
            table[["sid", "pid", "pupil", "split", "vrq", "attain"]].itertuples(index=False, name=None)):
        take = tag == plan2[int(f)] and ((tag == "test") == (stage == "test"))
        require(take == keep[i])
        if take:
            other.append([int(s), int(f), _token(int(s), int(f), int(j)), tag, float(x), float(y)])
        else:
            require(x == y == 0.)
    return sorted(other)


def records(folder, stage):
    require(stage in ("dev", "test"))
    raw = _load(folder)
    index = [tuple(value(raw, k, i) for k in ("sid", "pid", "pupil")) for i in range(N)]
    groups = plan(index)
    _check_rows(index, groups)
    keep = [g in (("fit", "cal") if stage == "dev" else ("test",)) for g in groups]
    entries = []
    for i, (s, p, j) in enumerate(index):
        if keep[i]:
            x, y = value(raw, "vrq", i), value(raw, "attain", i)
            require(isfinite(x) and isfinite(y))
            entries.append([s, p, _token(s, p, j), groups[i], x, y])
    require(sorted(entries) == _second(raw, keep, stage))
    return sorted(entries)


def build(folder, dest, stage, threshold=None):
    require(stage in ("dev", "test"))
    require((stage == "dev") == (threshold is None))
    rows = records(folder, stage)
    if stage == "dev":
        threshold = fmean(r[-1] for r in rows if r[3] == "fit")
    require(type(threshold) is float and isfinite(threshold))
    output = [[*row[:-1], int(row[-1] > threshold)] for row in rows]
    checks = Counter(r[3] for r in rows)
    stats = dict(scored=len(rows), schools=len({r[0] for r in rows}), feeders=len({r[1] for r in rows}),
                 groups=dict(checks))
    source = sha256(("R102|"+XDR+threshold.hex()).encode("ascii")).hexdigest()
    return packet(dest, stage, source, output, stats), threshold
