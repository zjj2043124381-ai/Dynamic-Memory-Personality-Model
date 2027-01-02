"""Independent ECLS-K K-8 replay from the original split public-use archive.

The first physical record of each 15-record case contains all required
columns. Keep only a bounded decompression buffer and the selected panel.
The main release verifier checks archive hashes independently.
"""
from hashlib import sha256
from math import isfinite
from pathlib import Path
import zlib


# One-based SPSS start positions. School fields are 4 bytes, scores 6.
COLUMNS = ((17, 1092), (21, 1328), (25, 1558), (29, 1788),
           (37, 2002), (45, 2256), (49, 2514))
PARTS = tuple(f"Childk8p.z{i:02}" for i in range(1, 6)) + ("k8.zip",)


def _lines(root):
    dec = zlib.decompressobj(-zlib.MAX_WBITS)
    partial = b""
    for i, name in enumerate(PARTS):
        with (root / name).open("rb") as f:
            if not i and len(f.read(46)) != 46:
                raise ValueError("truncated archive header")
            while not dec.eof:
                src = dec.unconsumed_tail or f.read(65536)
                if not src:
                    break
                parts = (partial + dec.decompress(src, 1048576)).split(b"\n")
                partial = parts.pop()
                if len(partial) > 5311:
                    raise ValueError("invalid physical record length")
                for line in parts:
                    yield line.removesuffix(b"\r")
    if not dec.eof:
        raise ValueError("incomplete deflate stream")
    if partial:
        yield partial.removesuffix(b"\r")


def _score(field):
    token = field.strip()
    if not token:
        return None
    try:
        value = float(token) if b"." in token else int(token)/1000
    except ValueError:
        raise ValueError("invalid math T-score encoding") from None
    if not isfinite(value):
        raise ValueError("non-finite score")
    return value if value > 0 else None


def rows(root, stage):
    """Return school and positive same-school T-score histories in file order."""
    if stage not in ("dev", "test"):
        raise ValueError("expected dev or test")
    result = []
    count = 0
    for count, line in enumerate(_lines(Path(root)), 1):
        if (count-1) % 15:
            continue
        if len(line) < 2519:
            raise ValueError("incomplete first record")
        key = line[:4]
        if not key.isdigit() or not 0 < int(key) < 9990:
            continue
        bucket = sha256(b"R59|" + key).digest()[0] % 5
        if (stage == "dev") != (bucket < 3):
            continue
        waves = []
        for t, (school, score) in enumerate(COLUMNS, 1):
            if line[school-1:school+3] == key:
                value = _score(line[score-1:score+5])
                if value is not None:
                    waves.append([t, value])
        if len(waves) >= 2:
            result.append([int(key), waves])
    if not count or count % 15:
        raise ValueError("expected complete 15-line cases")
    return result
