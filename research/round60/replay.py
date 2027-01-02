"""Independent R60 reader of the fixed 134-byte projection from stream.ps1.

Only the archive projection is shared with the primary parser. No original
case key is returned. The order hash is a linkage key, not anonymization.
"""
from hashlib import sha256
from math import isfinite
import re
from struct import Struct


_ROW = Struct("8s" + "4s"*9 + "2s"*9 + "8s"*9)
_NUMBER = re.compile(rb"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")


def _origin(first, second):
    for raw in (first, second):
        if raw.isdigit() and 0 < int(raw) < 9000:
            return raw
    return None


def _score(raw):
    token = raw.strip()
    if not _NUMBER.fullmatch(token):
        raise ValueError("invalid selected MSCALK5 encoding")
    value = float(token) if b"." in token else int(token)/10000
    if not isfinite(value) or not 0 <= value <= 206:
        raise ValueError("selected MSCALK5 outside range")
    return value


def parse(lines, stage):
    """Read byte records once, preserve file order and retain one-wave contexts."""
    if stage not in ("dev","test"):
        raise ValueError("unknown partition")
    seen, output = set(), []
    for line in lines:
        if not isinstance(line,bytes) or len(line) != _ROW.size:
            raise ValueError("expected a 134-byte projected child record")
        child = line[:8]
        if not child.strip() or child in seen:
            raise ValueError("empty or repeated CHILDID")
        seen.add(child)
        school = _origin(line[8:12], line[12:16])
        if school is None:
            continue
        fold = sha256(b"R60|"+school).digest()[0] % 5
        if (stage == "test") != (fold >= 3):
            continue
        # Defer unpacking and decoding any score until the stage check.
        fields = _ROW.unpack(line)
        triples = zip(fields[1:10],fields[10:19],fields[19:28],strict=True)
        history = [[i,_score(score)] for i,(s,flag,score) in enumerate(triples,1)
                   if s == school and flag.strip() == b"1"]
        if history:
            key = sha256(b"order60|"+child).hexdigest()
            output.append([int(school),key,history])
    return output
