"""Static R60 audit of NCES fixed-width metadata and the shared projection.

No archive, PowerShell process or participant data are needed. The two readers
share the projection, so their agreement alone cannot detect shifted columns.
"""
from hashlib import sha256
from pathlib import Path
import re


_SPS = "f4cfa044bd57e6177ffc2d51c660c3dca64294228a22cebe4e01b44703d106ea"
_STREAM = "d37f3ae4c3e0041108180315afeb052f03c6a961929cc6833e50b61e35c3009b"
_GROUPS = (
    (("CHILDID",), 8, "A"),
    (tuple(f"S{i}_ID" for i in range(1, 10)), 4, "A"),
    (tuple(f"X{i}MTHFLG" for i in range(1, 10)), 2, None),
    (tuple(f"X{i}MSCALK5" for i in range(1, 10)), 8, "4"),
)


def _check(metadata, script):
    # Only fixed-width declarations in record 1 count. Subsequent records
    # and dictionary labels must not repair a missing or duplicated field.
    header = re.search(
        rb"(?mi)^FILE HANDLE FHAND /NAME='[^'\r\n]*childk5p\.dat' /LRECL=5009\.\r?\n"
        rb"DATA LIST FILE=FHAND FIXED RECORDS = 27 TABLE\r?\n/1\r?\n", metadata)
    end = re.search(rb"(?m)^/2\r?$", metadata)
    if not header or not end or header.end() >= end.start():
        raise ValueError("unrecognized NCES fixed-record layout")
    first = metadata[header.end():end.start()].decode("ascii").upper()
    expected = {name for names, _, _ in _GROUPS for name in names}
    found = {}
    for line in first.splitlines():
        parts = line.split()
        if not parts or parts[0] not in expected:
            continue
        name = parts[0]
        field = re.fullmatch(r"(\d+)-(\d+)(?:\s+\((\w+)\))?", " ".join(parts[1:]))
        if not field or name in found:
            raise ValueError(f"invalid or duplicate declaration for {name}")
        found[name] = (int(field[1]), int(field[2]), field[3])
    if found.keys() != expected:
        raise ValueError("incomplete first record")

    script = script.replace("\r\n", "\n")
    lines = [line.strip() for line in script.splitlines()]
    outputs = [line for line in lines if "[Console]::WriteLine(" in line]
    if len(outputs) != 1 or not outputs[0].endswith(")"):
        raise ValueError("expected a single projection")
    chunks = outputs[0].removeprefix("[Console]::WriteLine(")[:-1].split("+")
    spans = []
    for chunk, (names, width, fmt) in zip(chunks, _GROUPS, strict=True):
        match = re.fullmatch(r"\$line\.Substring\((\d+),(\d+)\)", chunk)
        if not match or int(match[2]) != len(names)*width:
            raise ValueError("unexpected projection width or expression")
        offset, size = map(int, match.groups())
        for i, name in enumerate(names):
            start = offset + i*width + 1
            if (start, start+width-1, fmt) != found[name]:
                raise ValueError(f"projection mismatch for {name}")
        spans.append([offset, size])
    # Bound the entire reviewed extraction script, including the ASCII reader,
    # 0 mod 27 selection, row count, archive check and absence of other output.
    if sha256(script.encode("utf-8")).hexdigest() != _STREAM:
        raise ValueError("stream.ps1 changed, review control flow and projection")
    return dict(fields=len(found), zero_based_offset_length=spans,
                projected_bytes=sum(size for _, size in spans), record=1,
                records_per_child=27, lrecl=5009, stream_lf_sha256=_STREAM)


def verify(path):
    """Verify the pinned public SPS and checked-in projection without executing it."""
    metadata = Path(path).read_bytes()
    if sha256(metadata).hexdigest() != _SPS:
        raise ValueError("NCES metadata digest mismatch")
    script = Path(__file__).with_name("stream.ps1").read_text(encoding="utf-8")
    return dict(sps_sha256=_SPS, **_check(metadata, script))
