"""Process only the selected participants. Do not release either packet."""
import csv
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from research.round54.source import packet

CT = "161e598a609ecdf829938f8453c15da445ca0c65558367e95ac9f412929b9e55"


def clock(s):
    d = datetime.strptime(s, "%Y-%m-%d %H:%M:%S.%f")
    return (d.toordinal()*86400 + d.hour*3600 + d.minute*60 + d.second)*1000000+d.microsecond


def build(path, dest, stage):
    path = Path(path)
    if stage not in ("test", "dev") or sha256(path.read_bytes()).hexdigest() != CT:
        raise ValueError("unexpected sample")
    groups = defaultdict(list)
    seen = set()
    with path.open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            person = r["Anon Student Id"].encode()
            h = sha256(b"R62|"+person).digest()
            part = h[0] % 5
            if (stage=="test") != (part>=3):
                continue
            tag = ("fit","fit",("first","recover")[h[1]%2],"A","B")[part]
            key = sha256(b"seat62|"+person).hexdigest()
            seq = int(r["Row"])
            start = clock(r["First Transaction Time"])
            end = clock(r["Step End Time"])
            value = int(r["Correct First Attempt"])
            if seq in seen or value not in (0,1) or not r["KC(Default)"] or end<start:
                raise ValueError("ambiguous outcome, timestamp or row")
            seen.add(seq)
            groups[tag,key].append([start,seq,end,r["KC(Default)"],r["Problem Name"],value])
    rows = [[t,k,sorted(v)] for (t,k),v in sorted(groups.items()) if len(v)>1]
    counts = dict(people=len(groups), scored=len(rows), events=len(seen),
                  forecasts=sum(len(x)-1 for t,k,x in rows))
    return packet(dest, stage, CT, rows, counts)
