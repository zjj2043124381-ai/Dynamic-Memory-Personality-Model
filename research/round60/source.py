"""Private NCES input. Decoding follows partitioning."""
from hashlib import sha256
from pathlib import Path
import subprocess

from research.round54.source import packet
from . import layout, replay

ARCHIVE = "5ea3967415752fa6c94a5faae5961608b6de117435c3aa6114a319d277a5ddc6"
LAYOUT = "f4cfa044bd57e6177ffc2d51c660c3dca64294228a22cebe4e01b44703d106ea"


def split(s):
    return ("fit","fit","cal","test","test")[sha256(f"R60|{s:04}".encode()).digest()[0]%5]


def parse(lines,stage):
    if stage not in ("dev","test"):
        raise ValueError("partition")
    rows,seen = [],set()
    for line in lines:
        key = line[:8]
        if len(line)!=134 or not key.strip() or key in seen:
            raise ValueError("bad child row")
        seen.add(key)
        schools = [line[j:j+4] for j in range(8,44,4)]
        school = next((a for a in schools[:2] if a.isdigit() and 0<int(a)<9000),None)
        if not school or (split(int(school))=="test")!=(stage=="test"):
            continue
        seq = []
        for i,a in enumerate(schools):
            if a==school and line[44+2*i:46+2*i].strip()==b"1":
                token = line[62+8*i:70+8*i].strip()
                z = float(token) if b"." in token else int(token)/10000
                if not 0<=z<=206:
                    raise ValueError("math scale")
                seq.append([i+1,z])
        if seq:
            rows.append([int(school),sha256(b"order60|"+key).hexdigest(),seq])
    return rows


def project(folder):
    layout.verify(Path(folder)/"layout.sps")
    path = Path(folder)/"ChildK5p.zip"
    for filename,expected in [(path,ARCHIVE),(path.with_name("layout.sps"),LAYOUT)]:
        with filename.open("rb") as f:
            digest = sha256()
            for block in iter(lambda:f.read(1<<20),b""):
                digest.update(block)
            if digest.hexdigest()!=expected:
                raise ValueError("input mismatch")
    cmd = ["pwsh","-NoProfile","-NonInteractive","-File",str(Path(__file__).with_name("stream.ps1")),str(path)]
    lines = subprocess.run(cmd,check=True,capture_output=True).stdout.splitlines()
    if len(lines)!=18174:
        raise ValueError("NCES record count")
    return lines


def build(lines,dest,stage):
    data = parse(lines,stage)
    if data!=replay.parse(lines,stage):
        raise ValueError("parser disagreement")
    counts = {}
    for tag in (("test",) if stage=="test" else ("fit","cal")):
        rows = [(s,seq) for s,_,seq in data if split(s)==tag]
        scored = [(s,x) for s,x in rows if len(x)>1]
        counts[tag] = dict(schools=len({s for s,x in scored}),scored=len(scored),
                           singletons=len(rows)-len(scored),forecasts=sum(len(x)-1 for s,x in scored))
    counts["scored"] = sum(d["scored"] for d in counts.values())
    return packet(dest,stage,ARCHIVE,data,counts)
