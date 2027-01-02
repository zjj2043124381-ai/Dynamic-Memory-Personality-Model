"""NCES K-8 subset. Stage selection precedes score decoding. No raw records on disk."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import zlib

from research.round54.source import packet

PARTS = tuple("Childk8p.z0"+str(i) for i in range(1,6)) + ("k8.zip",)
HASHES = (
    "9cf70c0684b39474f092d7cc0df241af989535eeb7305f0e883abbd79a4f8e92",
    "792866be9375d28f0dbdcb8d258f013355a6f7b435ffb39f1d76d1597cf16441",
    "f769fb1685d893239c3ad96595ede0cf8493f183db0620239dbf5f0eab876c98",
    "334cb3957552350a0a4c23e9bf3a76bcf4a88cfde2051c607a348bd3a570ee7f",
    "02447a794637d997bd5370385f8ad080a6ec97a8fa8b08e100a709b97422d227",
    "f7cd3a0e2700ef43d2b315a448098c61c75b306d4063c2eb2c90f2d2717c026c",
)
SPAN = 74358
FIELDS = tuple(zip((16,20,24,28,36,44,48), (1091,1327,1557,1787,2001,2255,2513)))


def split(school):
    if not 0 < school < 9990:
        raise ValueError("unknown school")
    return ("fit","fit","cal","test","test")[sha256(f"R59|{school:04}".encode()).digest()[0]%5]


def records(root):
    """Decode by fixed byte stride, independently of the line-based reader."""
    dec = zlib.decompressobj(-15)
    rest = b""
    size = crc = 0
    for n,(part,want) in enumerate(zip(PARTS,HASHES,strict=True)):
        path = Path(root)/part
        h = sha256()
        with path.open("rb") as f:
            if not n:
                h.update(f.read(46))
            while block := f.read(262144):
                h.update(block)
                chunk = dec.decompress(block)
                crc = zlib.crc32(chunk,crc)
                size += len(chunk)
                pool = rest + chunk
                stop = len(pool)//SPAN * SPAN
                for pos in range(0,stop,SPAN):
                    if pool[pos+5302:pos+5304] != b"\r\n" or pool[pos+SPAN-2:pos+SPAN] != b"\r\n":
                        raise ValueError("misaligned record")
                    yield pool[pos:pos+2519]
                rest = pool[stop:]
        if h.hexdigest()!=want:
            raise ValueError("archive segment changed")
    if rest or not dec.eof or size!=1591930422 or crc!=991196359:
        raise ValueError("incomplete archive")


def extract(stream,stage):
    if stage not in ("dev","test"):
        raise ValueError("stage")
    seen,schools,counts,data = set(),set(),Counter(),[]
    for row in stream:
        key = row[:8]
        if key in seen or len(row)<2519:
            raise ValueError("duplicate or truncated child")
        seen.add(key)
        sch = key[:4]
        if not sch.isdigit() or not 0<int(sch)<9990:
            continue
        site = int(sch)
        fold = split(site)
        if (fold=="test") != (stage=="test"):
            continue
        seq = []
        for t,(sid,at) in enumerate(FIELDS,1):
            if row[sid:sid+4]!=sch:
                continue
            field = row[at:at+6].strip()
            if not field or field.startswith(b"-"):
                continue
            value = float(field) if b"." in field else int(field)/1000
            if not 0<=value<=100:
                raise ValueError("invalid T")
            if value>0:
                seq.append([t,value])
        counts["n"+str(len(seq))] += 1
        if len(seq)<2:
            continue
        schools.add(site)
        counts["scored"] += 1
        counts["forecasts"] += len(seq)-1
        counts[fold] += 1
        data.append([site,seq])
    counts["schools"] = len(schools)
    return data,dict(counts)


def build(root,dest,stage):
    data,counts = extract(records(root),stage)
    return packet(dest, stage, list(HASHES), data, counts)
