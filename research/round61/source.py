"""Local extraction and deterministic whole-school partition. No row export."""
from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path

from research.round54.source import packet

FILES = {
    "M": ("data.pisaMath.rda","5d6b61747f54a11a9bb6d6063567338c814ea4826b15ceedd4cc1d2cfa24c3ca"),
    "R": ("data.pisaRead.rda","1d9d10d14f70049e59f89c4a8c02ab5f89254dd02ec05f720a4a56d71c4bc188"),
    "J": ("jsp728.RData","1694ff187a43d5cfdff1ffcc2c8cbdacf3ae0424240084cbf9b90f2e1333828b")
}


def assign(schools,panel):
    schools = sorted(set(schools),key=lambda s:sha256(f"R61|{panel}|{s}".encode()).digest())
    n = len(schools)
    return {s:("fit" if i<35*n//100 else "first" if i<n//2 else
               "recover" if i<65*n//100 else "test") for i,s in enumerate(schools)}


def rows(folder,stage):
    import rdata
    if stage not in ("dev","test"):
        raise ValueError("stage")
    tables,plans = {},{}
    for subject,(name,signature) in FILES.items():
        p = Path(folder)/name
        if sha256(p.read_bytes()).hexdigest()!=signature:
            raise ValueError(name)
        obj = rdata.read_rda(p)[p.stem]
        if subject=="J":
            cols = ["mathAge8","mathAge11"]
            frame = obj
            groups = ["J8","J11"]
            people = list(range(1,len(frame)+1))
            schools = list(map(int,frame["school"]))
        else:
            frame = obj["data"]
            cols = list(map(str,obj["item"]["item"]))
            groups = [x.partition("Q")[0] for x in cols]
            people = list(map(int,frame["idstud"]))
            schools = list(map(int,frame["idschool"]))
        if len(people)!=len(set(people)):
            raise ValueError("duplicate key")
        tables[subject] = frame,cols,groups,people,schools
    mids = set(tables["M"][3])
    if len(mids.intersection(tables["R"][3]))!=99:
        raise ValueError("unexpected overlap")
    ps = [s for k in ("M","R") for i,s in zip(*tables[k][3:],strict=True)
          if k=="M" or i not in mids]
    plans["M"] = plans["R"] = assign(ps,"P")
    plans["J"] = assign(tables["J"][4],"J")
    data = []
    for k,(frame,cols,groups,people,schools) in tables.items():
        for j,(i,s) in enumerate(zip(people,schools,strict=True)):
            if k=="R" and i in mids:
                continue
            tag = plans[k][s]
            if (stage=="test")!=(tag=="test"):
                continue
            key = sha256(f"seat61|{k}|{i}".encode()).hexdigest()
            values = [float(frame[col].iloc[j]) for col in cols]
            if not all(isfinite(v) for v in values):
                raise ValueError("nonfinite score")
            data.append([k,s,key,tag,values,groups])
    return data


def build(folder,dest,stage):
    data = rows(folder,stage)
    counts = dict(scored=len(data),forecasts=sum(len(x[4])-1 for x in data),
                  subjects=dict(Counter(x[0] for x in data)))
    return packet(dest,stage,sha256("".join(v for k,v in FILES.values()).encode()).hexdigest(),data,counts)
