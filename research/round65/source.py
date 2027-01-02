"""Country pinning, row and column projections. Never export response tables."""
from hashlib import sha256
from pathlib import Path

from research.round54.source import packet
from research.round63 import source as ita
from research.round63.replay import _keys, _id
from research.round64.replay import followup

PINS = {
    "GEO":(268,4491,156,79,"0049d0e3f77c1963a84aa5cc424275a79aaff007d14d7ce5ee5a7dd5ed524ced"),
    "KOR":(410,4507,156,78,"b55c3242aaf6b4a3d4a78a112c8e6db7ee837f909459ab02d66dc1c407c5f5ad")
}


def _project(table,country,keys):
    """Separate column traversal with workbook keys from R63's second reader."""
    n = len(table)
    output = [[[],[]] for _ in range(n)]
    for j,(a,b,answer) in enumerate(keys):
        for which,name in enumerate((a,b)):
            for i,v in enumerate(table[name]):
                if v in (1,2,3,4):
                    output[i][which].append([j,int(v==answer)])
    rows = []
    for i,(s,k) in enumerate(zip(table["IDSCHOOL"],table["IDSTUD"],strict=True)):
        key = sha256(("R65|"+country+"|"+str(_id(k))).encode()).hexdigest()
        if output[i][1]:
            rows.append([_id(s),key,"test",*output[i]])
    return sorted(rows)


def records(folder,country):
    import openpyxl
    import numpy as np
    import rdata

    if country not in PINS:
        raise ValueError("registered country required")
    code,n,schools,zones,pin = PINS[country]
    p = Path(folder)/("asa"+country.lower()+"m8l.rdata")
    if sha256(p.read_bytes()).hexdigest()!=pin:
        raise ValueError("source mismatch")
    frame = rdata.read_rda(p)[p.stem]
    if len(frame)!=n or not frame.columns.is_unique:
        raise ValueError("invalid source shape")
    names = ["IDCNTRY","IDSCHOOL","IDSTUD","JKZONE","JKREP","TOTWGT"]
    control = frame[names].to_numpy(dtype=float)
    cols,labels,items = ita.catalog(folder)
    prior,new = [frame[q].to_numpy(dtype=float) for q in cols]
    def decode(values):
        return [[j,int(v==labels[j])] for j,v in enumerate(values) if v in (1,2,3,4)]

    roster,rows = [],[]
    for q,a,b in zip(control,prior,new,strict=True):
        if not np.isfinite(q).all() or not np.equal(q[:-1],np.trunc(q[:-1])).all():
            raise ValueError("missing, fractional or nonfinite control")
        iso,s,who,z,u = map(int,q[:-1])
        if iso!=code or min(s,who,z)<=0 or u not in (0,1) or q[-1]<=0:
            raise ValueError("invalid design ID")
        name = sha256(f"R65|{country}|{who}".encode()).hexdigest()
        roster.append([s,name,z,u,float(q[-1])])
        target = decode(b)
        if target:
            rows.append([s,name,"test",decode(a),target])
    if (len({r[0] for r in roster})!=schools or len({r[1] for r in roster})!=n
            or len({r[2] for r in roster})!=zones or len({tuple(r[2:4]) for r in roster})!=2*zones):
        raise ValueError("missing sampling support")
    wb = openpyxl.load_workbook(ita.file(folder,ita.ITEMS),read_only=True,data_only=True)
    try:
        keys = _keys(wb["T23L G4-5"].iter_rows(min_row=2,values_only=True))
    finally:
        wb.close()
    rows.sort()
    if rows!=_project(frame,country,keys):
        raise ValueError("row/column mismatch")
    flags = followup(((v,None,None) for v in vec) for vec in new)
    counts = dict(roster=n,schools=schools,zones=zones,scored=len(rows),
        scored_schools=len({r[0] for r in rows}),cold=sum(not r[3] for r in rows),
        short=sum(len(r[3])<=4 for r in rows),prior=sum(len(r[3]) for r in rows),
        forecasts=sum(len(r[4]) for r in rows),cells=flags["cells"],
        repeated=sum(len({j for j,y in r[3]} & {j for j,y in r[4]}) for r in rows))
    if n-len(rows)!=flags["no_scorable"] or counts["forecasts"]!=flags["cells"]["scorable"]:
        raise ValueError("inconsistent scoring mask")
    return dict(items=items,rows=rows),sorted(roster),counts


def build(folder,dest,country):
    data,roster,counts = records(folder,country)
    src = sha256((PINS[country][-1]+ita.EXPECTED[ita.ITEMS]).encode()).hexdigest()
    return packet(dest,"test",src,data,counts),roster
