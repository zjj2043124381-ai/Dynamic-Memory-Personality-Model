"""Private TIMSS 2023 Longitudinal read. Publish no microdata or answer keys."""
from collections import Counter
from hashlib import sha256
from pathlib import Path

from research.round54.source import packet

ITEMS = "T23L_ItemInformation_G4-5.xlsx"
EXPECTED = {
    ITEMS:"568954ab5b9155cbf0ee1f63f6cb934c0cb0905d568a17752489abae13b9b067",
    "asaitam8l.rdata":"0b8cc96021250c3953f3b74a1e3f04bf27a8559f2971e7b61f4783d02457509b",
    "asaswem8l.rdata":"a9bbf68307552dc615b560ddea9407a8f58f43df850955c3aab9a623e53aa759",
}


def file(folder,name):
    p = Path(folder)/name
    if sha256(p.read_bytes()).hexdigest()!=EXPECTED[name]:
        raise ValueError("source drift: "+name)
    return p


def catalog(folder):
    import openpyxl
    book = openpyxl.load_workbook(file(folder,ITEMS), read_only=True, data_only=True)
    try:
        items = [r for r in book.active.iter_rows(min_row=2,values_only=True)
                 if (r[16],r[17],r[18],r[20])==(1,"MC",4,"Yes") and r[4] in ("M","S")]
    finally:
        book.close()
    if len(items)!=140 or any(len({r[j] for r in items})!=140 for j in (0,1)):
        raise ValueError("item mapping")
    labels = ["ABCD".index(r[19].strip())+1 for r in items]
    # No identities, questions or answer keys in the modeling catalog.
    meta = []
    for indices in ((4,),(4,10),(4,11),(13,)):
        tokens = [tuple(r[j] for j in indices) for r in items]
        unique = {t:i for i,t in enumerate(dict.fromkeys(tokens))}
        meta.append([unique[t] for t in tokens])
    return [[r[k] for r in items] for k in (0,1)],labels,list(map(list,zip(*meta)))


def split(schools):
    order = sorted(set(schools),key=lambda j:sha256(f"R63|school|ITA|{j}".encode()).digest())
    return {s:"fit" if j<3*len(order)//5 else "first" if j<4*len(order)//5 else "recover"
            for j,s in enumerate(order)}


def extract(folder,stage):
    import rdata
    import numpy as np
    if stage not in ("dev","test"):
        raise ValueError("stage")
    country = "ITA" if stage=="dev" else "SWE"
    name = f"asa{country.lower()}m8l.rdata"
    cols,labels,meta = catalog(folder)
    p = file(folder,name)
    df = rdata.read_rda(p)[p.stem]
    def codes(key):
        x = df[key].to_numpy(dtype=float)
        if not np.isfinite(x).all() or not (x==np.floor(x)).all():
            raise ValueError("noninteger ID")
        return list(map(int,x))
    people,schools = codes("IDSTUD"),codes("IDSCHOOL")
    if len(set(people))!=len(people):
        raise ValueError("pupil repeated")
    parts = split(schools) if stage=="dev" else dict.fromkeys(schools,"test")
    tables = [df[names].to_numpy(dtype=float) for names in cols]
    def sample(x):
        idx = np.flatnonzero(np.isin(x,[1,2,3,4])).tolist()
        return [[i,int(x[i]==labels[i])] for i in idx]
    rows = []
    repeat = history_only = blank = 0
    for j,(s,i) in enumerate(zip(schools,people,strict=True)):
        old,new = (sample(x[j]) for x in tables)
        if not new:
            history_only += bool(old)
            blank += not old
            continue
        repeat += len({x[0] for x in old}&{x[0] for x in new})
        key = sha256(f"R63|{country}|{i}".encode()).hexdigest()
        rows.append([s,key,parts[s],old,new])
    counts = dict(people=len(people),schools=len(parts),scored=len(rows),
                  scored_schools=len({r[0] for r in rows}),repeated_items=repeat,
                  participants=dict(Counter(r[2] for r in rows)),
                  prior=sum(len(r[3]) for r in rows),forecasts=sum(len(r[4]) for r in rows),
                  short=sum(len(r[3])<=4 for r in rows),cold=sum(not r[3] for r in rows),
                  no_target_had_history=history_only,neither=blank)
    return dict(rows=sorted(rows),items=meta),counts,EXPECTED[name]


def build(folder,dest,stage):
    data,counts,signature = extract(folder,stage)
    return packet(dest,stage,sha256((signature+EXPECTED[ITEMS]).encode()).hexdigest(),data,counts)
