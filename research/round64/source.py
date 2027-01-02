"""R64. Two held-out countries. Separate survey design and forecasting inputs."""
from hashlib import sha256
from pathlib import Path

from research.round54.source import packet
from research.round63.source import EXPECTED, ITEMS, catalog
from .replay import followup

NATIONS = {
    "JOR": (400, 6172, 224, 115, "f756deb9bb13e25eec7d74f4c898a030539316b06998e10b23d390be23c21631"),
    "SVN": (705, 5015, 149, 75, "2e88269c8c544f4f96256bd10f82b866685c6a21242d2a72de4840e5d0467753"),
}


def extract(folder, country):
    import numpy as np
    import rdata

    if country not in NATIONS:
        raise ValueError("not a registered external panel")
    iso, count, nschool, nz, pin = NATIONS[country]
    f = Path(folder) / f"asa{country.lower()}m8l.rdata"
    if sha256(f.read_bytes()).hexdigest() != pin:
        raise ValueError("country file fingerprint")
    frame = rdata.read_rda(f)[f.stem]
    if len(frame) != count or not frame.columns.is_unique:
        raise ValueError("ambiguous response file")

    def integers(k):
        x = frame[k].to_numpy(dtype=float)
        if not np.isfinite(x).all() or not np.equal(x, np.trunc(x)).all():
            raise ValueError("invalid design code")
        return x.astype(int).tolist()

    nation, schools, ids, zones, reps = map(integers, ("IDCNTRY", "IDSCHOOL", "IDSTUD", "JKZONE", "JKREP"))
    w = frame["TOTWGT"].to_numpy(dtype=float)
    if (set(nation) != {iso} or len(set(schools)) != nschool or len(set(ids)) != count
            or len(set(zones)) != nz or len(set(zip(zones, reps))) != 2*nz
            or set(reps) != {0, 1} or min(zones) < 1 or not np.isfinite(w).all() or min(w) <= 0):
        raise ValueError("country or design support")
    keys = [sha256(f"R64|{country}|{i}".encode()).hexdigest() for i in ids]
    roster = sorted([s,k,z,r,t] for s,k,z,r,t in zip(schools,keys,zones,reps,w.tolist(),strict=True))
    cols, correct, meta = catalog(folder)
    hist, future = [frame[c].to_numpy(dtype=float) for c in cols]
    def valid(x):
        return [[i, int(x[i] == correct[i])] for i in np.flatnonzero(np.isin(x, [1,2,3,4])).tolist()]

    rows = []
    blank = repeats = 0
    for s,k,a,b in zip(schools,keys,hist,future,strict=True):
        old,new = valid(a), valid(b)
        if not new:
            blank += not old
            continue
        rows.append([s,k,"test",old,new])
        repeats += len({j for j,_ in old} & {j for j,_ in new})
    summary = followup(((x,None,None) for x in person) for person in future)
    counts = dict(roster=count, schools=nschool, zones=nz, scored=len(rows),
                  scored_schools=len({r[0] for r in rows}), short=sum(len(r[3]) <= 4 for r in rows),
                  cold=sum(not r[3] for r in rows), neither=blank, repeated_items=repeats,
                  forecasts=sum(len(r[4]) for r in rows), prior=sum(len(r[3]) for r in rows),
                  followup=summary["cells"])
    if (counts["forecasts"] != counts["followup"]["scorable"] or
            len(rows)+summary["no_scorable"] != count):
        raise ValueError("response projection")
    return dict(rows=sorted(rows), items=meta), roster, counts


def build(folder, dest, country):
    data, roster, counts = extract(folder, country)
    digest = sha256((NATIONS[country][-1]+EXPECTED[ITEMS]).encode()).hexdigest()
    return packet(dest,"test",digest,data,counts), roster
