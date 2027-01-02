"""A second parser and independent event-access audit."""
import csv
from collections import defaultdict
from datetime import datetime
from hashlib import sha256

from dmpm import keyed_repair as engine


def extract(path,stage):
    result = defaultdict(list)
    origin = datetime(1,1,1)
    def time(s):
        delta = datetime.fromisoformat(s)-origin
        return ((delta.days+1)*86400+delta.seconds)*1000000+delta.microseconds
    with open(path,encoding="utf-8",newline="") as f:
        reader = csv.reader(f)
        cols = next(reader)
        for row in reader:
            def get(col):
                return row[cols.index(col)]
            who = get("Anon Student Id")
            h = sha256(("R62|"+who).encode()).hexdigest()
            fold = ["fit","fit",["first","recover"][int(h[2:4],16)%2],"A","B"][int(h[:2],16)%5]
            if (fold in ("A","B"))!=(stage=="test"):
                continue
            k = sha256(("seat62|"+who).encode()).hexdigest()
            result[fold,k].append([time(get("First Transaction Time")),int(get("Row")),
                time(get("Step End Time")),get("KC(Default)"),get("Problem Name"),
                {"0":0,"1":1}[get("Correct First Attempt")]])
    return [[f,k,sorted(v)] for (f,k),v in sorted(result.items()) if len(v)>=2]


def check(rows,report):
    seen = set()
    n = hits = long = conflict = pending = 0
    for _,user,seq in rows:
        if user in seen:
            raise ValueError("duplicate participant")
        seen.add(user)
        for current,q in zip(seq[1:],engine.queries(seq),strict=True):
            before = sorted((r for r in seq if r[2]<current[0]),key=lambda r:(r[0],r[1]))
            if tuple(before)!=q.history or q.key!=current[3]:
                raise ValueError("temporal access mismatch")
            n += 1
            pending += q.pending>0
            found = next((i for i,r in enumerate(reversed(before)) if r[3]==current[3]),None)
            if found:
                hits += 1
                long += found>=5
                conflict += before[-1][5]!=before[-1-found][5]
    aba = report["aba"]
    if (n,hits,long,conflict)!=(report["primary"]["counts"]["forecasts"],
            aba["aba"]["events"],aba["long"]["events"],aba["conflict"]["events"]):
        raise ValueError("wrong retrieval counts")
    return dict(forecasts=n,aba=hits,long=long,conflict=conflict,pending=pending)
