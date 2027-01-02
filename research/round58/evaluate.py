"""Participant-level competition with intact college-team resampling."""
from collections import Counter, defaultdict
from math import fsum
from statistics import fmean

from dmpm import recoverable as m
from research.round49.risk import assess
from research.round54.evaluate import summaries


def audit(path):
    balance = peak = reserve = 0.
    for j,x in enumerate(path):
        if j < 2 and (x.fee or x.p!=x.base):
            raise ValueError("cold charge or movement")
        bound = max(balance+(x.p-y)**2-(x.base-y)**2+x.fee for y in (0,1))
        balance += x.raw+x.fee-(x.base-x.y)**2
        if max(abs(balance-x.balance),abs(bound-x.reserve))>1e-12:
            raise ValueError("path not reconciled")
        if balance > bound+1e-12 or bound > m.LIMIT+1e-12:
            raise ValueError("prefix overrun")
        peak, reserve = max(peak,balance),max(reserve,bound)
    return peak,reserve


def compare(candidate, ref, teams):
    delta = [x-y for x,y in zip(candidate,ref,strict=True)]
    by = defaultdict(list)
    for k,d in zip(teams,delta,strict=True):
        by[k].append(d)
    total = fsum(delta)
    return dict(gap=fmean(delta), harmed=sum(d>m.EPS for d in delta),
                helped=sum(d< -m.EPS for d in delta), paired=summaries(delta),
                equal_team=fmean(fmean(v) for v in by.values()),
                worst_deletion=max((total-fsum(v))/(len(delta)-len(v)) for v in by.values()))


def panel(data, passes, seed=None):
    keys = m.ARMS+m.CONTROLS
    teams = [r[0] for r in data]
    raw = {k:[r[1][k] for r in data] for k in keys}
    paid = {k:[r[2][k] for r in data] for k in keys}
    counts = sum((r[3] for r in data),Counter())
    stats = {k:dict(raw=summaries(raw[k]),charged=summaries(paid[k]),
                    vs_base=compare(paid[k],paid["base"],teams),
                    adaptive_minus=compare(paid["adaptive"],paid[k],teams)) for k in keys}
    ok = (counts["up"]>0 and counts["down"]>0 and counts["reached"]>=.05*len(data))
    out = dict(people=len(data), teams=len(set(teams)), counts=dict(counts), coverage=ok,
               peaks=summaries([r[4] for r in data]), max_reserve=max(r[5] for r in data),
               arms=stats)
    if seed is None:
        return out
    ref = m.ARMS[1:]
    targets = [("adaptive",k) for k in ref]
    bounds = assess({k:paid[k] for k in m.ARMS},teams,["AB"[i%2] for i in teams],
                    targets,draws=2000,seed=seed)
    checks = {}
    for k in ref:
        b = bounds["adaptive-"+k]
        pred = (fmean(raw["adaptive"])<fmean(raw[k]) and b["mean"]["upper"]<0
                and b["tail"]["upper"]<=.001 and b["paired"]["upper"]<=.01
                and b["incidence"]["upper"]<.5 and max(paid["adaptive"])<=max(paid[k])
                and max(b["bank_means"].values())<0 and stats[k]["adaptive_minus"]["worst_deletion"]<0)
        checks[k] = dict(bounds=b,prediction=bool(pred),process=passes[k],
                         joint=bool(ok and pred and passes[k]))
    return dict(out, seed=seed, gates=checks)


def results(rows, model, passes):
    menu,cache = m.compile_menu(model["table"]),{}
    groups = defaultdict(list)
    for team,seq in rows:
        paths = {k:list(m.corrections(seq,model,k,cache,menu))
                 for k in ("adaptive",)+m.CONTROLS}
        baseline = {k:[(p-y)**2 for p,(_,y) in zip(m.static(seq,model,k,cache),seq[1:],strict=True)]
                    for k in m.ARMS[1:]}
        oracle = paths["adaptive"]
        if any((v.base-v.y)**2!=b for v,b in zip(oracle,baseline["base"],strict=True)):
            raise ValueError("wrong protected anchor")
        for path in paths.values():
            audit(path)
        for title,cut in (("all",None),("first_eight",8)):
            head = oracle[:cut]
            raw = {k:fmean(v[:cut]) for k,v in baseline.items()}
            paid = raw.copy()
            for k,v in paths.items():
                raw[k] = fmean(x.raw for x in v[:cut])
                paid[k] = fmean(x.raw+x.fee for x in v[:cut])
            count = Counter(x.reason for x in head)
            count.update(forecasts=len(head),reached=int(any(x.signed for x in head)),
                         up=sum(x.signed>0 for x in head),down=sum(x.signed<0 for x in head),
                         probes=sum(bool(x.gains) for x in head),
                         probe_only=int(any(x.fee for x in head) and not any(x.signed for x in head)))
            entry = (team,raw,paid,count,*audit(head))
            groups[title].append(entry)
            if title=="all":
                groups["short" if len(seq)<=9 else "long"].append(entry)
    if len(groups["short"])+len(groups["long"])!=len(rows):
        raise ValueError("incomplete strata")
    data = {name:panel(group,passes,{"all":58001,"short":58002}.get(name))
            for name,group in groups.items()}
    return dict(status="PARTIAL",release="BLOCKED",
                panels=data, gap="adaptive_minus is adaptive - named arm. Lower is better."), {
                k:[r[1][k] for r in groups["all"]] for k in m.ARMS}
