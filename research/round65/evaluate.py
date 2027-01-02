"""R65 primary nine-arm comparison. School clusters are the unit of resampling."""
from statistics import fmean

from research.round49.risk import assess
from research.round54.evaluate import summaries
from research.round59.panels import _contrast
from research.round61.risk import _risk
from research.round64.sampling import jrr
from . import engine as e, fast, feasible, uncertainty

SEEDS = {"GEO":65001,"KOR":65002}
ANCHORS = ("base","logit","window")


def _group(scores,ids):
    if not ids:
        return {"n":0}
    return dict(n=len(ids),loss={k:fmean(v[i] for i in ids) for k,v in scores.items()},
                paired={k:_risk([scores["fast"][i]-v[i] for i in ids])
                        for k,v in scores.items() if k!="fast"})


def _design(roster,rows,scores):
    who = {r[1]:i for i,r in enumerate(rows)}
    if (len(who)!=len(rows) or len({r[1] for r in roster})!=len(roster)
            or set(who)-{r[1] for r in roster}):
        raise ValueError("unaligned survey roster")
    out = {}
    for a in ANCHORS:
        pairs = []
        for school,key,z,u,w in roster:
            i = who.get(key)
            if i is not None and school!=rows[i][0]:
                raise ValueError("school mismatch")
            pairs.append((z,u,w,None if i is None else scores["fast"][i],
                         None if i is None else scores[a][i]))
        item = jrr(pairs,epsilon=1e-14)
        c,h = (item["estimate"][k] for k in ("coverage","harm"))
        item["full_roster_harm_bounds"] = [c*h,c*h+1-c]
        out[a] = item
    return out


def paths(data,model):
    fns = {a:e.scorer(data["items"],model[a],a) for a in e.ARMS}
    ablations = {a:fast.compile_model(data["items"],model["fast"],mode=a)
                 for a in ("item","person","subject")}
    check = fast.compile_model(data["items"],model["fast"],backend="sparse")
    for r in data["rows"]:
        if r[2]!="test" or not r[4]:
            raise ValueError("test input with scored targets required")
        out = {k:list(fn(r)) for k,fn in fns.items()}
        if out["fast"]!=list(fast.forecasts(r,check)):
            raise ValueError("cache changes prediction")
        out.update({k:list(fast.forecasts(r,t)) for k,t in ablations.items()})
        yield r,out


def analyze(code,data,roster,model,passes):
    seed = SEEDS[code]
    if set(passes)!=set(e.ARMS[1:]) or any(type(v) is not bool for v in passes.values()):
        raise ValueError("need all eight cost comparisons")
    rows = data["rows"]
    schools = [r[0] for r in rows]
    scores, early, late = ({k:[] for k in (*e.ARMS,"item","person","subject")} for _ in range(3))
    anchors, evidence = [],[]
    breaches = dict.fromkeys((*ANCHORS,"any"),0)
    for r,ps in paths(data,model):
        ys = [v[1] for v in r[4]]
        losses = {k:[(p-y)**2 for p,y in zip(v,ys,strict=True)] for k,v in ps.items()}
        for k,w in losses.items():
            scores[k].append(fmean(w))
            early[k].append(fmean(w[:8]))
            if len(w)>8:
                late[k].append(fmean(w[8:]))
        path = list(zip(ps["fast"],ps["base"],ps["logit"],ps["window"],ys,strict=True))
        anchors.append(path)
        failed = set()
        for k in ANCHORS:
            gap = 0.
            for a,b in zip(losses["fast"],losses[k],strict=True):
                gap += a-b
                if gap>.008+1e-12:
                    failed.add(k)
                    breaches[k]+=1
                    break
        breaches["any"] += bool(failed)
        for i,(j,y) in enumerate(r[4]):
            evidence.append((r[0],r[1],j,losses["fast"][i],losses["subject"][i]))
    domain = {name:_group(scores,[i for i,r in enumerate(rows) if pred(len(r[3]))])
              for name,pred in (("cold",lambda n:n==0),("short",lambda n:n<=4),
                                ("other",lambda n:n>4))}
    primary = {k:scores[k] for k in e.ARMS}
    arm = {k:summaries(v) for k,v in primary.items()}
    limits = assess(primary,schools,["AB"[s%2] for s in schools],
                    [("fast",k) for k in e.ARMS[1:]],draws=2000,seed=seed)
    short = domain["short"].get("paired",{})
    short_pass = bool(short) and all(short[a]["gap"]<=0 and short[a]["harm_rate"]<=.5
                           and short[a]["paired_cvar05"]<=.01 for a in ("base","logit"))
    gates = {}
    for k in e.ARMS[1:]:
        b = limits["fast-"+k]
        d = _contrast(scores["fast"],scores[k],schools)
        checks = dict(mean=d["gap"]<0,upper=b["mean"]["upper"]<0,tail=b["tail"]["upper"]<=.001,
                      paired=b["paired"]["upper"]<=.01,harm=b["incidence"]["upper"]<.50,
                      maximum=arm["fast"]["maximum"]<=arm[k]["maximum"],
                      deletion=d["worst_deletion"]<0,parity=max(b["bank_means"].values())<0)
        good = all(checks.values())
        gates[k] = dict(contrast=d,bounds=b,tests=checks,process=passes[k],prediction=good,
                        joint=good and passes[k] and short_pass and not breaches["any"])
    details = dict(all=_group(scores,range(len(rows))),
                   early=_group(early,range(len(rows))),late=_group(late,range(len(late["fast"]))))
    return dict(status="PARTIAL",release="BLOCKED",country=code,seed=seed,arms=arm,gates=gates,
                design=_design(roster,rows,primary),subgroups=domain,short_pass=short_pass,
                prefixes=breaches,feasibility=feasible.audit(anchors),projections=details,
                interaction=uncertainty.compare(evidence,seed+10),
                joint=all(g["joint"] for g in gates.values())),primary
