"""Locked R64 scoring. Individuals never leave this process."""
from collections import Counter, defaultdict
from statistics import fmean

from dmpm import transfer_memory as ref
from research.round61 import panels, risk
from research.round63.evaluate import _describe, _groups, _losses, _validate
from . import engine as e, paired, sampling

SEEDS = {"JOR":64001, "SVN":64002}


def _design(roster, rows, paid):
    by_key = {r[1]:(r[0],s) for r,s in zip(rows,paid,strict=True)}
    seen = set()
    for school,key,*_ in roster:
        if key in seen or key in by_key and by_key[key][0]!=school:
            raise ValueError("inconsistent survey roster")
        seen.add(key)
    if set(by_key)-seen:
        raise ValueError("missing design information")
    def contrast(a,b):
        pairs = []
        for _,key,z,u,w in roster:
            r = by_key.get(key,(None,{}))[1]
            pairs.append((z,u,w,r.get(a),r.get(b)))
        x = sampling.jrr(pairs,epsilon=risk.EPS)
        estimate = x["estimate"]
        c,h = estimate["coverage"],estimate["harm"]
        x["full_roster_harm_bounds"] = [c*h,c*h+1-c]
        return x
    return {a+"-"+b:contrast(a,b) for a,b in
            (("adaptive","base"),("first_stop","base"),("adaptive","first_stop"),("adaptive","logit"))}


def _static(data,model):
    rows,_ = _validate(data,model,True)
    raw = {a:e.losses(data,e.subset(model,a),a) for a in ref.STATIC}
    return dict(by_history=_losses(rows,raw),base_minus_logit=risk._risk(
        [a-b for a,b in zip(raw["base"],raw["logit"],strict=True)]))


def _alt(row,model,base,screen):
    steps = list(e.act(row,model,base,screen=screen))
    flips = [2*t.p-t.forecast if t.why=="repair" else t.forecast for t in steps]
    def delta(ps):
        return fmean((p-y)**2+t.fee-(t.p-y)**2
                     for t,p,(_,y) in zip(steps,ps,row[4],strict=True))
    return delta([t.forecast for t in steps]),delta(flips),sum(t.why=="repair" for t in steps)


def _record(row, model, streams, hit, counts, details, alternatives):
    events = row[4]
    b = streams["base"]
    path, repairs = [], []
    steps = list(e.act(row,model,b)) if hit else []
    balances = Counter()
    for i,(_,y) in enumerate(events):
        f,a,l,w = [streams[k][i] for k in ("first_stop","adaptive","logit","window")]
        p = b[i]
        ff,fa = e.FEE*(p!=f),e.FEE*(p!=a)
        if hit:
            step = steps[i]
            if step.forecast!=a or step.fee!=fa:
                raise ValueError("meter and audit disagree")
            counts[step.why] += 1
            if not i and (abs(abs(a-p)-e.FIRST)>1e-14 or not fa):
                raise ValueError("missed or resized initial move")
            if step.why=="repair":
                q = step.quote
                debt = balances["base"]
                if (i+1 not in ref.SLOTS or q.support<20 or q.gain<=0 or q.risk>.45
                        or abs(a-p-q.sign*e.DOSE)>1e-14 or debt<=0
                        or abs(debt-step.debt)>1e-14 or q.worst+debt>ref.RETURN_CAP+1e-12
                        or debt+min((a-z)**2+fa-(p-z)**2 for z in (0,1))>1e-14):
                    raise ValueError("inadmissible return")
                repairs.append((debt,p,a-p,y))
                details["quotes"].append((q,(a-y)**2+fa-(p-y)**2))
                details["index"].append(i+1)
        counts["up"] += int(a>p)
        counts["down"] += int(a<p)
        for k,x,fee in (("base",p,0.),("first_stop",f,ff),("logit",l,0.),("window",w,0.)):
            balances[k] += (a-y)**2+fa-(x-y)**2-fee
            if balances[k] > risk.CAP+risk.TOL:
                counts["breach_"+k] = 1
        if i==0 and balances["base"]>0:
            counts["first_harm"] = 1
            counts["ends_before_slot"] = int(len(events)<3)
        path.append((p,f,l,w,a,y,ff,fa))
    if len(repairs)>1:
        raise ValueError("multiple repairs")
    if hit:
        screened,reverse,n = _alt(row,model,b,True)
        loose,_,m = _alt(row,model,b,False)
        if n!=len(repairs) or n>m:
            raise ValueError("contradictory one-shot counters")
        alternatives["screened"].append(screened)
        alternatives["reversed"].append(reverse)
        alternatives["loose"].append(loose)
        counts["loose_returns"] = m
        counts["skipped_for_reachability"] = int(counts["not_repayable"]>0)
        counts["later_return_after_skip"] = int(n and counts["not_repayable"]>0)
        details["events"].extend(repairs)
    return path


def evaluate(country,data,roster,model,frozen,passes):
    rows,_ = _validate(data,model,False)
    people = ref.roster(rows)
    if len(people)!=len(rows)//4:
        raise ValueError("roster mismatch")
    funcs = {a:e.scorer(data["items"],e.subset(model,a),a) for a in e.ARMS}
    raw = {a:[] for a in e.ARMS}
    records, paths, details, alt = [],[],defaultdict(list),defaultdict(list)
    for r in rows:
        hit = r[1] in people
        ps = {a:list(fn(r,hit)) for a,fn in funcs.items()}
        cnt = Counter(forecasts=len(r[4]),reached=int(hit))
        path = _record(r,model,ps,hit,cnt,details,alt)
        paid = {}
        for key,v in ps.items():
            terms = [(p-y)**2 for p,(_,y) in zip(v,r[4],strict=True)]
            raw[key].append(fmean(terms))
            if key in ("adaptive","first_stop"):
                ix = 7 if key=="adaptive" else 6
                paid[key] = fmean(t+x[ix] for t,x in zip(terms,path,strict=True))
            else:
                paid[key] = raw[key][-1]
        records.append((r[0],{k:v[-1] for k,v in raw.items()},paid,cnt))
        paths.append(path)
    official = panels.panel(records,passes,SEEDS[country])
    test = risk.audit(paths)
    main = test["panels"]["all"]
    if (official["counts"]["reached"]!=len(people)
            or main["reached"]!=len(people)
            or official["counts"].get("repair",0)!=len(details["events"])):
        raise ValueError("action coverage changed")
    for v in main["incremental"].values():
        if any(v["tight_breaches"].values()):
            raise ValueError("non-refundable accounting")
    pairs = paired.summarize(details["events"]) if details["events"] else {}
    if pairs:
        a = main["risks"]["adaptive_minus_base"]["harmed"]
        f = main["risks"]["first_stop_minus_base"]["harmed"]
        if pairs["all"]["crossed"]!=f-a or pairs["all"]["feasible"]!=len(details["events"]):
            raise ValueError("wrong population or debt crossing")
    final = {a: bool(p["joint"] and test["protection"] and pairs and
                     official["arms"]["adaptive"]["charged"]["mean"] <
                     official["arms"][a]["charged"]["mean"])
             for a,p in official["gates"].items()}
    groups = {k:risk._panel([risk._person(paths[i]) for i in idx])
              for k,idx in _groups(rows).items() if k!="all"}
    design = _design(roster,rows,[v[2] for v in records])
    return dict(status="PARTIAL",release="BLOCKED",unit="equal pupil",country=country,
                primary=official,protection=test,subgroups=_losses(rows,raw),by_history=groups,
                returns=pairs,quoted=_describe(details["quotes"]),
                return_times={str(t):details["index"].count(t) for t in ref.SLOTS},
                shadow_minus_base={k:risk._risk(v) for k,v in alt.items()},
                screened_minus_loose=risk._risk([a-b for a,b in zip(alt["screened"],alt["loose"],strict=True)]),
                design=design,annual=_static(data,frozen),final_gates=final,joint=all(final.values())),raw
