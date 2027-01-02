"""Registered R61 estimates, person weighting and exact-slot diagnostics."""
from collections import Counter, defaultdict
from statistics import fmean

from dmpm import permission_memory as m
from . import panels, risk


def audit(path,first,ps,chosen):
    count = Counter(reached=int(chosen))
    signed = Counter()
    spent = Counter()
    for j,((p,a,y,fee),(p0,f,y0,price)) in enumerate(zip(path,first,strict=True),1):
        q = a.p
        if p!=p0 or y!=y0 or p!=ps["base"][j-1]:
            raise ValueError("reference drift")
        if fee!=m.FEE*(q!=p) or price!=m.FEE*(f.p!=p) or not 0<=q<=1:
            raise ValueError("fee or probability")
        if j==1 and (chosen!=(q!=p) or a!=f):
            raise ValueError("initial mismatch")
        if j>1 and (f.p!=p or (q!=p and (not chosen or j not in (3,5,7,9)))):
            raise ValueError("invalid re-entry")
        if fee and abs(abs(q-p)-(m.INITIAL if j==1 else m.RESUME))>1e-14:
            raise ValueError("dose")
        count[a.why] += 1
        count["forecasts"] += 1
        count["up"] += int(q>p)
        count["down"] += int(q<p)
        for k in panels.ANCHORS:
            ref,rfee = (f.p,price) if k=="first_stop" else (ps[k][j-1],0.)
            outcomes = [(q-z)**2+fee-(ref-z)**2-rfee for z in (0,1)]
            if k in ("base","first_stop"):
                if spent[k]+max(outcomes)>m.LIMIT+1e-12:
                    raise ValueError("nonrefundable cap")
                spent[k] += max(0.,outcomes[y])
            signed[k] += outcomes[y]
            if signed[k]>.008+1e-12:
                count["breach_"+k] = 1
    count["positive_breach"] = int(max(spent.values())>m.LIMIT+1e-12)
    return count


def describe(actions):
    result = {}
    for label,data in actions.items():
        result[label] = dict(n=len(data),expected_gain=fmean(a.gain for a,d in data),
                             actual_gain=-fmean(d for a,d in data),
                             expected_harm=fmean(a.risk for a,d in data),
                             actual_harm=sum(d>1e-14 for a,d in data)/len(data),
                             harmed=sum(d>1e-14 for a,d in data))
    return result


def results(rows,model,passed):
    chosen = m.roster(rows)
    mem = m.index(rows,model["scale"])
    counts = Counter(r[0] for r in rows)
    schools = {k:sorted({r[1] for r in rows if r[0]==k}) for k in counts}
    rotate = {(k,s):v[(i+1)%len(v)] for k,v in schools.items() for i,s in enumerate(v)}
    raw_scores = {k:[] for k in m.ARMS}
    parts,traces,actions = defaultdict(list),defaultdict(list),defaultdict(lambda:defaultdict(list))
    reached = Counter()
    for row in rows:
        k,s,key,fold,x,g = row
        selected = key in chosen
        reached[k] += selected
        tag = "jsp" if k=="J" else "pisa"
        cs = list(m.contexts(row,model,mem))
        ys = m.labels(row,model["scale"])
        ps = {h:list(m.static(cs,ys,model,h)) for h in m.ARMS if h not in ("adaptive","first_stop")}
        for name in ("always","none","blind","other"):
            alt = m.contexts(row,model,mem,name,rotate[k,s] if name=="other" else None)
            ps[name] = [m.predict(c,model) for c in alt]
        path = list(m.walk(cs,ys,model,selected))
        stop = list(m.walk(cs,ys,model,selected,"first_stop"))
        trace = []
        fees = {}
        for name,run in (("adaptive",path),("first_stop",stop)):
            ps[name] = [a.p for p,a,y,f in run]
            fees[name] = [f for p,a,y,f in run]
        ps["inverse"] = []
        for i,((p,a,y,fee),(_,f,_,price)) in enumerate(zip(path,stop,strict=True)):
            trace.append((p,f.p,ps["logit"][i],ps["window"][i],a.p,y,price,fee))
            ps["inverse"].append(2*p-a.p if a.why=="recover" else a.p)
            if fee:
                d = (a.p-y)**2+fee-(p-y)**2
                for label in (a.why,a.why+("_up" if a.p>p else "_down")):
                    actions[tag][label].append((a,d))
        traces[tag].append(trace)
        raw = {name:[(q-y)**2 for q,y in zip(values,ys,strict=True)] for name,values in ps.items()}
        fees["inverse"] = fees["adaptive"]
        paid = {name:[v+z for v,z in zip(xs,fees[name],strict=True)] if name in fees else xs
                for name,xs in raw.items()}
        # Integrate random signs at recovery, conditioning on the original slots.
        raw["fair"] = [(a+b)*.5 for a,b in zip(raw["adaptive"],raw["inverse"],strict=True)]
        paid["fair"] = [(a+b)*.5 for a,b in zip(paid["adaptive"],paid["inverse"],strict=True)]
        for name in m.ARMS:
            raw_scores[name].append(fmean(raw[name]))
        for group,n in [(tag,len(cs))]+([("cold",2),(k,len(cs))] if k!="J" else []):
            tally = audit(path[:n],stop[:n],ps,selected)
            tally["permission"] = sum(c.permitted for c in cs[:n])
            tally["same_testlet"] = sum(bool(c.same) for c in cs[:n])
            parts[group].append((s,{a:fmean(v[:n]) for a,v in raw.items()},
                                 {a:fmean(v[:n]) for a,v in paid.items()},tally))
    if any(reached[k]!=n//4 for k,n in counts.items()):
        raise ValueError("quota")
    reg = {"pisa":61001,"jsp":61002}
    out = {tag:panels.panel(data,passed,reg.get(tag)) for tag,data in parts.items()}
    audits = {k:risk.audit(v) for k,v in traces.items()}
    for tag,account in audits.items():
        panel = out[tag]
        checks = account["panels"]["all"]
        for key in ("base","first_stop"):
            data = checks["risks"]["adaptive_minus_"+key]
            diff = panel["individual"][key]
            if (abs(diff["harm_rate"]-data["harm_rate"])>1e-12 or
                    abs(diff["paired_cvar05"]-data["paired_cvar05"])>1e-12 or
                    any(checks["incremental"][key]["tight_breaches"].values())):
                raise ValueError("account mismatch")
        active = panel["counts"].get("recover",0)>0
        panel["protection"] = active and account["protection"]
        for gate in panel["gates"].values():
            gate["joint"] = gate["joint"] and panel["protection"]
    return dict(status="PARTIAL",release="BLOCKED",people=dict(counts),reached=dict(reached),
                panels=out,actions={k:describe(v) for k,v in actions.items()}),audits,raw_scores
