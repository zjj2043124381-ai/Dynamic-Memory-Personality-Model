"""Locked human evaluation. No individual records, IDs or answer keys leave this module."""
from collections import Counter, defaultdict
from hashlib import sha256
from math import fsum
from statistics import fmean

from dmpm import transfer_memory as m
from research.round49.risk import assess
from research.round54.evaluate import summaries
from research.round59.panels import _contrast
from research.round61 import panels, risk


def _validate(data,model,frozen):
    rows = data["rows"]
    if (not rows or any(r[2]!="test" or not r[4] for r in rows)
            or len({r[1] for r in rows})!=len(rows) or model["frozen"] is not frozen):
        raise ValueError("not a unique, eligible test panel with the right clock")
    return rows,m.indexed(data["items"])


def _groups(rows):
    return {"all":range(len(rows)),
            "cold":[i for i,r in enumerate(rows) if not r[3]],
            "short":[i for i,r in enumerate(rows) if len(r[3])<=4],
            "longer":[i for i,r in enumerate(rows) if len(r[3])>4]}


def _losses(rows,raw):
    out = {}
    for tag,group in _groups(rows).items():
        out[tag] = dict(people=len(group),forecasts=sum(len(rows[i][4]) for i in group),
                        loss={k:fmean(v[i] for i in group) for k,v in raw.items()} if group else {})
    return out


def _counterparts(rows):
    # Cyclically permute intact prior histories within schools by a second hash.
    schools = defaultdict(list)
    for i,row in enumerate(rows):
        schools[row[0]].append(i)
    for group in schools.values():
        if len(group)<2:
            continue
        group.sort(key=lambda i:sha256(("swap|63|"+rows[i][1]).encode()).digest())
        yield from zip(group,group[1:]+group[:1],strict=True)


def memory_check(rows,items,model):
    """How much of the gain transfers with the wrong person's prior-year data?"""
    groups = defaultdict(list)
    matched = dict(_counterparts(rows))
    for i,row in enumerate(rows):
        before = row[3]
        prior = [{items[j][k] for j,_ in before} for k in (0,2)]
        seen = {j for j,_ in before}
        versions = dict(real=before,empty=[])
        if i in matched:
            versions["swap"] = rows[matched[i]][3]
        runs = {k:list(m.predict_path(row[:3]+[hist,row[4]],items,model,"base"))
                for k,hist in versions.items()}
        fields = defaultdict(list)
        for t,(item,y) in enumerate(row[4]):
            tags = ["all","prior_item" if item in seen else "novel_item",
                    "prior_subject" if items[item][0] in prior[0] else "novel_subject",
                    "prior_topic" if items[item][2] in prior[1] else "novel_topic"]
            x = {k:(v[t].probability-y)**2 for k,v in runs.items()}
            for name in tags:
                fields[name].append(x)
        for tag,events in fields.items():
            for ref in versions:
                if ref!="real":
                    groups[tag+"_minus_"+ref].append(
                        (len(events),fmean(e["real"]-e[ref] for e in events)))
    return {k:dict(people=len(v),forecasts=sum(n for n,_ in v),
                   **risk._risk([d for _,d in v])) for k,v in sorted(groups.items())}


def wave(data,model,passes,seed=63002):
    rows,items = _validate(data,model,True)
    raw = {a:m.losses(data,m.subset(model,a),a) for a in m.STATIC}
    schools = [r[0] for r in rows]
    arms = {k:summaries(v) for k,v in raw.items()}
    bounds = assess(raw,schools,["AB"[s%2] for s in schools],
                    [("base",k) for k in m.STATIC[1:]],draws=2000,seed=seed)
    gates = {}
    for k in m.STATIC[1:]:
        d = _contrast(raw["base"],raw[k],schools)
        b = bounds["base-"+k]
        tests = dict(raw=d["gap"]<0,mean=b["mean"]["upper"]<0,tail=b["tail"]["upper"]<=.001,
                     paired=b["paired"]["upper"]<=.01,incidence=b["incidence"]["upper"]<.50,
                     maximum=arms["base"]["maximum"]<=arms[k]["maximum"],
                     parity=max(b["bank_means"].values())<0,deletion=d["worst_deletion"]<0)
        if type(passes[k]) is not bool:
            raise ValueError("missing process outcome")
        gates[k] = dict(contrast=d,bounds=b,checks=tests,prediction=all(tests.values()),
                        process=passes[k],joint=all(tests.values()) and passes[k])
    return dict(seed=seed,arms=arms,gates=gates,subgroups=_losses(rows,raw),
                memory=memory_check(rows,items,model)),raw


def _describe(events):
    if not events:
        return dict(n=0)
    pos = [(q,x) for q,x in events if x>0]
    return dict(n=len(events),expected_gain=fmean(q.gain for q,x in events),
                actual_gain=-fmean(x for q,x in events),
                expected_harm=fmean(q.risk for q,x in events),actual_harm=len(pos)/len(events),
                expected_damage=fmean(q.risk*q.magnitude for q,x in events),
                actual_damage=fmean(max(0,x) for q,x in events),
                severity_given_harm=fmean(x for q,x in pos) if pos else None)


def _repair_calibration(events):
    if not events:
        return dict(n=0)
    return dict(n=len(events),expected=fmean(p for p,c in events),
                crossed=sum(c for p,c in events),
                observed=fmean(c for p,c in events),
                brier=fmean((p-c)**2 for p,c in events))


def _control(path,policy):
    """Hold first direction constant. Only future admissions can change."""
    return fmean((u.probability-x[5])**2+u.fee-(x[0]-x[5])**2
                 for u,x in zip(policy,path,strict=True))


def _doses(rows,items,model,seats):
    chosen = {}
    for r in rows:
        if r[1] in seats:
            a = next(m.predict_path(r,items,model,"adaptive",True))
            chosen[r[1]] = m.FIRST if a.estimated>=.08 else m.SMALL
    # Independent digest permutation, determined without outcomes.
    order = sorted(chosen)
    shuffled = sorted(order,key=lambda k:sha256(("dose|63|"+k).encode()).digest())
    other = {a:chosen[b] for a,b in zip(order,shuffled,strict=True)}
    if Counter(chosen.values())!=Counter(other.values()):
        raise ValueError("unequal dose mass")
    return chosen,other


def _shadow(path,proof,controls,cal):
    for label,trial in proof.items():
        controls[label].append(_control(path,trial))
        gap = 0.
        for i,(u,x) in enumerate(zip(trial,path,strict=True)):
            gap += (u.probability-x[5])**2+u.fee-(x[0]-x[5])**2
            if i==0:
                harmed = gap>0
        if harmed:
            cal[label].append((trial[0].estimated,int(gap<=0)))


def sequential(data,model,passes,seed=63001):
    rows,items = _validate(data,model,False)
    seats = m.roster(rows)
    chosen,shuffled = _doses(rows,items,model,seats)
    records,paths,raw = [],[],{a:[] for a in m.ARMS}
    actions,controls,cal = defaultdict(list),defaultdict(list),defaultdict(list)
    diagnostics = Counter()
    for row in rows:
        school,key,_,history,events = row
        hit = key in seats
        streams = {a:list(m.predict_path(row,items,model,a,hit)) for a in m.ARMS}
        paid,path = {},[]
        counts = Counter(reached=int(hit),forecasts=len(events))
        for arm,stream in streams.items():
            losses = [(x.probability-y)**2 for x,(_,y) in zip(stream,events,strict=True)]
            raw[arm].append(fmean(losses))
            paid[arm] = fmean(v+x.fee for v,x in zip(losses,stream,strict=True))
        balance,positive = Counter(),Counter()
        optimistic,flipped,possible = 0.,[],0.
        for t,(_,y) in enumerate(events,1):
            b,f,l,w,a = [streams[arm][t-1].probability for arm in risk.NAMES]
            _,fee,why,q,prob = streams["adaptive"][t-1]
            ff = streams["first_stop"][t-1].fee
            path.append((b,f,l,w,a,y,ff,fee))
            if fee!=m.FEE*(a!=b) or ff!=m.FEE*(f!=b) or (t==1 and hit!=(a!=b)):
                raise ValueError("admission or fee")
            counts[why] += 1
            counts["up"] += int(a>b)
            counts["down"] += int(a<b)
            delta = (a-y)**2+fee-(b-y)**2
            if t==1:
                initial = optimistic = possible = delta
                if hit:
                    diagnostics["small_first"] += int(chosen[key]==m.SMALL)
                    diagnostics["large_first"] += int(chosen[key]==m.FIRST)
            if t in m.SLOTS:
                # Hindsight upper bound ignores eligibility and risk, may skip each slot.
                optimistic += min(0.,m.REPAIR**2-2*m.REPAIR*abs(b-y)+m.FEE)
            if fee:
                dose = chosen[key] if t==1 else m.REPAIR
                if (not hit or abs(a-b-q.sign*dose)>1e-14 or
                        (t!=1 and (t not in m.SLOTS or q.gain<=0 or q.risk>.45 or
                                   q.support<20 or balance["base"]<=0 or
                                   balance["base"]+q.worst>m.RETURN_CAP+1e-12))):
                    raise ValueError("repair ineligible or incorrect quote")
                if t!=1:
                    best = min((a-z)**2+fee-(b-z)**2 for z in (0,1))
                    possible += min(0.,best)
                    diagnostics["one_step_unreachable"] += int(balance["base"]+best>0)
                    diagnostics["repair_helped"] += int(delta<0)
                    diagnostics["crossed"] += int(balance["base"]+delta<=0)
                actions[why].append((q,delta))
                actions[why+("_up" if a>b else "_down")].append((q,delta))
            flipped.append((((2*b-a) if t>1 else a)-y)**2+fee-(b-y)**2)
            for k,v,c in (("base",b,0.),("first_stop",f,ff),("logit",l,0.),("window",w,0.)):
                ds = [(a-z)**2+fee-(v-z)**2-c for z in (0,1)]
                if k in ("base","first_stop"):
                    if positive[k]+max(0.,*ds)>m.LIMIT+1e-12:
                        raise ValueError("nonrefundable reserve exceeded")
                    positive[k] += max(0.,ds[y])
                balance[k] += ds[y]
                if balance[k]>.008+1e-12:
                    counts["breach_"+k] = 1
        if initial>0:
            diagnostics["initial_harm"] += 1
            diagnostics["no_future_slot"] += int(len(events)<min(m.SLOTS))
            diagnostics["no_return"] += int(not counts["repair"])
            diagnostics["oracle_unreachable"] += int(optimistic>1e-14)
            diagnostics["issued_slots_unreachable"] += int(possible>1e-14)
            prob = streams["adaptive"][0].estimated
            for tag in ("assigned","assigned_large" if chosen[key]==m.FIRST else "assigned_small"):
                cal[tag].append((prob,int(balance["base"]<=0)))
        if hit:
            controls["assigned"].append(paid["adaptive"]-paid["base"])
            controls["first_stop"].append(paid["first_stop"]-paid["base"])
            controls["reversed_returns"].append(fmean(flipped))
            policies = {"large":m.FIRST,"small":m.SMALL,"permuted":shuffled[key]}
            proof = {k:list(m.predict_path(row,items,model,"adaptive",True,d)) for k,d in policies.items()}
            _shadow(path,proof,controls,cal)
        paths.append(path)
        records.append((school,{k:v[-1] for k,v in raw.items()},paid,counts))
    audit = risk.audit(paths)
    out = panels.panel(records,passes,seed)
    if (out["counts"]["reached"]!=len(rows)//4 or
            out["counts"]["reached"]!=len(seats) or
            diagnostics["crossed"]!=audit["panels"]["all"]["risks"]["first_stop_minus_base"]["harmed"]
            -audit["panels"]["all"]["risks"]["adaptive_minus_base"]["harmed"]):
        raise ValueError("coverage or repair mismatch")
    gates = {k:v["joint"] and audit["protection"] and bool(actions["repair"])
             and out["arms"]["adaptive"]["charged"]["mean"]<out["arms"][k]["charged"]["mean"]
             for k,v in out["gates"].items()}
    assigned = controls["assigned"]
    contrasts = {k:risk._risk([x-y for x,y in zip(assigned,v,strict=True)])
                 for k,v in controls.items() if k!="assigned"}
    short = {}
    for tag,grp in _groups(rows).items():
        if tag!="all" and grp:
            short[tag] = risk._panel([risk._person(paths[i]) for i in grp])
    return dict(primary=out,protection=audit,final_gates=gates,diagnostics=dict(diagnostics),
                quotes={k:_describe(v) for k,v in actions.items()},
                repairability={k:_repair_calibration(v) for k,v in cal.items()},
                recipients_minus_base={k:risk._risk(v) for k,v in controls.items()},
                assigned_minus=contrasts,history_risks=short,
                subgroups=_losses(rows,raw),memory=memory_check(rows,items,model)),raw


def results(data,models,passes):
    seq,a = sequential(data,models["seq"],passes["seq"])
    fixed,b = wave(data,models["wave"],passes["wave"])
    won = all(seq["final_gates"].values()) and all(g["joint"] for g in fixed["gates"].values())
    return dict(status="PARTIAL",release="BLOCKED",unit="one mean per eligible pupil",
                seq=seq,wave=fixed,joint=won),dict(seq=a,wave=b)
