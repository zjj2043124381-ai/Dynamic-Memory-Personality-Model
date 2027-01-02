"""Time-locked learner diagnostics. Neither events nor traces are exported."""
from collections import Counter, defaultdict
from math import fsum
from statistics import fmean

from dmpm import keyed_repair as m
from research.round61 import panels, risk


def contrast(groups):
    result = {}
    for name, seq in sorted(groups.items()):
        by = defaultdict(list)
        for person,values in seq:
            by[person].append(values)
        stats = {}
        for k in seq[0][1]:
            d = [fmean(v[k] for v in vs) for vs in by.values()]
            stats[k] = dict(mean=fmean(d), tail=risk._tail(d), harmed=sum(v>1e-14 for v in d),
                            maximum=max(d), pooled=fmean(vals[k] for _,vals in seq))
        result[name] = dict(people=len(by),events=len(seq),excess=stats)
    return result


def retrieve(q,p,y,model):
    ids = q.matches()
    def loss(j):
        a = p+m.RETURN*(2*q.history[j][5]-1)
        return (a-y)**2+m.FEE-(p-y)**2
    quote = m.propose(q,p,model,False)
    use = quote[1]>=5 and quote[2]>0 and quote[3]<=.45
    a = p+m.RETURN*quote[0]
    virtual = (a-y)**2+m.FEE-(p-y)**2
    stats = dict(old=loss(ids[-1]),latest=loss(-1),quoted=virtual,
                 permission=virtual if use else 0.)
    return stats, use, (loss(ids[-2]) if len(ids)>1 else None)


def results(rows,model,passes):
    if any(k not in ("A","B") for k,_,_ in rows):
        raise ValueError("not test")
    selection = m.roster(rows)
    recs, paths, groups = [], [], defaultdict(list)
    raw = {arm:[] for arm in m.ARMS}
    changes, actions = [], defaultdict(list)
    diagnostics = Counter()
    for ix,(bank,key,ev) in enumerate(rows):
        block = 2*ix+int(bank=="B")
        hit = key in selection
        runs = {a:list(m.play(ev,model,a,hit)) for a in m.ARMS}
        n = len(ev)-1
        paid, path = {}, []
        tally = Counter(reached=int(hit),forecasts=n)
        for a in m.ARMS:
            vals = [(p-r[5])**2 for (p,f,w),r in zip(runs[a],ev[1:],strict=True)]
            raw[a].append(fmean(vals))
            paid[a] = fmean(v+t[1] for v,t in zip(vals,runs[a]))
        flipped = []
        balance, positive = Counter(),Counter()
        first = True
        last = -1
        for j,q in enumerate(m.queries(ev)):
            y = ev[j+1][5]
            p,f,l,w,a = [runs[t][j][0] for t in risk.NAMES]
            _,ff,_ = runs["first_stop"][j]
            _,fee,why = runs["adaptive"][j]
            if fee!=m.FEE*(p!=a) or ff!=m.FEE*(f!=p):
                raise ValueError("unexpected fee")
            path.append((p,f,l,w,a,y,ff,fee))
            tally[why] += 1
            tally["up"] += int(a>p)
            tally["down"] += int(a<p)
            if j==0 and hit!=(a!=p):
                raise ValueError("coverage")
            if fee:
                step = m.RETURN if j else m.INITIAL
                if not hit or abs(abs(a-p)-step)>1e-14:
                    raise ValueError("dose")
                if j and (j<=last+1 or q.pending or not q.aba or balance["base"]<=0):
                    raise ValueError("invalid return")
                last = j
                sign,_,gain,harm,bound = m.propose(q,p,model,j==0)
                if (a-p)*sign<=0 or (j and balance["base"]+bound>.0015+1e-12):
                    raise ValueError("repair direction or limit")
                gaps = [(a-z)**2+fee-(p-z)**2 for z in (0,1)]
                if j:
                    diagnostics["unreachable_in_one"] += int(balance["base"]+min(gaps)>0)
                    diagnostics["crossed"] += int(balance["base"]+gaps[y]<=0)
                    diagnostics["reduced"] += int(gaps[y]<0)
                actions[why].append((gain,harm,gaps[y]))
            flipped.append(((2*p-a if j else a)-y)**2+fee)
            for k,v,c in (("base",p,0.),("first_stop",f,ff),("logit",l,0.),("window",w,0.)):
                d = [(a-z)**2+fee-(v-z)**2-c for z in (0,1)]
                if k in ("base","first_stop"):
                    if positive[k]+max(d)>m.LIMIT+1e-12:
                        raise ValueError("unreserved exposure")
                    positive[k] += max(d[y],0.)
                balance[k] += d[y]
                if balance[k]>.008+1e-12:
                    tally["breach_"+k] = 1
            if not q.aba:
                continue
            ids = q.matches()
            old, recent = q.history[ids[-1]],q.history[-1]
            if old[2]>=ev[j+1][0] or recent[2]>=ev[j+1][0]:
                raise ValueError("immature read")
            stats,use,previous = retrieve(q,p,y,model)
            tags = ["aba"]
            long = len(q.history)-1-ids[-1]>=5
            if long:
                tags.append("long")
            if old[4]!=q.problem:
                tags.append("different_problem")
            if old[5]!=recent[5]:
                tags.append("conflict")
                if long:
                    tags.append("long_conflict")
                if first:
                    tags.append("first_conflict")
                    first = False
            if previous is not None:
                groups["older_available"].append((ix,dict(stats,previous=previous)))
                if q.history[ids[-2]][5]!=old[5]:
                    groups["revision"].append((ix,dict(stats,previous=previous)))
            for name in tags:
                groups[name].append((ix,stats))
                diagnostics[name+"_permission"] += int(use)
        paths.append(path)
        changes.append(fmean(flipped)-paid["base"])
        recs.append((block,{k:v[-1] for k,v in raw.items()},paid,tally))
    audit = risk.audit(paths)
    out = panels.panel(recs,passes,62001)
    if out["counts"]["reached"]!=len(rows)//4:
        raise ValueError("roster")
    quotes = {k:dict(n=len(v),expected_gain=fmean(a for a,b,c in v),
                     actual_gain=-fmean(c for a,b,c in v),expected_harm=fmean(b for a,b,c in v),
                     actual_harm=fmean(c>0 for a,b,c in v)) for k,v in actions.items()}
    gates = {k:v["joint"] and audit["protection"] and bool(actions.get("return"))
             for k,v in out["gates"].items()}
    return dict(status="PARTIAL",release="BLOCKED",unit="participant, not school",
                primary=out,protection=audit,final_gates=gates,aba=contrast(groups),
                diagnostics=dict(diagnostics),quotes=quotes,reverse_vs_base=risk._risk(changes)),raw
