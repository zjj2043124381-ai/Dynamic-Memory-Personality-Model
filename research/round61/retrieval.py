"""Exploratory after scoring. Manipulate lookup only, on fixed human outcomes."""
from collections import defaultdict
from statistics import fmean

from dmpm import permission_memory as m
from .risk import _tail


def retrieve(c,history,keys,target,mode):
    # history contains only previous standardized responses for this person.
    # Match the same number of unrelated events, latest first.
    if len(history)!=len(keys) or len(history)!=c.n:
        raise ValueError("prefix")
    take = c.same
    if not take:
        return c
    if mode=="wrong":
        candidates = [z for z,k in zip(history,keys) if k!=target]
        if len(candidates)<take:
            return None
        return c._replace(related=fmean(candidates[-take:]))
    if mode=="recent":
        return c._replace(related=fmean(history[-take:]))
    if mode=="remove":
        return c._replace(related=0.,same=0)
    raise ValueError(mode)


def summarize(entries):
    if not entries:
        return {"people":0}
    means = [fmean(d) for d in entries]
    return dict(people=len(means),events=sum(map(len,entries)),extra_loss=fmean(means),
                worse=sum(x>1e-14 for x in means),better=sum(x< -1e-14 for x in means),
                tail=_tail(means),maximum=max(means))


def report(rows,model):
    mem = m.index(rows,model["scale"])
    chosen = m.roster(rows)
    domains = defaultdict(lambda:defaultdict(list))
    transitions = defaultdict(int)
    unchanged = tested = 0
    # Foreign namespaces can contain contradictory perfect matches.
    # Build once, with unique keys that cannot be valid PISA or JSP school IDs.
    enlarged = mem.copy()
    for i in range(4096):
        enlarged[("M","R","J")[i%3],-1-i,0] = [100. if i%2 else -100.,100]
    for row in rows:
        k,s,key,fold,x,keys = row
        cs = list(m.contexts(row,model,mem))
        new = list(m.contexts(row,model,enlarged))
        ys = m.labels(row,model["scale"])
        a = list(m.walk(cs,ys,model,key in chosen))
        b = list(m.walk(new,ys,model,key in chosen))
        tested += len(cs)
        unchanged += sum(t==u and v==w for t,u,v,w in zip(cs,new,a,b,strict=True))
        if a!=b or new!=cs:
            raise ValueError("foreign index affected decisions")
        if k=="J":
            continue
        stop = list(m.walk(cs,ys,model,key in chosen,"first_stop"))
        # Did the policy repair a negative first move or create new harm?
        if key in chosen:
            def gap(path):
                return fmean((z.p-y)**2+fee-(p-y)**2 for p,z,y,fee in path)
            prev = "loss" if gap(stop)>1e-14 else "ok"
            now = "loss" if gap(a)>1e-14 else "ok"
            transitions[prev+"_to_"+now] += 1
        hist = []
        personal = defaultdict(list)
        for c,y in zip(cs,ys,strict=True):
            hist.append(c.last)
            if not c.same:
                continue
            p = m.predict(c,model)
            options = {mode:retrieve(c,hist,keys[:c.n],keys[c.n],mode)
                       for mode in ("wrong","recent","remove")}
            if options["wrong"] is None:
                continue
            for name,alt in options.items():
                diff = (m.predict(alt,model)-y)**2-(p-y)**2
                personal[name].append(diff)
        for alt,events in personal.items():
            for g in (k,"PISA"):
                domains[g][alt].append(events)
    return dict(status="PARTIAL",release="BLOCKED",foreign_keys=4096,
                identical=unchanged,forecasts=tested,first_to_dynamic=dict(transitions),
                scope="Post hoc. Positive gap = alternative worse than keyed base. Same eligible positions only. No refit, no fee, no memory authentication or timing claim.",
                comparisons={k:{a:summarize(t) for a,t in v.items()} for k,v in domains.items()})
