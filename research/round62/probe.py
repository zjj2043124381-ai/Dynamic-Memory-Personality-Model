"""Post-score checks. No policy selection or independent validation here."""
from collections import defaultdict
from statistics import fmean

from dmpm import keyed_repair as m
from research.round61.risk import _risk


def report(rows,model):
    """Use the same people, then the same person-skill pairs in both lags.

    The sign-contrast difference is old minus recent. Within each person
    across shared skills, average each skill equally, then each person equally.
    A and B always disagree. No reweighting of the original primary scores.
    """
    conflicts = defaultdict(list)
    harms = []
    for _,key,ev in rows:
        for i,q in enumerate(m.queries(ev),1):
            if not q.aba:
                continue
            j = q.matches()[-1]
            older, recent = q.history[j][5], q.history[-1][5]
            if older == recent:
                continue
            p,y = m.predict(q,model),ev[i][5]
            logit = m.predict(q,model,"logit")
            # Same fee and dose on each side; compute the paired difference
            # independently with the exact Brier identity.
            def difference(anchor):
                return 4*m.RETURN*(2*older-1)*(anchor-y)
            conflicts[key].append((q.key, len(q.history)-j-1>=5, older,
                                    difference(p), difference(logit), older==y))
        if key not in m.roster(rows):
            continue
        balance = 0.
        run = m.play(ev,model,"adaptive",True)
        for i,(q,(a,fee,why)) in enumerate(zip(m.queries(ev),run,strict=True),1):
            p = m.predict(q,model)
            if why=="return":
                best = min((a-z)**2+fee-(p-z)**2 for z in (0,1))
                best_both = min((p+d-z)**2+fee-(p-z)**2
                                for d in (m.RETURN,-m.RETURN) for z in (0,1))
                actual = (a-ev[i][5])**2+fee-(p-ev[i][5])**2
                harms.append((balance, best, best_both, actual))
            if fee:
                balance += (a-ev[i][5])**2+fee-(p-ev[i][5])**2

    def pair(mode):
        people, common = [], 0
        for seq in conflicts.values():
            buckets = defaultdict(lambda:[[],[]])
            for skill,long,old,d,dl,hit in seq:
                k = (skill,old) if mode==2 else skill if mode==1 else None
                buckets[k][int(long)].append((d,dl,hit))
            both = [(s,l) for s,l in buckets.values() if s and l]
            if not both:
                continue
            common += len(both)
            people.append([[fmean(fmean(t[i] for t in b[j]) for b in both)
                            for i in range(3)] for j in (0,1)])
        out = {"people":len(people),"cells":common}
        if not people:
            return out
        for i,name in enumerate(("base","key_logit","old_hit")):
            short = [r[0][i] for r in people]
            long = [r[1][i] for r in people]
            out[name] = dict(short=fmean(short),long=fmean(long),
                             long_minus_short=fmean(b-a for a,b in zip(short,long)),
                             lower=sum(b<a-1e-14 for a,b in zip(short,long)))
        return out

    def band(is_long):
        values = [fmean(x[3] for x in group if x[1]==is_long)
                  for group in conflicts.values() if any(x[1]==is_long for x in group)]
        return dict(people=len(values),paired=_risk(values)) if values else dict(people=0)

    return dict(status="PARTIAL",release="BLOCKED",scope="Exploratory after scoring, fixed paired signs",
                matched_people=pair(0),matched_skills=pair(1),matched_skills_and_sign=pair(2),
                short=band(False),long=band(True),
                repair=dict(actions=len(harms),
                    reachable=sum(g+v<=0 for g,v,_,_ in harms),
                    reachable_either_sign=sum(g+b<=0 for g,_,b,_ in harms),
                    # A hypothetical action-value veto, not a policy rerun.
                    sum_excess_if_rejected=-sum(v for g,b,_,v in harms if g+b>0)))
