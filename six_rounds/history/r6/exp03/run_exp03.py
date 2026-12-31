from __future__ import annotations
import json, math, random, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parent
SEED, N, TRAIN, TEST, BUDGET = 20270106, 120, 60, 80, 8
def ll(p,y):
    p=min(max(p,1e-6),1-1e-6)
    return -(y*math.log(p)+(1-y)*math.log(1-p))
def data(seed):
    r=random.Random(seed); out=[]
    for person in range(N):
        base=r.choice([.25,.75]); shift=r.random()<.5
        for t in range(TRAIN+TEST):
            prob=base if t<TRAIN or not shift else 1-base
            if r.random()<.1: prob=.5
            out.append((person,t,base,shift,int(r.random()<prob)))
    return out
def run(arm, rows, duration, cooldown):
    by={}
    for row in rows: by.setdefault(row[0],[]).append(row)
    per={}; reads=rec=false=0
    for person, evs in by.items():
        q=.5; recent=[]; active=-1; cool=-1; used=0; losses=[]
        for _,t,base,shift,y in evs:
            if t<TRAIN:
                q=.85*q+.15*y; recent.append(y); continue
            rm=sum(recent[-4:])/len(recent[-4:]) if recent else .5
            drift=abs(rm-q); use=False
            if arm=='constant': p=.5
            elif arm=='recent_only': p=rm
            elif arm=='long_memory': p=q
            else:
                if arm in ('full_read','online_q'): use=used<BUDGET
                elif arm=='action_window': use=t%4==0 and used<BUDGET
                elif arm=='probe_restore': use=used<BUDGET and (drift<.2 or t%7==0)
                elif arm in ('temporary_restore','durable_restore'):
                    if t>=cool and drift>.18 and used<BUDGET:
                        use=True; rec+=1; active=t+(duration if arm=='temporary_restore' else TEST); cool=t+(cooldown if arm=='temporary_restore' else TEST)
                    else: use=t<=active and used<BUDGET
                if use:
                    used+=1; reads+=1; p=q
                    if arm in ('temporary_restore','durable_restore') and recent: p=.6*q+.4*rm
                else: p=rm
            losses.append(ll(p,y)); recent.append(y)
            if arm=='online_q': q=.85*q+.15*y
            if arm in ('temporary_restore','durable_restore') and use and shift and abs(q-base)>.2: false+=1
        per[person]=sum(losses)/len(losses)
    vals=list(per.values()); avg=sum(vals)/len(vals); vals.sort(); se=math.sqrt(sum((x-avg)**2 for x in vals)/(len(vals)*(len(vals)-1)))
    return {'mean_logloss':round(avg,8),'p10_logloss':round(vals[11],8),'worst_logloss':round(vals[-1],8),'person_ci_proxy':round(1.96*se,8),'reads':reads,'recoveries':rec,'false_recoveries':false}
def main():
    arms=['constant','recent_only','long_memory','no_memory','full_read','online_q','action_window','probe_restore','temporary_restore','durable_restore']; grid=[]
    for d in (1,3,6):
        for c in (2,4,8):
            rows=data(SEED+d*10+c); a={x:run('constant' if x=='no_memory' else x,rows,d,c) for x in arms}; grid.append({'duration':d,'cooldown':c,'arms':a})
    payload={'experiment':'r6_exp03_restore_duration_grid','seed':SEED,'n_persons':N,'train_steps':TRAIN,'test_steps':TEST,'budget_per_person':BUDGET,'grid':grid,'status':'PARTIAL','evidence':'synthetic_only','blockers':['no_real_person_holdout','no_causal_withdrawal','no_external_api_or_human_validation']}
    (ROOT/'results.json').write_text(json.dumps(payload,indent=2),encoding='utf-8'); digest=hashlib.sha256((ROOT/'results.json').read_bytes()).hexdigest(); (ROOT/'sha256.txt').write_text(digest+'  results.json\n',encoding='utf-8'); print(digest)
if __name__=='__main__': main()
