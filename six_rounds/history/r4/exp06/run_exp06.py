"""R4 exp06: delayed feedback and disentangling environment/user drift.
Synthetic only. Policies never receive oracle drift labels or switch times.
"""
from __future__ import annotations
import json, math, random
from dataclasses import dataclass
from pathlib import Path
SEED=20270104; N_USERS=48; STEPS=120; TRAIN_STEPS=60; READ_BUDGET=12; DELAY=3
@dataclass
class Event:
    user:int; t:int; context:int; target:int; feedback_at:int; feedback:int|None; env_regime:int; user_regime:int
def sigmoid(x): return 1/(1+math.exp(-max(-30,min(30,x))))
def generate(seed=SEED):
    rng=random.Random(seed); events=[]
    for u in range(N_USERS):
        ub=rng.uniform(-.8,.8); us=rng.choice([35,50,70,90]); es=rng.choice([40,60,80])
        for t in range(STEPS):
            env=0 if t<es else 1; ur=0 if t<us else 1; c=rng.randrange(4)
            base=(-.7 if c%2==0 else .7)+ub
            if env: base=-base+.15
            if ur: base += .55 if c in (0,1) else -.55
            y=int(rng.random()<sigmoid(base)); events.append(Event(u,t,c,y,t+DELAY,None,env,ur))
    return events
def logloss(y,p):
    p=max(1e-8,min(1-1e-8,p)); return -(y*math.log(p)+(1-y)*math.log(1-p))
def run_policy(events,policy,seed=SEED):
    rng=random.Random(seed+sum(map(ord,policy))); by_user={}
    for e in events: by_user.setdefault(e.user,[]).append(e)
    out=[]
    for u,seq in by_user.items():
        q={c:.5 for c in range(4)}; n={c:0 for c in range(4)}; pending=[]; reads=0; paused=False; stable=0; ema=0.0
        for e in seq:
            for at,c,y in list(pending):
                if at<=e.t: n[c]+=1; q[c]+=.12*(y-q[c]); pending.remove((at,c,y))
            prior=q[e.context] if n[e.context] else .5; use=False
            if policy=="full_read" or policy=="online_q": use=reads<READ_BUDGET
            elif policy=="dynamic_pause_restore":
                unc=abs(prior-.5)
                if ema>.08 and stable<2 and reads<READ_BUDGET: use=True; paused=False
                elif paused: use=stable>=2 and reads<READ_BUDGET
                else: use=unc>.10 and reads<READ_BUDGET
            elif policy=="selector":
                unc=1-2*abs(prior-.5); use=reads<READ_BUDGET and (unc>.25 or ema>.06)
            p=prior if use else .5
            if use: reads+=1
            loss=logloss(e.target,p); err=abs((1 if p>=.5 else 0)-e.target); ema=.9*ema+.1*err
            pending.append((e.feedback_at,e.context,e.target)); stable=stable+1 if err<.5 else 0
            if policy=="dynamic_pause_restore" and ema>.18 and reads>=READ_BUDGET: paused=True
            out.append({"user":u,"t":e.t,"policy":policy,"loss":loss,"read":int(use),"env":e.env_regime,"user_regime":e.user_regime})
    return out
def summarize(rows):
    mean=lambda xs:sum(xs)/len(xs) if xs else float('nan')
    out={"n":len(rows),"mean_logloss":mean([r['loss'] for r in rows]),"read_rate":mean([r['read'] for r in rows])}
    for name,key in [('env_change','env'),('user_change','user_regime')]:
        a=[r['loss'] for r in rows if r[key]==0]; b=[r['loss'] for r in rows if r[key]==1]; out[name]={"pre":mean(a),"post":mean(b),"delta":mean(b)-mean(a)}
    return out
def main():
    ev=generate(); policies=['no_memory','full_read','online_q','dynamic_pause_restore','selector']; sums={}; traces={}
    for p in policies: rows=run_policy(ev,p); sums[p]=summarize(rows); traces[p]=rows[:80]
    payload={"status":"PARTIAL","evidence":"synthetic_only","seed":SEED,"n_users":N_USERS,"steps":STEPS,"train_steps":TRAIN_STEPS,"delay":DELAY,"read_budget":READ_BUDGET,"policies":policies,"summaries":sums,"trace_head":traces,"blockers":["no_real_longitudinal_data","no_causal_intervention","oracle_labels_used_only_posthoc","no_external_holdout"]}
    Path(__file__).with_name('results.json').write_text(json.dumps(payload,indent=2),encoding='utf-8'); print(json.dumps(sums,indent=2))
if __name__=='__main__': main()
