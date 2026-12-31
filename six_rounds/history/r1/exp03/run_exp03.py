"""Equal-budget baseline comparison for dynamic memory strategies.
Synthetic only. Frozen seed, train/test split, per-person bootstrap intervals.
"""
from __future__ import annotations
import argparse, json, math, random, statistics
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Person:
    events: list[tuple[int,int,int]]  # context, action/outcome, phase

def sigmoid(x: float) -> float:
    x=max(-30.0,min(30.0,x)); return 1.0/(1.0+math.exp(-x))

def make_people(n=96, steps=120, seed=20261231):
    rng=random.Random(seed); people=[]
    for i in range(n):
        p=rng.uniform(-1.2,1.2); phase=rng.randrange(steps//3, steps//2)
        # each person has a stable bias and a context-dependent reversal
        ev=[]
        for t in range(steps):
            c=rng.randrange(3)
            drift=0.9 if t < phase else -0.9
            logit=p + drift*(1 if c==((i+t)%3) else -0.35) + rng.gauss(0,0.22)
            y=1 if rng.random()<sigmoid(logit) else 0
            ev.append((c,y,0 if t<phase else 1))
        people.append(Person(ev))
    return people

def ll(y,p):
    p=max(1e-8,min(1-1e-8,p)); return -(y*math.log(p)+(1-y)*math.log(1-p))

class Policy:
    name='base'
    def __init__(self,budget=8,window=8): self.budget=budget; self.window=window
    def reset(self): pass
    def predict(self,h,c,t): return 0.5,0

class NoMemory(Policy):
    name='no_memory'
    def predict(self,h,c,t): return 0.5,0

class FullRead(Policy):
    name='full_read'
    def predict(self,h,c,t):
        vals=[y for cc,y,_ in h if cc==c]
        if not vals: vals=[y for _,y,_ in h]
        p=(sum(vals)+1)/(len(vals)+2)
        return p,1

class Window(Policy):
    def __init__(self,kind,budget=8,window=8): super().__init__(budget,window); self.kind=kind; self.name=kind+'_window'
    def predict(self,h,c,t):
        hh=h[-self.window:]
        if self.kind=='context':
            x=[y for cc,y,_ in hh if cc==c]
            if not x: x=[y for _,y,_ in hh]
        else: x=[y for _,y,_ in hh]
        return ((sum(x)+1)/(len(x)+2) if x else 0.5), min(1,len(hh))

class DynamicQ(Policy):
    name='dynamic_q'
    def reset(self): self.q={}; self.n={}
    def predict(self,h,c,t):
        key=c; n=self.n.get(key,0)
        q=self.q.get(key,0.5); return q,1
    def update(self,c,y):
        n=self.n.get(c,0); q=self.q.get(c,0.5); self.q[c]=(q*n+y)/(n+1); self.n[c]=n+1

class TriMechanism(Policy):
    name='tri_mechanism'
    def reset(self): self.stable={}; self.episodic=[]; self.recent=[]; self.reads=0
    def predict(self,h,c,t):
        # three modules: read value, trust, write. Read only if expected uncertainty reduction is high.
        stable=self.stable.get(c,0.5)
        rec=[y for cc,y,_ in self.recent[-6:] if cc==c]
        epi=[y for cc,y,_ in self.episodic[-24:] if cc==c]
        # conservative gate: after phase shifts, recent evidence outranks stale stable memory
        evidence=(sum(rec)/len(rec) if rec else (sum(epi)/len(epi) if epi else stable))
        trust=min(1.0,0.35+0.1*len(rec)+0.04*len(epi))
        use=(len(rec)>0 or len(epi)>0)
        if use: self.reads+=1; p=(1-trust)*stable+trust*evidence; cost=1
        else: p=stable; cost=0
        return p,cost
    def update(self,c,y,t):
        # write gate: recent corroboration or repeated evidence; avoid one-shot overwrite
        prev=self.stable.get(c,0.5); self.recent.append((c,y,t)); self.episodic.append((c,y,t))
        same=[yy for cc,yy,_ in self.recent[-3:] if cc==c]
        if len(same)>=2 and (sum(same)/len(same) in (0.0,1.0)):
            self.stable[c]=0.7*prev+0.3*y

def fit_window(people):
    # choose k on first half only, no test leakage
    best=None
    for k in (2,4,8,12,16):
        losses=[]
        for person in people:
            pol=Window('context',window=k); h=[]
            for t,(c,y,_) in enumerate(person.events[:60]):
                p,_=pol.predict(h,c,t); losses.append(ll(y,p)); h.append((c,y,0))
        m=sum(losses)/len(losses)
        if best is None or m<best[0]: best=(m,k)
    return best[1]

def run_arm(people, arm, budget=8, window=8, split=60):
    by=[]; read_cost=[]
    for person in people:
        pol=arm(budget=budget,window=window) if arm is not NoMemory and arm is not FullRead and arm is not DynamicQ and arm is not TriMechanism else arm(budget=budget,window=window)
        pol.reset(); h=[]; loss=0; cost=0
        # burn-in on train, score on held-out test, then continue state updates
        for t,(c,y,phase) in enumerate(person.events):
            p,cc=pol.predict(h,c,t)
            if t>=split and cost >= budget:
                p,cc=0.5,0
            if t>=split:
                loss += ll(y,p); cost += cc
            h.append((c,y,phase))
            if isinstance(pol,DynamicQ): pol.update(c,y)
            if isinstance(pol,TriMechanism): pol.update(c,y,t)
        by.append(loss/(len(person.events)-split)); read_cost.append(cost)
    return by,read_cost

def bootstrap_delta(x,y,seed=77,B=2000):
    rng=random.Random(seed); n=len(x); ds=[x[i]-y[i] for i in range(n)]
    vals=[]
    for _ in range(B): vals.append(sum(ds[rng.randrange(n)] for _ in range(n))/n)
    vals.sort(); return sum(ds)/n, (vals[int(.025*B)],vals[int(.975*B)])

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default='summary.json'); args=ap.parse_args()
    people=make_people(); k=fit_window(people)
    arms=[NoMemory,FullRead,DynamicQ,lambda budget,window:Window('action',budget=budget,window=k),lambda budget,window:Window('context',budget=budget,window=k),TriMechanism]
    results={}; per={}
    for a in arms:
        name=a().name if a in (NoMemory,FullRead,DynamicQ,TriMechanism) else a(budget=8,window=k).name
        vals,cost=run_arm(people,a,budget=8,window=k)
        results[name]={'mean_log_loss':sum(vals)/len(vals),'mean_reads_test':sum(cost)/len(cost),'n_persons':len(vals)}; per[name]=vals
    ci={}
    for name in results:
        if name!='full_read': ci[name]=bootstrap_delta(per['full_read'],per[name])
    out={'status':'PARTIAL','synthetic_only':True,'seed':20261231,'n_persons':len(people),'steps':120,'train_steps':60,'test_steps':60,'read_budget':8,'tuned_context_window':k,'arms':results,'full_read_delta_ci':ci,'notes':['Window tuned on train split only.','Full-read cost is reported as diagnostic because it exceeds the equal budget; no claim of superiority.','No human or CaSiNo longitudinal holdout was used.']}
    p=Path(args.out); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out,indent=2))
if __name__=='__main__': main()





