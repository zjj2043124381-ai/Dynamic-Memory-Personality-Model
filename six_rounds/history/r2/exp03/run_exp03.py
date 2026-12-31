"""Independent online Q-learning baseline with train/calibration/test separation.
Synthetic only. The Q policy updates after each observed outcome and is not the
frozen context-mean scorer used by r1/exp03. All hyperparameters are selected on
calibration steps, then fixed for the held-out test interval.
"""
from __future__ import annotations
import argparse, json, math, random, statistics, sys, platform
from pathlib import Path
from dataclasses import dataclass

SEED=20270102
@dataclass
class Person:
    pid:int
    events:list[tuple[int,int,int]]

def sigmoid(x):
    x=max(-30.0,min(30.0,x)); return 1/(1+math.exp(-x))

def make_people(n=96,steps=150,seed=SEED):
    rng=random.Random(seed); out=[]
    for i in range(n):
        bias=rng.uniform(-1.1,1.1); change=rng.randrange(55,95); drift=rng.choice([-1,1])
        ev=[]
        for t in range(steps):
            c=rng.randrange(3)
            phase=0 if t<change else 1
            sign=drift if phase==0 else -drift
            logit=bias + sign*(1.0 if c==(i+t)%3 else -0.4) + rng.gauss(0,.2)
            y=1 if rng.random()<sigmoid(logit) else 0
            ev.append((c,y,phase))
        out.append(Person(i,ev))
    return out

def logloss(y,p):
    p=max(1e-9,min(1-1e-9,p)); return -(y*math.log(p)+(1-y)*math.log(1-p))

class Policy:
    name='base'
    def __init__(self,budget=8,window=8,alpha=.2): self.budget=budget; self.window=window; self.alpha=alpha
    def reset(self): pass
    def predict(self,h,c,t): return .5,0
    def observe(self,c,y,t): pass

class NoMemory(Policy):
    name='no_memory'

class FullRead(Policy):
    name='full_read_equal_budget'
    def predict(self,h,c,t):
        vals=[y for cc,y,_ in h if cc==c]
        if not vals: vals=[y for _,y,_ in h]
        return (sum(vals)+1)/(len(vals)+2),1

class Window(Policy):
    def __init__(self,kind='context',**kw): super().__init__(**kw); self.kind=kind; self.name=f'{kind}_window'
    def predict(self,h,c,t):
        hh=h[-self.window:]
        vals=[y for cc,y,_ in hh if self.kind=='context' and cc==c]
        if self.kind=='action' or not vals: vals=[y for _,y,_ in hh]
        return ((sum(vals)+1)/(len(vals)+2) if vals else .5),1 if hh else 0

class OnlineQ(Policy):
    """Independent tabular Q update. q[c] is initialized at 0.5 and updated
    after every observed label using q <- q + alpha*(y-q)."""
    name='online_q'
    def reset(self): self.q={}; self.n={}
    def predict(self,h,c,t): return self.q.get(c,.5),1
    def observe(self,c,y,t):
        q=self.q.get(c,.5); self.q[c]=q+self.alpha*(y-q); self.n[c]=self.n.get(c,0)+1

class Tri(Policy):
    name='tri_mechanism'
    def reset(self): self.stable={}; self.recent=[]; self.episodic=[]
    def predict(self,h,c,t):
        stable=self.stable.get(c,.5); rec=[y for cc,y,_ in self.recent[-6:] if cc==c]; epi=[y for cc,y,_ in self.episodic[-24:] if cc==c]
        ev=(sum(rec)/len(rec) if rec else (sum(epi)/len(epi) if epi else stable)); trust=min(1,.35+.1*len(rec)+.04*len(epi)); use=bool(rec or epi)
        return ((1-trust)*stable+trust*ev if use else stable), int(use)
    def observe(self,c,y,t):
        self.recent.append((c,y,t)); self.episodic.append((c,y,t)); prev=self.stable.get(c,.5)
        same=[yy for cc,yy,_ in self.recent[-3:] if cc==c]
        if len(same)>=2 and (sum(same)==0 or sum(same)==len(same)): self.stable[c]=.7*prev+.3*y

def tune_alpha(people, alphas=(.05,.1,.2,.4,.8),train_end=60,cal_end=90):
    scores=[]
    for a in alphas:
        vals=[]
        for person in people:
            pol=OnlineQ(alpha=a); pol.reset(); h=[]
            for t,(c,y,_) in enumerate(person.events[:cal_end]):
                p,_=pol.predict(h,c,t)
                if t>=train_end: vals.append(logloss(y,p))
                h.append((c,y,0)); pol.observe(c,y,t)
        scores.append((sum(vals)/len(vals),a))
    scores.sort(); return scores[0][1],scores

def run_arm(people,kind,window=8,budget=8,train_end=60,cal_end=90):
    by=[]; costs=[]
    alpha=.2
    if kind=='online_q': alpha,_=tune_alpha(people,train_end=train_end,cal_end=cal_end)
    for person in people:
        if kind=='online_q': pol=OnlineQ(alpha=alpha,budget=budget,window=window)
        elif kind=='no_memory': pol=NoMemory(budget=budget,window=window)
        elif kind=='full_read_equal_budget': pol=FullRead(budget=budget,window=window)
        elif kind in ('action_window','context_window'): pol=Window('action' if kind.startswith('action') else 'context',budget=budget,window=window)
        elif kind=='tri_mechanism': pol=Tri(budget=budget,window=window)
        else: raise ValueError(kind)
        pol.reset(); h=[]; loss=0.; cost=0
        for t,(c,y,phase) in enumerate(person.events):
            p,cc=pol.predict(h,c,t)
            if t>=cal_end:
                if cost+cc>budget: p,cc=.5,0
                loss += logloss(y,p); cost += cc
            h.append((c,y,phase)); pol.observe(c,y,t)
        by.append(loss/(len(person.events)-cal_end)); costs.append(cost)
    return by,costs,alpha

def bootstrap_delta(x,y,seed=991,B=2000):
    rng=random.Random(seed); d=[a-b for a,b in zip(x,y)]; n=len(d); vals=[]
    for _ in range(B): vals.append(sum(d[rng.randrange(n)] for _ in range(n))/n)
    vals.sort(); return {'estimate':sum(d)/n,'ci95':[vals[int(.025*B)],vals[int(.975*B)]],'n_persons':n,'bootstrap_seed':seed,'B':B}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default='summary.json'); args=ap.parse_args()
    people=make_people(); kinds=['no_memory','full_read_equal_budget','online_q','action_window','context_window','tri_mechanism']; results={}; per={}; costs={}; chosen={}
    for k in kinds:
        vals,c,alpha=run_arm(people,k); per[k]=vals; costs[k]=c; chosen[k]={'alpha':alpha}
        results[k]={'mean_log_loss':sum(vals)/len(vals),'mean_reads_test':sum(c)/len(c),'n_persons':len(vals)}
    ci={k:bootstrap_delta(per['online_q'],per[k]) for k in kinds if k!='online_q'}
    out={'status':'PARTIAL','synthetic_only':True,'seed':SEED,'n_persons':len(people),'steps':150,'train_steps':60,'calibration_steps':30,'test_steps':60,'read_budget':8,'hyperparameters_fixed_after_calibration':True,'arms':results,'per_arm_costs':{k:{'min':min(v),'max':max(v),'mean':sum(v)/len(v)} for k,v in costs.items()},'chosen':chosen,'online_q_vs_other_logloss_delta_ci':ci,'protocol':{'train_range':[0,59],'calibration_range':[60,89],'test_range':[90,149],'person_holdout':'not applicable synthetic time split','update_order':'predict then observe, no test label used before prediction'},'notes':['online_q uses alpha update q <- q + alpha*(y-q), unlike r1 frozen context mean','window length and alpha selected only on calibration interval','no human/CaSiNo longitudinal holdout; all claims synthetic and PARTIAL']}
    p=Path(args.out); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(out,indent=2),encoding='utf-8')
    ledger={'python':sys.version,'platform':platform.platform(),'seed':SEED,'budget':8,'command':'python run_exp03.py','result_file':str(p),'result_sha256':None}
    import hashlib; ledger['result_sha256']=hashlib.sha256(p.read_bytes()).hexdigest(); Path(p.parent/'runtime_seed_budget_replay.json').write_text(json.dumps(ledger,indent=2),encoding='utf-8')
    print(json.dumps(out,indent=2))

if __name__=='__main__': main()
