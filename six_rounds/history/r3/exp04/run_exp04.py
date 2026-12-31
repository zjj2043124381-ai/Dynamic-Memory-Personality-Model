"""Triple-holdout synthetic comparison.
Participant, time, and source splits are explicit. All results remain PARTIAL/synthetic_only.
"""
from __future__ import annotations
import json, math, random, statistics
from pathlib import Path

SEEDS=[20270141,20270142,20270143]
BUDGET=8
TRAIN_PERSONS=60
TEST_PERSONS=60
STEPS=160
CALIBRATION_STEPS=80
HELDOUT_SOURCE=2

def sigmoid(x):
    x=max(-30,min(30,x)); return 1/(1+math.exp(-x))

def logloss(y,p):
    p=max(1e-8,min(1-1e-8,p)); return -(y*math.log(p)+(1-y)*math.log(1-p))

def make_people(seed,n=120,steps=STEPS):
    rng=random.Random(seed); people=[]
    for pid in range(n):
        bias=rng.uniform(-1.0,1.0); phase=rng.randrange(steps//3,steps*2//3)
        context_shift=rng.choice([-0.8,-0.3,0.3,0.8]); rows=[]
        for t in range(steps):
            c=rng.randrange(3); source=rng.randrange(3)
            drift=0.9 if t<phase else -0.75
            source_effect=(source-1)*0.12
            context_effect=drift*(1.0 if c==(pid+t)%3 else -0.4)
            logit=bias+context_effect+context_shift*(c-1)+source_effect+rng.gauss(0,0.25)
            y=1 if rng.random()<sigmoid(logit) else 0
            rows.append((c,y,phase,source))
        people.append(rows)
    return people

class Policy:
    def __init__(self,budget=BUDGET,window=8): self.budget=budget; self.window=window
    def reset(self): pass
    def predict(self,h,c,t,source): return 0.5,0
    def update(self,c,y,t,source): pass

class NoMemory(Policy): pass
class EqualFullRead(Policy):
    def predict(self,h,c,t,source):
        vals=[y for cc,y,_,_ in h if cc==c]
        if not vals: vals=[y for _,y,_,_ in h]
        return ((sum(vals)+1)/(len(vals)+2) if vals else 0.5),1
class OnlineQ(Policy):
    def reset(self): self.q={}
    def predict(self,h,c,t,source): return self.q.get(c,0.5),1
    def update(self,c,y,t,source):
        q=self.q.get(c,0.5); self.q[c]=q+0.15*(y-q)
class ActionWindow(Policy):
    def predict(self,h,c,t,source):
        hh=h[-self.window:]; vals=[y for _,y,_,_ in hh]
        return ((sum(vals)+1)/(len(vals)+2) if vals else 0.5), min(1,len(hh))
class DynamicPauseRestore(Policy):
    def reset(self): self.stable={}; self.recent=[]; self.active={}
    def predict(self,h,c,t,source):
        rec=[y for cc,y,_,_ in self.recent[-8:] if cc==c]; stable=self.stable.get(c,0.5)
        if not rec: return stable,0
        local=sum(rec)/len(rec); disagreement=abs(local-stable)
        active=self.active.get(c,True)
        if not active:
            if len(rec)>=2 and abs(rec[-1]-rec[-2])<0.5 and disagreement>0.15: self.active[c]=True
            else: return stable,0
        trust=min(0.85,0.35+0.08*len(rec)); return (1-trust)*stable+trust*local,1
    def update(self,c,y,t,source):
        self.recent.append((c,y,t,source)); prev=self.stable.get(c,0.5)
        rec=[yy for cc,yy,_,_ in self.recent[-4:] if cc==c]
        if len(rec)>=3:
            local=sum(rec)/len(rec)
            if abs(local-prev)>0.35: self.active[c]=False
            elif self.active.get(c,True): self.stable[c]=0.8*prev+0.2*local

def fit_window(train_people):
    best=(1e9,4)
    for w in (2,4,8,12,16):
        losses=[]
        for rows in train_people:
            h=[]
            for c,y,_,_ in rows[:CALIBRATION_STEPS]:
                vals=[yy for _,yy,_,_ in h[-w:]]; p=(sum(vals)+1)/(len(vals)+2) if vals else 0.5
                losses.append(logloss(y,p)); h.append((c,y,0,0))
        m=sum(losses)/len(losses)
        if m<best[0]: best=(m,w)
    return best[1]

def run_arm(people,factory,window):
    by=[]; costs=[]
    for rows in people:
        pol=factory(window); pol.reset(); h=[]; loss=0; cost=0; n=0
        for t,(c,y,phase,source) in enumerate(rows):
            p,cc=pol.predict(h,c,t,source)
            if t>=CALIBRATION_STEPS and source==HELDOUT_SOURCE:
                if cost>=BUDGET: p,cc=0.5,0
                loss+=logloss(y,p); cost+=cc; n+=1
            h.append((c,y,phase,source)); pol.update(c,y,t,source)
        by.append(loss/n if n else float('nan')); costs.append(cost)
    return by,costs

def bootstrap_ci(deltas,seed=91,B=1000):
    rng=random.Random(seed); n=len(deltas); vals=[]
    for _ in range(B): vals.append(sum(deltas[rng.randrange(n)] for _ in range(n))/n)
    vals.sort(); return sum(deltas)/n,(vals[int(.025*B)],vals[int(.975*B)])

def run_seed(seed):
    people=make_people(seed); train=people[:TRAIN_PERSONS]; test=people[TRAIN_PERSONS:]
    w=fit_window(train)
    arms={'no_memory':lambda _:NoMemory(BUDGET,w),'full_read_equal_budget':lambda _:EqualFullRead(BUDGET,w),'online_q':lambda _:OnlineQ(BUDGET,w),'action_window':lambda _:ActionWindow(BUDGET,w),'dynamic_pause_restore':lambda _:DynamicPauseRestore(BUDGET,w)}
    results={}; per={}
    for name,f in arms.items():
        vals,cost=run_arm(test,f,w); per[name]=vals
        results[name]={'mean_log_loss':sum(vals)/len(vals),'mean_reads':sum(cost)/len(cost),'n_persons':len(vals)}
    ci={}
    for name in results:
        if name!='full_read_equal_budget':
            deltas=[per['full_read_equal_budget'][i]-per[name][i] for i in range(len(test))]; ci[name]=bootstrap_ci(deltas,seed+17)
    return {'seed':seed,'window':w,'heldout_source':HELDOUT_SOURCE,'results':results,'ci_vs_full_read_equal_budget':ci}

def main():
    runs=[run_seed(s) for s in SEEDS]; agg={}
    for name in runs[0]['results']:
        vals=[r['results'][name]['mean_log_loss'] for r in runs]; reads=[r['results'][name]['mean_reads'] for r in runs]
        agg[name]={'mean_log_loss':sum(vals)/len(vals),'between_seed_sd':statistics.pstdev(vals),'mean_reads':sum(reads)/len(reads)}
    out={'status':'PARTIAL','synthetic_only':True,'seed_list':SEEDS,'train_persons':TRAIN_PERSONS,'test_persons':TEST_PERSONS,'steps':STEPS,'calibration_steps':CALIBRATION_STEPS,'heldout_source':HELDOUT_SOURCE,'read_budget':BUDGET,'arms':agg,'per_seed':runs,'notes':['Participant split is strict: first 60 train, last 60 test.','Time split is strict: calibration first 80, evaluation after 80.','Source split is strict: scores use only source=2 events, excluded from tuning.','Synthetic only. No human longitudinal causal evidence or personality identification.']}
    Path('results.json').write_text(json.dumps(out,indent=2),encoding='utf-8'); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
