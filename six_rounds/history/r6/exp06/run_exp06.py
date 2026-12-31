"""R6 EXP06 cross-generator environment/user drift experiment."""
from __future__ import annotations
import hashlib,json,math,platform,random,sys
from pathlib import Path
OUT=Path(__file__).resolve().parent
SEED=20270106; N_USERS=120; STEPS=100; CALIBRATION=30; READ_BUDGET=12
GENERATORS={
 "A":{"base":1.0,"ctx":.35,"env":.8,"user":1.0},
 "B":{"base":.8,"ctx":.55,"env":.6,"user":1.2},
 "C":{"base":1.2,"ctx":.20,"env":1.0,"user":.7},
 "D":{"base":.6,"ctx":.70,"env":.9,"user":1.4},
}
def sigmoid(x): return 1/(1+math.exp(-max(-20,min(20,x))))
def logloss(p,y):
 p=min(1-1e-9,max(1e-9,p)); return -(y*math.log(p)+(1-y)*math.log(1-p))
def make_stream(rng,spec,env_shift,user_shift):
 users=[]
 for uid in range(N_USERS):
  base=spec['base']*rng.uniform(-1.2,1.2)
  ed=rng.choice([-spec['env'],spec['env']]) if env_shift else 0.0
  ud=rng.choice([-spec['user'],spec['user']]) if user_shift else 0.0
  rows=[]
  for t in range(STEPS):
   c=rng.gauss(0,.55); e=ed if env_shift and t>=STEPS//2 else 0; u=ud if user_shift and t>=STEPS//2 else 0
   y=int(rng.random()<sigmoid(base+e+u+spec['ctx']*c))
   rows.append({'t':t,'context':c,'y':y,'_env_shift':bool(env_shift and t>=STEPS//2),'_user_shift':bool(user_shift and t>=STEPS//2)})
  users.append({'uid':uid,'rows':rows})
 return users
class DynamicPolicy:
 def __init__(self,seed):
  self.rng=random.Random(seed); self.memory=.5; self.trust=.5; self.active=True; self.cooldown=0; self.recent=[]; self.reads=self.writes=self.recovers=self.suppressed=0
 def predict(self,c):
  cp=sigmoid(.35*c)
  if self.active and self.reads<READ_BUDGET:
   self.reads+=1; return self.trust*self.memory+(1-self.trust)*cp
  self.suppressed+=1; return cp
 def observe(self,c,y):
  cp=sigmoid(.35*c); self.recent.append(abs(y-cp)); self.recent=self.recent[-6:]
  if len(self.recent)<3: return
  a=sum(self.recent[-3:])/3
  if a>.58: self.trust=max(.08,self.trust-.14); self.active=False; self.cooldown=2
  elif not self.active and self.cooldown>0: self.cooldown-=1
  elif not self.active and a<.35: self.active=True; self.trust=min(.8,self.trust+.12); self.recovers+=1
  if a<.42:
   old=self.memory; self.memory=.85*old+.15*(.7*y+.3*cp)
   if abs(self.memory-old)>.01:self.writes+=1
def run_arm(rows,arm,seed):
 test=[]; cal=[]; reads=writes=recovers=suppressed=0
 for user in rows:
  bm=sum(r['y'] for r in user['rows'][:CALIBRATION])/CALIBRATION; q=bm; pol=DynamicPolicy(seed+user['uid']); pol.memory=bm
  for r in user['rows']:
   t,c,y=r['t'],r['context'],r['y']
   if arm=='no_memory': p=sigmoid(.35*c)
   elif arm=='full_read': reads+=1; p=.5*bm+.5*sigmoid(.35*c)
   elif arm=='online_q': p=q; q+=.12*(y-q) if t>=CALIBRATION else 0
   else:
    p=pol.predict(c)
    if t>=CALIBRATION: pol.observe(c,y)
   (test if t>=CALIBRATION else cal).append(logloss(p,y))
  reads+=pol.reads; writes+=pol.writes; recovers+=pol.recovers; suppressed+=pol.suppressed
 return {'test_logloss':sum(test)/len(test),'calibration_logloss':sum(cal)/len(cal),'reads':reads,'writes':writes,'recovers':recovers,'suppressed':suppressed}
def run():
 arms=['no_memory','full_read','online_q','dynamic_separated']; conds=[(False,False,'stable'),(True,False,'environment_change'),(False,True,'user_change'),(True,True,'both_changes')]; results={}
 for gi,(gn,sp) in enumerate(GENERATORS.items()):
  results[gn]={'spec':sp,'conditions':{}}
  for ci,(es,us,label) in enumerate(conds):
   rows=make_stream(random.Random(SEED+gi*100+ci),sp,es,us)
   results[gn]['conditions'][label]={'env_shift':es,'user_shift':us,'arms':{a:run_arm(rows,a,SEED+gi*1000+ci*10+ai) for ai,a in enumerate(arms)}}
 report={'experiment':'r6_exp06_environment_user_cross_generator','seed':SEED,'n_users':N_USERS,'steps':STEPS,'calibration_steps':CALIBRATION,'read_budget':READ_BUDGET,'generators':list(GENERATORS),'arms':arms,'results':results,'status':'PARTIAL','evidence':'synthetic_only','blockers':['no_real_longitudinal_data','no_causal_intervention','no_external_holdout','drift_labels_posthoc_only','no_live_model_or_billing_evidence'],'policy_observes':['context','outcome','own_memory_state','budget'],'policy_does_not_observe':['env_shift','user_shift','truth_state'],'runtime':{'python':sys.version,'platform':platform.platform()}}
 (OUT/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); (OUT/'sha256.txt').write_text(hashlib.sha256((OUT/'results.json').read_bytes()).hexdigest()+'\n',encoding='utf-8'); return report
if __name__=='__main__': print(json.dumps(run(),indent=2))
