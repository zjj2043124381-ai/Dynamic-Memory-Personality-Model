import numpy as np
exec(open(r'inputs/r4\exp03\_tmp_test.py').read().split("c,y,p=sim()",1)[0])

def pred2(c,y,m,ah=.03,ae=.08,ar=.35,ad=.16,sh=1,se=1,sr=1,sd=1,scale_w=1.5):
 n,T=y.shape; ll=np.zeros(n); H=np.zeros(n);E=np.zeros(n);R=np.zeros(n);D=np.zeros(n); win=[]
 for t in range(T):
  s=1-2*c[:,t]
  if m=='full': logit=sh*H+se*s*E+sr*R
  elif m=='noH': logit=se*s*E+sr*R
  elif m=='noE': logit=sh*H+sr*R
  elif m=='noR': logit=sh*H+se*s*E
  elif m=='H': logit=sh*H
  elif m=='E': logit=se*s*E
  elif m=='R': logit=sr*R
  elif m=='dyn': logit=sd*D
  elif m=='win': logit=np.mean(win,axis=0)*scale_w if win else 0
  p=1/(1+np.exp(-logit)); yy=y[:,t]; ll+=-(yy*np.log(np.clip(p,1e-8,1-1e-8))+(1-yy)*np.log(np.clip(1-p,1e-8,1-1e-8)))
  sign=2*yy-1; H=ah*sign+(1-ah)*H; E=ae*(s*sign)+(1-ae)*E; R=ar*sign+(1-ar)*R; D=ad*sign+(1-ad)*D
  win.append(sign)
  if len(win)>3: win.pop(0)
 return ll/T

for cfg in [(.01,.08,.35,.16,.9,1,.5,1,1.5),(.03,.08,.25,.16,.8,1,.6,1,1.5),(.02,.04,.25,.16,1,1,.5,1,1.2),(.01,.02,.5,.16,1,1,.6,1,1.2),(.02,.12,.45,.16,.8,1,.4,1,1.2)]:
 vals={m:[] for m in ['full','noH','noE','noR','H','E','R','dyn','win']}
 for seed in range(20):
  c,y,_=sim(n=256,T=160,seed=seed+11)
  for m in vals: vals[m].append(pred2(c,y,m,*cfg).mean())
 print('cfg',cfg)
 print({m:round(float(np.mean(v)),5) for m,v in vals.items()})
