import math, numpy as np

def sig(x): return 1/(1+math.exp(-x))
def sim(n=256,T=160,seed=1):
 r=np.random.default_rng(seed); h=r.normal(0,.8,n); k=r.normal(0,.9,n); z=np.zeros(n); c=np.zeros((n,T),dtype=int); y=np.zeros((n,T),int); p=np.zeros((n,T))
 for t in range(T):
  if t: c[:,t]=c[:,t-1]; c[:,t]=np.where(r.random(n)<.05,1-c[:,t],c[:,t])
  z=.8*z+r.normal(0,.5,n)
  logit=h+(1-2*c[:,t])*k+z
  p[:,t]=1/(1+np.exp(-logit)); y[:,t]=r.binomial(1,p[:,t])
 return c,y,p

def pred(c,y,model):
 n,T=y.shape; ll=np.zeros(n); br=np.zeros(n); H=np.zeros(n);E=np.zeros(n);R=np.zeros(n);D=np.zeros(n); win=[]
 for t in range(T):
  s=1-2*c[:,t]
  if model=='full': logit=H+s*E+R
  elif model=='noH': logit=s*E+R
  elif model=='noE': logit=H+R
  elif model=='noR': logit=H+s*E
  elif model=='H': logit=H
  elif model=='E': logit=s*E
  elif model=='R': logit=R
  elif model=='dyn': logit=D
  elif model=='win': logit=np.mean(win,axis=0)*1.5 if win else 0
  p=1/(1+np.exp(-logit)); yy=y[:,t]; ll += -(yy*np.log(np.clip(p,1e-8,1-1e-8))+(1-yy)*np.log(np.clip(1-p,1e-8,1-1e-8))); br += (p-yy)**2
  sign=2*yy-1; H=.03*sign+.97*H; E=.08*(s*sign)+.92*E; R=.35*sign+.65*R; D=.16*sign+.84*D
  win.append(sign)
  if len(win)>3: win.pop(0)
 return ll/T, br/T
c,y,p=sim()
for m in ['full','noH','noE','noR','H','E','R','dyn','win']:
 a,b=pred(c,y,m); print(m,a.mean(),b.mean())
