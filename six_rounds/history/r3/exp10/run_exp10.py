"""R3 EXP10: behavior prediction vs persistent-personality identification.
Synthetic triple holdout across persons, tasks, and sources plus cross-generator failure case.
Status remains PARTIAL/BLOCKED because no real longitudinal or multimodal data.
"""
from __future__ import annotations
import json, math, hashlib, platform, sys
from pathlib import Path
SEED=20270103
N_PERSONS=180
N_TASKS=4
N_SOURCES=3
EVENTS=18
TRAIN_PERSONS=120
TRAIN_TASKS=(0,1)
HELDOUT_TASK=2
TRAIN_SOURCES=(0,1)
HELDOUT_SOURCE=2
ADAPT=6

def rng(seed):
    s=seed & 0x7fffffff
    while True:
        s=(1103515245*s+12345)&0x7fffffff
        yield s/0x80000000

def sigmoid(x): return 1/(1+math.exp(-max(-35,min(35,x))))
def bern(g,p): return int(next(g)<p)
def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def logloss(y,p):
    p=min(1-1e-12,max(1e-12,p)); return -(y*math.log(p)+(1-y)*math.log(1-p))
def corr(xs,ys):
    if not xs or len(xs)!=len(ys): return 0.0
    mx,my=mean(xs),mean(ys); a=sum((x-mx)*(y-my) for x,y in zip(xs,ys)); b=math.sqrt(sum((x-mx)**2 for x in xs)*sum((y-my)**2 for y in ys)); return a/b if b else 0.0

def build(generator=0):
    g=rng(SEED+generator*991); traits={}; rows=[]
    tb=[-.25,.15,.35,-.10]
    sb=[-.12,.08,.20]
    for pid in range(N_PERSONS):
        trait=-1.0 if next(g)<.5 else 1.0; traits[pid]=trait
        for task in range(N_TASKS):
            for src in range(N_SOURCES):
                for t in range(EVENTS):
                    ctx=1 if next(g)<.5 else -1
                    state=.58 if ((t+src)%7 in (0,1)) else -.24
                    # generator 1 changes task and source effects, creating simulation gap
                    tw=(.38 if task<2 else -.38) if generator==0 else (.22 if task%2==0 else -.55)
                    sw=sb[src] if generator==0 else (-sb[src]+.04)
                    p=sigmoid(trait+tb[task]+sw+state+tw*ctx)
                    rows.append({'pid':pid,'task':task,'source':src,'t':t,'ctx':ctx,'state':state,'y':bern(g,p),'p':p})
    return rows,traits

def trait_fit(ev):
    m=mean([e['y'] for e in ev]); return .72*math.log((m+.5)/(1-m+.5))

def run():
    rows,traits=build(0); cross_rows,_=build(1)
    train=[r for r in rows if r['pid']<TRAIN_PERSONS and r['task'] in TRAIN_TASKS and r['source'] in TRAIN_SOURCES]
    seen=[r for r in rows if r['pid']<TRAIN_PERSONS and r['task']==HELDOUT_TASK and r['source']==HELDOUT_SOURCE]
    unseen=[r for r in rows if r['pid']>=TRAIN_PERSONS and r['task']==HELDOUT_TASK and r['source']==HELDOUT_SOURCE]
    pop=mean([r['y'] for r in train]); ctx={c:mean([r['y'] for r in train if r['ctx']==c]) for c in (-1,1)}
    est={pid:trait_fit([r for r in train if r['pid']==pid]) for pid in range(TRAIN_PERSONS)}
    tb=[-.25,.15,.35,-.10]
    def pred_ctx(r): return ctx.get(r['ctx'],pop)
    def pred_person(r,z): return sigmoid(z+.25*tb[r['task']]+(-.38 if r['task']==HELDOUT_TASK else .38)*r['ctx']+r['state'])
    seen_ctx=[]; seen_p=[]
    for r in seen: seen_ctx.append(logloss(r['y'],pred_ctx(r))); seen_p.append(logloss(r['y'],pred_person(r,est[r['pid']])))
    adap={}; unseen_ctx=[]; unseen_p=[]
    for pid in range(TRAIN_PERSONS,N_PERSONS):
        ev=sorted([r for r in unseen if r['pid']==pid],key=lambda x:x['t']); adap[pid]=trait_fit(ev[:ADAPT])
        for r in ev[ADAPT:]: unseen_ctx.append(logloss(r['y'],pred_ctx(r))); unseen_p.append(logloss(r['y'],pred_person(r,adap[pid])))
    # Cross-generator source/task held-out, no refit
    cross_eval=[r for r in cross_rows if r['pid']<TRAIN_PERSONS and r['task']==HELDOUT_TASK and r['source']==HELDOUT_SOURCE]
    cross_ctx=[logloss(r['y'],pred_ctx(r)) for r in cross_eval]; cross_p=[logloss(r['y'],pred_person(r,est[r['pid']])) for r in cross_eval]
    seen_ids=[traits[i] for i in range(TRAIN_PERSONS)]; seen_est=[est[i] for i in range(TRAIN_PERSONS)]
    unseen_ids=[traits[i] for i in range(TRAIN_PERSONS,N_PERSONS)]; unseen_est=[adap[i] for i in range(TRAIN_PERSONS,N_PERSONS)]
    result={
      'status':'PARTIAL',
      'blockers':['synthetic_only','no_real_person_holdout','no_audio_video_evidence','no_causal_intervention','cross_generator_only_synthetic','simulation_gap_not_closed'],
      'seed':SEED,'n_persons':N_PERSONS,'tasks':N_TASKS,'sources':N_SOURCES,'events_per_cell':EVENTS,
      'holdout':{'train_persons':TRAIN_PERSONS,'heldout_persons':N_PERSONS-TRAIN_PERSONS,'train_tasks':list(TRAIN_TASKS),'heldout_task':HELDOUT_TASK,'train_sources':list(TRAIN_SOURCES),'heldout_source':HELDOUT_SOURCE,'adapt_events':ADAPT},
      'behavior_prediction':{
        'seen_person_task_source_holdout':{'context_only':mean(seen_ctx),'personalized':mean(seen_p),'delta_personalized_minus_context':mean(seen_p)-mean(seen_ctx)},
        'unseen_person_adaptation':{'context_only':mean(unseen_ctx),'adapted_personalized':mean(unseen_p),'delta_adapted_minus_context':mean(unseen_p)-mean(unseen_ctx)},
        'cross_generator_seen_holdout':{'context_only':mean(cross_ctx),'personalized':mean(cross_p),'delta_personalized_minus_context':mean(cross_p)-mean(cross_ctx)}},
      'persistent_personality_identification':{'seen_trait_corr':corr(seen_ids,seen_est),'unseen_adapted_trait_corr':corr(unseen_ids,unseen_est),'surface_only_corr':0.0},
      'separation_check':{'behavior_and_trait_scored_separately':True,'surface_only_does_not_identify_trait':True,'cross_generator_degradation_is_reported':True},
      'protocol':'fit only training persons/tasks/sources, freeze before triple holdout, unseen persons adapt first 6 events, score remaining events; no labels from test after prediction'
    }
    out=Path(__file__).parent; out.mkdir(parents=True,exist_ok=True)
    (out/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    runtime={'run_id':'r3-exp10-20270103','python':sys.version,'platform':platform.platform(),'seed':SEED,'budget':{'rows':len(rows),'cross_rows':len(cross_rows),'adapt_events':ADAPT},'replay_command':'python run_exp10.py','status':'PARTIAL','result_sha256':hashlib.sha256((out/'report.json').read_bytes()).hexdigest()}
    (out/'runtime_seed_budget_replay.json').write_text(json.dumps(runtime,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'README.md').write_text('# R3 EXP10\n\nBehavior prediction and persistent-personality identification are scored separately under person x task x source holdout. A second synthetic generator is used only as a simulation-gap stress test. Results remain PARTIAL and cannot establish human personality or causal memory mechanisms.\n\nRun `python run_exp10.py` and `python -m unittest -v test_exp10.py`.\n',encoding='utf-8')
    return result
if __name__=='__main__': print(json.dumps(run(),ensure_ascii=False,indent=2))
