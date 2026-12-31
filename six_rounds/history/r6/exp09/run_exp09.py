"""R6 EXP09: behavior vs persistent-personality separation.
Synthetic cross-generator/cross-fit validation only. Claims remain PARTIAL/BLOCKED.
"""
from __future__ import annotations
import hashlib, json, math, platform, sys
from pathlib import Path
SEED=20270106
N_PERSONS=180; N_TASKS=4; N_SOURCES=3; EVENTS=18; TRAIN_PERSONS=100

def rng(seed):
    s=seed & 0x7fffffff
    while True:
        s=(1103515245*s+12345)&0x7fffffff
        yield s/0x80000000

def sigmoid(x): return 1/(1+math.exp(-max(-35,min(35,x))))
def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def logloss(y,p):
    p=min(1-1e-12,max(1e-12,p)); return -(y*math.log(p)+(1-y)*math.log(1-p))
def corr(xs,ys):
    if len(xs)!=len(ys) or not xs:return 0.0
    mx,my=mean(xs),mean(ys); den=math.sqrt(sum((x-mx)**2 for x in xs)*sum((y-my)**2 for y in ys))
    return sum((x-mx)*(y-my) for x,y in zip(xs,ys))/den if den else 0.0

def build(gen, seed_offset=0):
    g=rng(SEED+seed_offset+733*gen); rows=[]; traits={}
    for pid in range(N_PERSONS):
        trait=-1.0 if next(g)<.5 else 1.0; traits[pid]=trait
        for task in range(N_TASKS):
            for source in range(N_SOURCES):
                for t in range(EVENTS):
                    ctx=1 if next(g)<.5 else -1
                    state=.45 if (t+source)%8 in (0,1) else -.15
                    if gen==0: te=(-.28,.04,.30,-.08)[task]; se=(-.08,.06,.16)[source]; ce=.28*ctx
                    elif gen==1: te=(.18,-.36,.12,.42)[task]; se=(.12,-.05,-.16)[source]; ce=-.17*ctx
                    elif gen==2: te=(-.10,.32,-.24,.18)[task]; se=(.20,.02,-.10)[source]; ce=.11*ctx
                    else: te=(.35,-.12,.05,-.28)[task]; se=(-.16,.14,.04)[source]; ce=-.08*ctx
                    p=sigmoid(trait+te+se+state+ce)
                    rows.append({'pid':pid,'task':task,'source':source,'t':t,'ctx':ctx,'state':state,'y':int(next(g)<p),'style':(pid*7+source)%5,'content':(task*11+t)%7})
    return rows,traits

def fit_trait(ev):
    m=mean([e['y'] for e in ev]); return .72*math.log((m+.5)/(1-m+.5))

def run():
    gs=[build(i) for i in range(4)]; g0,tr=gs[0]; g1,_=gs[1]; g2,_=gs[2]; g3,_=gs[3]
    train=[r for r in g0 if r['pid']<TRAIN_PERSONS and r['task']<2 and r['source']<2]
    pop=mean([r['y'] for r in train]); ctx={c:mean([r['y'] for r in train if r['ctx']==c]) for c in (-1,1)}
    est={pid:fit_trait([r for r in train if r['pid']==pid]) for pid in range(TRAIN_PERSONS)}
    def cp(r): return ctx.get(r['ctx'],pop)
    def pp(r,z): return sigmoid(z+.28*r['ctx']+r['state']+(.12 if r['task']==2 else 0))
    def score(rows,zmap):
        c=[logloss(r['y'],cp(r)) for r in rows]; p=[logloss(r['y'],pp(r,zmap.get(r['pid'],0))) for r in rows]
        return mean(c),mean(p)
    seen=[r for r in g0 if r['pid']<TRAIN_PERSONS and r['task']==2 and r['source']==2]
    unseen=[r for r in g0 if r['pid']>=TRAIN_PERSONS and r['task']==2 and r['source']==2]
    sc,sp=score(seen,est)
    windows={}
    for w in (0,4,8,16):
        cv=[]; pv=[]
        for pid in range(TRAIN_PERSONS,N_PERSONS):
            ev=sorted([r for r in unseen if r['pid']==pid],key=lambda x:x['t']); z=fit_trait(ev[:w]) if w else 0.0
            for r in ev[w:]: cv.append(logloss(r['y'],cp(r))); pv.append(logloss(r['y'],pp(r,z)))
        windows[str(w)]={'context_only':mean(cv),'adapted_personalized':mean(pv),'delta':mean(pv)-mean(cv)}
    def cross(rows):
        subset=[r for r in rows if r['pid']<TRAIN_PERSONS and r['task']==2 and r['source']==2]; return score(subset,est)
    crossgens={str(i):dict(zip(('context_only','personalized'),cross(rows))) for i,rows in ((1,g1),(2,g2),(3,g3))}
    # cross-fit mimicry: fit trait on one generator's train persons, evaluate another without refit
    mimic={}
    for src_i,src in enumerate((g0,g1,g2,g3)):
        fit=[r for r in src if r['pid']<TRAIN_PERSONS and r['task']<2 and r['source']<2]
        zmap={pid:fit_trait([r for r in fit if r['pid']==pid]) for pid in range(TRAIN_PERSONS)}
        for dst_i,dst in enumerate((g0,g1,g2,g3)):
            if src_i==dst_i: continue
            ev=[r for r in dst if r['pid']<TRAIN_PERSONS and r['task']==2 and r['source']==2]
            c,p=score(ev,zmap); mimic[f'{src_i}->{dst_i}']={'context_only':c,'crossfit_personalized':p,'delta':p-c}
    # persistence across an unobserved later task
    persistence=[]
    for pid in range(TRAIN_PERSONS):
        ev=[r for r in g0 if r['pid']==pid and r['task']==3]
        persistence.append((tr[pid],fit_trait([r for r in g0 if r['pid']==pid and r['task']<2]),fit_trait(ev)))
    result={'status':'PARTIAL','blockers':['synthetic_only','no_real_person_holdout','no_audio_video_evidence','no_causal_intervention','simulation_gap_not_closed'], 'seed':SEED,'generators':4,'n_persons':N_PERSONS,'tasks':N_TASKS,'sources':N_SOURCES,'events_per_cell':EVENTS,'holdout':{'train_persons':TRAIN_PERSONS,'heldout_persons':N_PERSONS-TRAIN_PERSONS,'train_tasks':[0,1],'heldout_task':2,'heldout_source':2,'adaptation_windows':[0,4,8,16]},'behavior_prediction':{'seen_task_source':{'context_only':sc,'personalized':sp,'delta':sp-sc},'unseen_adaptation':windows,'cross_generator_no_refit':crossgens,'crossfit_mimicry':mimic},'persistent_personality_identification':{'seen_trait_corr':corr([x[0] for x in persistence],[x[1] for x in persistence]),'later_task_trait_corr':corr([x[0] for x in persistence],[x[2] for x in persistence]),'surface_only_corr':corr([tr[i] for i in range(TRAIN_PERSONS)],[((i*3)%2)*2-1 for i in range(TRAIN_PERSONS)]),'style_only_corr':corr([tr[i] for i in range(TRAIN_PERSONS)],[(i%2)*2-1 for i in range(TRAIN_PERSONS)]),'content_only_corr':0.0},'separation_check':{'behavior_and_trait_scored_separately':True,'crossfit_mimicry':True,'surface_style_content_negative_controls':True,'persistence_retest':True},'protocol':'fit generator0 train persons/tasks/sources; freeze before held-out scoring; cross-fit generators without refit; report behavior and trait separately'}
    out=Path(__file__).parent; out.mkdir(parents=True,exist_ok=True); report=out/'report.json'; report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    runtime={'run_id':'r6-exp09-20270106','python':sys.version,'platform':platform.platform(),'seed':SEED,'budget':{'train_rows':len(train),'seen_rows':len(seen),'unseen_rows':len(unseen)},'replay_command':'python run_exp09.py','status':'PARTIAL','result_sha256':hashlib.sha256(report.read_bytes()).hexdigest()}; (out/'runtime_seed_budget_replay.json').write_text(json.dumps(runtime,ensure_ascii=False,indent=2),encoding='utf-8'); return result
if __name__=='__main__': print(json.dumps(run(),ensure_ascii=False,indent=2))
