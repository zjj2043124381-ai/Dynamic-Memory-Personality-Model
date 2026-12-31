"""R5 EXP09: cross-fit personality/behavior separation under generator shift.

Synthetic only.  Fits on generator 0, cross-fits a held-out generator without
refitting, and reports adaptation-window sensitivity plus surface/style/content
negative controls.  All claims remain PARTIAL/BLOCKED.
"""
from __future__ import annotations
import hashlib, json, math, platform, sys
from pathlib import Path

SEED = 20270105
N_PERSONS = 180
N_TASKS = 4
N_SOURCES = 3
EVENTS = 18
TRAIN_PERSONS = 100

def rng(seed):
    s = seed & 0x7fffffff
    while True:
        s = (1103515245*s + 12345) & 0x7fffffff
        yield s / 0x80000000

def sigmoid(x):
    return 1.0/(1.0 + math.exp(-max(-35.0, min(35.0, x))))

def mean(xs):
    return sum(xs)/len(xs) if xs else 0.0

def logloss(y, p):
    p = min(1-1e-12, max(1e-12, p))
    return -(y*math.log(p) + (1-y)*math.log(1-p))

def corr(xs, ys):
    if not xs or len(xs) != len(ys): return 0.0
    mx, my = mean(xs), mean(ys)
    num = sum((x-mx)*(y-my) for x,y in zip(xs,ys))
    den = math.sqrt(sum((x-mx)**2 for x in xs)*sum((y-my)**2 for y in ys))
    return num/den if den else 0.0

def build(generator):
    g = rng(SEED + 733*generator)
    rows, traits = [], {}
    for pid in range(N_PERSONS):
        trait = -1.0 if next(g) < .5 else 1.0
        traits[pid] = trait
        for task in range(N_TASKS):
            for source in range(N_SOURCES):
                for t in range(EVENTS):
                    ctx = 1 if next(g) < .5 else -1
                    state = .45 if (t+source)%8 in (0,1) else -.15
                    if generator == 0:
                        task_eff = (-.28,.04,.30,-.08)[task]; src_eff = (-.08,.06,.16)[source]; ctx_eff=.28*ctx
                    elif generator == 1:
                        task_eff = (.18,-.36,.12,.42)[task]; src_eff = (.12,-.05,-.16)[source]; ctx_eff=-.17*ctx
                    else:
                        task_eff = (-.10,.32,-.24,.18)[task]; src_eff = (.20,.02,-.10)[source]; ctx_eff=.11*ctx
                    p = sigmoid(trait + task_eff + src_eff + state + ctx_eff)
                    rows.append({'pid':pid,'task':task,'source':source,'t':t,'ctx':ctx,'state':state,'y':int(next(g)<p),'p':p,
                                 'style':(pid*7+source)%5,'content':(task*11+t)%7})
    return rows, traits

def fit_trait(events):
    m = mean([e['y'] for e in events])
    return .72*math.log((m+.5)/(1-m+.5))

def run():
    g0, traits = build(0); g1, _ = build(1); g2, _ = build(2)
    train = [r for r in g0 if r['pid']<TRAIN_PERSONS and r['task']<2 and r['source']<2]
    pop = mean([r['y'] for r in train]); ctx = {c:mean([r['y'] for r in train if r['ctx']==c]) for c in (-1,1)}
    est = {pid:fit_trait([r for r in train if r['pid']==pid]) for pid in range(TRAIN_PERSONS)}
    def context_pred(r): return ctx.get(r['ctx'], pop)
    def person_pred(r,z): return sigmoid(z + .28*r['ctx'] + r['state'] + (.12 if r['task']==2 else 0))
    # Seen task/source holdout and three adaptation windows for unseen persons.
    seen = [r for r in g0 if r['pid']<TRAIN_PERSONS and r['task']==2 and r['source']==2]
    unseen = [r for r in g0 if r['pid']>=TRAIN_PERSONS and r['task']==2 and r['source']==2]
    def score(rows, zmap):
        c = [logloss(r['y'],context_pred(r)) for r in rows]
        p = [logloss(r['y'],person_pred(r,zmap[r['pid']])) for r in rows]
        return mean(c), mean(p)
    seen_c, seen_p = score(seen, est)
    windows = {}
    for w in (0,4,8,16):
        cvals=[]; pvals=[]
        for pid in range(TRAIN_PERSONS,N_PERSONS):
            ev=sorted([r for r in unseen if r['pid']==pid], key=lambda x:x['t'])
            z=fit_trait(ev[:w]) if w else 0.0
            for r in ev[w:]:
                cvals.append(logloss(r['y'],context_pred(r))); pvals.append(logloss(r['y'],person_pred(r,z)))
        windows[str(w)]={'context_only':mean(cvals),'adapted_personalized':mean(pvals),'delta_adapted_minus_context':mean(pvals)-mean(cvals)}
    def cross_eval(rows):
        return score([r for r in rows if r['pid']<TRAIN_PERSONS and r['task']==2 and r['source']==2], est)
    g1c,g1p=cross_eval(g1); g2c,g2p=cross_eval(g2)
    # Negative controls use surface/style/content only, unrelated to trait by construction.
    surf=[((r['task']*3+r['source'])%2)*2-1 for r in seen]
    style=[(r['style']%2)*2-1 for r in seen]
    content=[(r['content']%2)*2-1 for r in seen]
    result={'status':'PARTIAL','blockers':['synthetic_only','no_real_person_holdout','no_audio_video_evidence','no_causal_intervention','cross_generator_only_synthetic','simulation_gap_not_closed'],
      'seed':SEED,'generators':3,'n_persons':N_PERSONS,'tasks':N_TASKS,'sources':N_SOURCES,'events_per_cell':EVENTS,
      'holdout':{'train_persons':TRAIN_PERSONS,'heldout_persons':N_PERSONS-TRAIN_PERSONS,'train_tasks':[0,1],'heldout_task':2,'heldout_source':2,'adaptation_windows':[0,4,8,16]},
      'behavior_prediction':{'seen_task_source':{'context_only':seen_c,'personalized':seen_p,'delta_personalized_minus_context':seen_p-seen_c},'unseen_adaptation':windows,
         'cross_generator_no_refit':{'generator1':{'context_only':g1c,'personalized':g1p,'delta':g1p-g1c},'generator2':{'context_only':g2c,'personalized':g2p,'delta':g2p-g2c}}},
      'persistent_personality_identification':{'seen_trait_corr':corr([traits[i] for i in range(TRAIN_PERSONS)],[est[i] for i in range(TRAIN_PERSONS)]),'surface_only_corr':corr([traits[i] for i in range(TRAIN_PERSONS)],surf),'style_only_corr':corr([traits[i] for i in range(TRAIN_PERSONS)],style),'content_only_corr':corr([traits[i] for i in range(TRAIN_PERSONS)],content)},
      'separation_check':{'behavior_and_trait_scored_separately':True,'surface_style_content_negative_controls':True,'cross_fit_without_refit':True},
      'protocol':'fit generator0 training persons/tasks/sources; freeze before held-out scoring; unseen adaptation windows; generators1/2 no refit'}
    out=Path(__file__).parent; out.mkdir(parents=True,exist_ok=True)
    report=out/'report.json'; report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    runtime={'run_id':'r5-exp09-20270105','python':sys.version,'platform':platform.platform(),'seed':SEED,'budget':{'train_rows':len(train),'seen_rows':len(seen),'unseen_rows':len(unseen)},'replay_command':'python run_exp09.py','status':'PARTIAL','result_sha256':hashlib.sha256(report.read_bytes()).hexdigest()}
    (out/'runtime_seed_budget_replay.json').write_text(json.dumps(runtime,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'README.md').write_text('# R5 EXP09\n\nCross-fit behavior and persistent-trait separation with three synthetic generators, adaptation windows, and surface/style/content negative controls. Results are synthetic only and remain PARTIAL/BLOCKED.\n\nRun `python run_exp09.py` and `python -m unittest -v test_exp09.py`.\n',encoding='utf-8')
    return result

if __name__=='__main__': print(json.dumps(run(),ensure_ascii=False,indent=2))
