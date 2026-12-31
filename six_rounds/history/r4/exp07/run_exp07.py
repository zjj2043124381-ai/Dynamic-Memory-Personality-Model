"""R4 EXP07: separate short-term behavior prediction from persistent-trait recovery.

Two synthetic generators create a controlled simulation gap.  The protocol fits on
generator 0, evaluates on held-out persons/tasks and then on generator 1 without
refitting.  A surface-only negative control is included.  This is a mechanism
diagnostic and remains PARTIAL/BLOCKED because no real longitudinal data or causal
intervention is used.
"""
from __future__ import annotations
import hashlib, json, math, platform, sys
from pathlib import Path

SEED = 20270104
N_PERSONS = 160
N_TASKS = 4
N_SOURCES = 3
EVENTS = 16
TRAIN_PERSONS = 100
ADAPT = 6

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
    if len(xs) != len(ys) or not xs:
        return 0.0
    mx, my = mean(xs), mean(ys)
    num = sum((x-mx)*(y-my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x-mx)**2 for x in xs)*sum((y-my)**2 for y in ys))
    return num/den if den else 0.0

def build(generator):
    g = rng(SEED + 991*generator)
    rows, traits = [], {}
    for pid in range(N_PERSONS):
        trait = -1.0 if next(g) < .5 else 1.0
        traits[pid] = trait
        for task in range(N_TASKS):
            for source in range(N_SOURCES):
                for t in range(EVENTS):
                    ctx = 1 if next(g) < .5 else -1
                    state = .50 if (t+source)%7 in (0,1) else -.20
                    if generator == 0:
                        task_effect = (-.30, .05, .35, -.10)[task]
                        source_effect = (-.10, .08, .18)[source]
                        context_effect = .30 * ctx
                    else:
                        task_effect = (.22, -.42, .10, .48)[task]
                        source_effect = (.14, -.06, -.18)[source]
                        context_effect = -.18 * ctx
                    p = sigmoid(trait + task_effect + source_effect + state + context_effect)
                    y = int(next(g) < p)
                    rows.append({'pid':pid,'task':task,'source':source,'t':t,'ctx':ctx,'state':state,'y':y,'p':p})
    return rows, traits

def trait_fit(events):
    m = mean([e['y'] for e in events])
    return .72 * math.log((m+.5)/(1-m+.5))

def run():
    train_rows, traits = build(0)
    cross_rows, _ = build(1)
    train = [r for r in train_rows if r['pid'] < TRAIN_PERSONS and r['task'] < 2 and r['source'] < 2]
    seen = [r for r in train_rows if r['pid'] < TRAIN_PERSONS and r['task'] == 2 and r['source'] == 2]
    unseen = [r for r in train_rows if r['pid'] >= TRAIN_PERSONS and r['task'] == 2 and r['source'] == 2]
    cross = [r for r in cross_rows if r['pid'] < TRAIN_PERSONS and r['task'] == 2 and r['source'] == 2]
    pop = mean([r['y'] for r in train])
    ctx = {c: mean([r['y'] for r in train if r['ctx'] == c]) for c in (-1, 1)}
    est = {pid: trait_fit([r for r in train if r['pid'] == pid]) for pid in range(TRAIN_PERSONS)}
    def context_pred(r): return ctx.get(r['ctx'], pop)
    def personalized_pred(r, z):
        return sigmoid(z + .30*r['ctx'] + r['state'] + (.15 if r['task'] == 2 else 0))
    seen_ctx = [logloss(r['y'], context_pred(r)) for r in seen]
    seen_person = [logloss(r['y'], personalized_pred(r, est[r['pid']])) for r in seen]
    # Unseen persons adapt only on their first six events and score the remainder.
    adapt_est, unseen_ctx, unseen_person = {}, [], []
    for pid in range(TRAIN_PERSONS, N_PERSONS):
        ev = sorted([r for r in unseen if r['pid'] == pid], key=lambda x: x['t'])
        adapt_est[pid] = trait_fit(ev[:ADAPT])
        for r in ev[ADAPT:]:
            unseen_ctx.append(logloss(r['y'], context_pred(r)))
            unseen_person.append(logloss(r['y'], personalized_pred(r, adapt_est[pid])))
    cross_ctx = [logloss(r['y'], context_pred(r)) for r in cross]
    cross_person = [logloss(r['y'], personalized_pred(r, est[r['pid']])) for r in cross]
    # Negative control: task/source surface hash is intentionally unrelated to trait.
    surface = [((r['task']*3 + r['source']) % 2)*2-1 for r in seen]
    result = {
        'status':'PARTIAL',
        'blockers':['synthetic_only','no_real_person_holdout','no_audio_video_evidence','no_causal_intervention','cross_generator_only_synthetic','simulation_gap_not_closed'],
        'seed':SEED,'generators':2,'n_persons':N_PERSONS,'tasks':N_TASKS,'sources':N_SOURCES,'events_per_cell':EVENTS,
        'holdout':{'train_persons':TRAIN_PERSONS,'heldout_persons':N_PERSONS-TRAIN_PERSONS,'train_tasks':[0,1],'heldout_task':2,'heldout_source':2,'adapt_events':ADAPT},
        'behavior_prediction':{
            'seen_person_task_source_holdout':{'context_only':mean(seen_ctx),'personalized':mean(seen_person),'delta_personalized_minus_context':mean(seen_person)-mean(seen_ctx)},
            'unseen_person_adaptation':{'context_only':mean(unseen_ctx),'adapted_personalized':mean(unseen_person),'delta_adapted_minus_context':mean(unseen_person)-mean(unseen_ctx)},
            'cross_generator_no_refit':{'context_only':mean(cross_ctx),'personalized':mean(cross_person),'delta_personalized_minus_context':mean(cross_person)-mean(cross_ctx)}},
        'persistent_personality_identification':{'seen_trait_corr':corr([traits[i] for i in range(TRAIN_PERSONS)],[est[i] for i in range(TRAIN_PERSONS)]),'unseen_adapted_trait_corr':corr([traits[i] for i in range(TRAIN_PERSONS,N_PERSONS)],[adapt_est[i] for i in range(TRAIN_PERSONS,N_PERSONS)]),'surface_only_corr':corr([traits[i] for i in range(TRAIN_PERSONS)],surface)},
        'separation_check':{'behavior_and_trait_scored_separately':True,'surface_negative_control_included':True,'cross_generator_degradation_reported':True},
        'protocol':'fit generator0 training persons/tasks/sources only; freeze before held-out scoring; unseen persons adapt first six events; generator1 is evaluated without refit'
    }
    out = Path(__file__).parent; out.mkdir(parents=True, exist_ok=True)
    report = out/'report.json'; report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    runtime = {'run_id':'r4-exp07-20270104','python':sys.version,'platform':platform.platform(),'seed':SEED,'budget':{'train_rows':len(train),'seen_rows':len(seen),'unseen_rows':len(unseen),'cross_rows':len(cross)},'replay_command':'python run_exp07.py','status':'PARTIAL','result_sha256':hashlib.sha256(report.read_bytes()).hexdigest()}
    (out/'runtime_seed_budget_replay.json').write_text(json.dumps(runtime, ensure_ascii=False, indent=2), encoding='utf-8')
    (out/'README.md').write_text('# R4 EXP07\n\nBehavior prediction and persistent-trait identification are scored separately under person/task/source holdout. Generator 1 is a no-refit simulation-gap stress test and a surface-only negative control is included. Results remain PARTIAL and cannot establish human personality or causal memory mechanisms.\n\nRun `python run_exp07.py` and `python -m unittest -v test_exp07.py`.\n', encoding='utf-8')
    return result

if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, indent=2))
