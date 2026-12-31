from __future__ import annotations
import json, math, random, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE_SEED = 20270105
N_PERSONS = 120
TRAIN_STEPS = 60
TEST_STEPS = 80
BUDGET = 8

def logloss(p, y):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return -(y * math.log(p) + (1-y) * math.log(1-p))

def scenario_data(seed=BASE_SEED, shift_rate=0.5, noise=0.0):
    rng = random.Random(seed)
    rows = []
    for person in range(N_PERSONS):
        base = rng.choice([0.25, 0.75])
        shift = rng.random() < shift_rate
        for t in range(TRAIN_STEPS + TEST_STEPS):
            regime = 0 if t < TRAIN_STEPS else (1 if shift else 0)
            prob = base if regime == 0 else 1 - base
            if noise and rng.random() < noise:
                prob = 0.5
            y = 1 if rng.random() < prob else 0
            rows.append((person, t, base, shift, y))
    return rows

def run_arm(arm, rows, duration=3, cooldown=4, seed=BASE_SEED):
    by_person = {}
    for person, t, base, shift, y in rows:
        by_person.setdefault(person, []).append((t, base, shift, y))
    losses, reads, recoveries, false_recoveries = [], 0, 0, 0
    for person, events in by_person.items():
        rng = random.Random(seed + person * 1009)
        q = 0.5
        recent = []
        active_until = -1
        cooldown_until = -1
        person_reads = 0
        for t, base, shift, y in events:
            if t < TRAIN_STEPS:
                q = 0.85 * q + 0.15 * y
                recent.append(y)
                continue
            recent_mean = sum(recent[-4:]) / len(recent[-4:]) if recent else q
            drift = abs(recent_mean - q)
            use_memory = False
            if arm == 'no_memory':
                use_memory = False
            elif arm in ('full_read', 'online_q'):
                use_memory = person_reads < BUDGET
            elif arm == 'action_window':
                use_memory = t % 4 == 0 and person_reads < BUDGET
            elif arm == 'probe_restore':
                use_memory = person_reads < BUDGET and (drift < 0.20 or t % 7 == 0)
            elif arm in ('temporary_restore', 'durable_restore'):
                if t >= cooldown_until and drift > 0.18 and person_reads < BUDGET:
                    use_memory = True
                    active_until = t + (duration if arm == 'temporary_restore' else TEST_STEPS)
                    cooldown_until = t + (cooldown if arm == 'temporary_restore' else TEST_STEPS)
                    recoveries += 1
                else:
                    use_memory = t <= active_until and person_reads < BUDGET
            if use_memory:
                person_reads += 1
                reads += 1
                p = q
                if arm in ('temporary_restore', 'durable_restore') and recent:
                    p = 0.6 * q + 0.4 * recent_mean
            else:
                p = 0.5 if not recent else 0.5 * recent_mean + 0.25
            losses.append(logloss(p, y))
            recent.append(y)
            if arm == 'online_q':
                q = 0.85 * q + 0.15 * y
            if arm in ('temporary_restore', 'durable_restore') and use_memory and shift and abs(q - base) > 0.2:
                false_recoveries += 1
    return {'mean_logloss': round(sum(losses)/len(losses), 8), 'reads': reads,
            'recoveries': recoveries, 'false_recoveries': false_recoveries,
            'n_test': len(losses), 'duration': duration, 'cooldown': cooldown}

def main():
    arms = ['no_memory','full_read','online_q','action_window','probe_restore']
    grid = []
    for duration in (1, 3, 6):
        for cooldown in (2, 4, 8):
            rows = scenario_data(BASE_SEED + duration * 10 + cooldown, noise=0.1)
            case = {'duration': duration, 'cooldown': cooldown,
                    'arms': {a: run_arm(a, rows, duration, cooldown, BASE_SEED) for a in arms}}
            case['arms']['temporary_restore'] = run_arm('temporary_restore', rows, duration, cooldown, BASE_SEED)
            case['arms']['durable_restore'] = run_arm('durable_restore', rows, duration, cooldown, BASE_SEED)
            grid.append(case)
    payload = {'experiment':'r5_exp03_restore_duration_grid','seed':BASE_SEED,
               'n_persons':N_PERSONS,'train_steps':TRAIN_STEPS,'test_steps':TEST_STEPS,
               'budget_per_person':BUDGET,'grid':grid,'status':'PARTIAL',
               'evidence':'synthetic_only',
               'blockers':['no_real_person_holdout','no_causal_withdrawal','no_external_api_or_human_validation'],
               'notes':'Thresholds and duration/cooldown grid are frozen before scoring. No arm reads future labels.'}
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT/'results.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    digest = hashlib.sha256((ROOT/'results.json').read_bytes()).hexdigest()
    (ROOT/'sha256.txt').write_text(digest+'  results.json\n', encoding='utf-8')
    print(json.dumps({'cases':len(grid),'sha256':digest,'status':'PARTIAL'}, indent=2))

if __name__ == '__main__':
    main()
