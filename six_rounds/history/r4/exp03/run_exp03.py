from __future__ import annotations
import json, math, random, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 20270104
BUDGET = 8
N_PERSONS = 120
TRAIN_STEPS = 80
TEST_STEPS = 80


def logloss(p, y):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return -(y * math.log(p) + (1-y) * math.log(1-p))


def scenario_data(seed=SEED):
    rng = random.Random(seed)
    rows = []
    for person in range(N_PERSONS):
        # latent preference and regime shift after calibration for half the people
        base = rng.choice([0.25, 0.75])
        shift = rng.random() < 0.5
        for t in range(TRAIN_STEPS + TEST_STEPS):
            regime = 0 if t < TRAIN_STEPS else (1 if shift else 0)
            prob = base if regime == 0 else 1 - base
            y = 1 if rng.random() < prob else 0
            rows.append((person, t, base, shift, y))
    return rows


def run_arm(arm, rows, seed=SEED):
    rng = random.Random(seed + hash(arm) % 100000)
    by_person = {}
    for person, t, base, shift, y in rows:
        by_person.setdefault(person, []).append((t, base, shift, y))
    losses, reads, recoveries, false_recoveries = [], 0, 0, 0
    for person, events in by_person.items():
        q = 0.5
        recent = []
        active_until = -1
        cooldown_until = -1
        person_reads = 0
        # calibration uses observations only, no test labels for decisions
        for t, base, shift, y in events:
            observed = t < TRAIN_STEPS
            if observed:
                q = 0.85 * q + 0.15 * y
                recent.append(y)
                continue
            # lightweight change score from observed test feedback delayed by one step
            if recent:
                recent_mean = sum(recent[-4:]) / len(recent[-4:])
            else:
                recent_mean = q
            drift = abs(recent_mean - q)
            use_memory = False
            duration = 0
            if arm == 'no_memory':
                use_memory = False
            elif arm == 'full_read':
                use_memory = person_reads < BUDGET
            elif arm == 'online_q':
                use_memory = person_reads < BUDGET
            elif arm == 'action_window':
                use_memory = (t % 4 == 0) and person_reads < BUDGET
            elif arm == 'probe_restore':
                # probe is cheap and does not permanently restore
                use_memory = person_reads < BUDGET and (drift < 0.20 or t % 7 == 0)
                duration = 0
            elif arm == 'temporary_restore':
                if t >= cooldown_until and drift > 0.18 and person_reads < BUDGET:
                    use_memory = True
                    duration = 3
                    active_until = t + duration
                    cooldown_until = t + 4
                    recoveries += 1
                else:
                    use_memory = t <= active_until and person_reads < BUDGET
            elif arm == 'durable_restore':
                if t >= cooldown_until and drift > 0.18 and person_reads < BUDGET:
                    use_memory = True
                    duration = 999
                    active_until = t + duration
                    cooldown_until = t + 999
                    recoveries += 1
                else:
                    use_memory = t <= active_until and person_reads < BUDGET
            if use_memory:
                person_reads += 1
                reads += 1
                # memory prediction from calibration q, current evidence blended for temporary/durable
                p = q
                if arm in ('temporary_restore', 'durable_restore') and recent:
                    p = 0.6 * q + 0.4 * recent_mean
            else:
                # current-context fallback estimate, intentionally noisy
                p = 0.5 if not recent else 0.5 * recent_mean + 0.5 * 0.5
            losses.append(logloss(p, y))
            # delayed feedback available after prediction
            recent.append(y)
            if arm == 'online_q':
                q = 0.85 * q + 0.15 * y
            elif arm in ('temporary_restore', 'durable_restore') and use_memory and shift and abs(q - base) > 0.2:
                false_recoveries += 1
    mean_loss = sum(losses) / len(losses)
    return {
        'mean_logloss': round(mean_loss, 8),
        'reads': reads,
        'recoveries': recoveries,
        'false_recoveries': false_recoveries,
        'n_test': len(losses),
    }


def main():
    rows = scenario_data()
    arms = ['no_memory','full_read','online_q','action_window','probe_restore','temporary_restore','durable_restore']
    results = {arm: run_arm(arm, rows) for arm in arms}
    payload = {
        'experiment': 'r4_exp03_restore_duration',
        'seed': SEED,
        'budget_per_person': BUDGET,
        'n_persons': N_PERSONS,
        'train_steps': TRAIN_STEPS,
        'test_steps': TEST_STEPS,
        'arms': results,
        'status': 'PARTIAL',
        'evidence': 'synthetic_only',
        'blockers': ['no_real_person_holdout','no_causal_withdrawal','no_external_api_or_human_validation'],
        'notes': 'probe is non-persistent, temporary has 3-step duration and 4-step cooldown, durable has persistent duration and cooldown.'
    }
    (ROOT/'results.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    digest = hashlib.sha256((ROOT/'results.json').read_bytes()).hexdigest()
    (ROOT/'sha256.txt').write_text(digest+'  results.json\n', encoding='utf-8')
    print(json.dumps(payload, indent=2))

if __name__ == '__main__':
    main()
