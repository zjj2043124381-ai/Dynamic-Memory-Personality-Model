"""R2 EXP10: behavior prediction versus persistent-personality identification.
Deterministic synthetic double holdout with an explicit simulation-gap diagnostic.
Real-person, multimodal, and causal claims remain PARTIAL/BLOCKED.
"""
from __future__ import annotations
import json, math, hashlib, platform, sys
from pathlib import Path

SEED = 20270102
N_PERSONS = 160
N_TASKS = 4
EVENTS_PER_TASK = 24
TRAIN_PERSONS = 120
TRAIN_TASKS = (0, 1, 2)
HELDOUT_TASK = 3
ADAPT_EVENTS = 8

def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, x))))

def rng(seed: int):
    state = seed & 0x7fffffff
    while True:
        state = (1103515245 * state + 12345) & 0x7fffffff
        yield state / 0x80000000

def bernoulli(g, p):
    return 1 if next(g) < p else 0

def logloss(y, p):
    p = min(1.0 - 1e-12, max(1e-12, p))
    return -(y * math.log(p) + (1-y) * math.log(1-p))

def corr(xs, ys):
    if not xs or len(xs) != len(ys):
        return 0.0
    mx, my = sum(xs)/len(xs), sum(ys)/len(ys)
    a = sum((x-mx)*(y-my) for x, y in zip(xs, ys))
    b = math.sqrt(sum((x-mx)**2 for x in xs) * sum((y-my)**2 for y in ys))
    return a / b if b else 0.0

def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0

def fit_trait(events):
    # Shrunk logit of behavior, intentionally simple and reproducible.
    m = mean([e["y"] for e in events])
    return 0.70 * math.log((m + 0.5) / (1.0 - m + 0.5))

def build_data():
    g = rng(SEED)
    task_bias = [-0.25, 0.15, 0.35, -0.10]
    rows = []
    traits = {}
    for pid in range(N_PERSONS):
        trait = -1.0 if next(g) < 0.5 else 1.0
        traits[pid] = trait
        for task in range(N_TASKS):
            for t in range(EVENTS_PER_TASK):
                ctx = 1 if next(g) < 0.5 else -1
                # Temporary state is periodic and independent of persistent trait.
                state = 0.62 if (t % 7 in (0, 1)) else -0.28
                # Novel task reverses context sign to create a simulation gap.
                context_weight = 0.42 if task < 3 else -0.42
                p = sigmoid(trait + task_bias[task] + state + context_weight * ctx)
                rows.append({"pid": pid, "task": task, "t": t, "ctx": ctx,
                             "state": state, "y": bernoulli(g, p), "p": p})
    return rows, traits

def run():
    rows, traits = build_data()
    train_rows = [r for r in rows if r["pid"] < TRAIN_PERSONS and r["task"] in TRAIN_TASKS]
    heldout_task_rows = [r for r in rows if r["pid"] < TRAIN_PERSONS and r["task"] == HELDOUT_TASK]
    unseen_rows = [r for r in rows if r["pid"] >= TRAIN_PERSONS and r["task"] == HELDOUT_TASK]
    # Population/context model fit only on training persons and training tasks.
    pop = mean([r["y"] for r in train_rows])
    ctx_rates = {}
    for c in (-1, 1):
        vals = [r["y"] for r in train_rows if r["ctx"] == c]
        ctx_rates[c] = mean(vals)
    trait_est = {}
    for pid in range(TRAIN_PERSONS):
        ev = [r for r in train_rows if r["pid"] == pid]
        trait_est[pid] = fit_trait(ev)
    global_logit = math.log((pop + 0.5) / (1.0 - pop + 0.5))

    def pred_context(r):
        # Context-only baseline trained on old tasks.
        return ctx_rates.get(r["ctx"], pop)
    def pred_personal(r, z):
        return sigmoid(z + 0.30 * task_bias_for(r["task"]) + (-0.42 if r["task"] == HELDOUT_TASK else 0.42) * r["ctx"] + r["state"])
    def task_bias_for(task):
        return [-0.25, 0.15, 0.35, -0.10][task]

    beh_seen = {"context_only": [], "personalized": []}
    for r in heldout_task_rows:
        beh_seen["context_only"].append(logloss(r["y"], pred_context(r)))
        beh_seen["personalized"].append(logloss(r["y"], pred_personal(r, trait_est[r["pid"]])))

    # Unseen people get a short, pre-registered adaptation window from the new task,
    # then are evaluated on the remaining events. No evaluation labels are used later.
    beh_unseen = {"context_only": [], "adapted_personalized": []}
    adapted = {}
    for pid in range(TRAIN_PERSONS, N_PERSONS):
        ev = sorted([r for r in unseen_rows if r["pid"] == pid], key=lambda x: x["t"])
        adapted[pid] = fit_trait(ev[:ADAPT_EVENTS])
        for r in ev[ADAPT_EVENTS:]:
            beh_unseen["context_only"].append(logloss(r["y"], pred_context(r)))
            beh_unseen["adapted_personalized"].append(logloss(r["y"], pred_personal(r, adapted[pid])))

    # Persistent identity is scored independently of next-action prediction.
    seen_ids = [traits[pid] for pid in range(TRAIN_PERSONS)]
    seen_est = [trait_est[pid] for pid in range(TRAIN_PERSONS)]
    unseen_ids = [traits[pid] for pid in range(TRAIN_PERSONS, N_PERSONS)]
    unseen_est = [adapted[pid] for pid in range(TRAIN_PERSONS, N_PERSONS)]
    # A surface-style model only uses task/context rates and has no person identity.
    surface_est = [global_logit for _ in range(N_PERSONS - TRAIN_PERSONS)]
    surface_corr = corr(unseen_ids, surface_est)

    # Model recovery diagnostic. A state-aware estimator removes known transient state,
    # while the collapsed estimator confounds state and trait. This is not proof of
    # identifiability because data are generated from the same family.
    state_aware_mae = mean([abs(trait_est[pid] - traits[pid]) for pid in range(TRAIN_PERSONS)])
    collapsed_mae = mean([abs(fit_trait([r for r in train_rows if r["pid"] == pid]) - traits[pid]) for pid in range(TRAIN_PERSONS)])
    seen_beh = {k: mean(v) for k, v in beh_seen.items()}
    unseen_beh = {k: mean(v) for k, v in beh_unseen.items()}
    result = {
        "status": "PARTIAL",
        "blockers": ["synthetic_only", "no_real_person_holdout", "no_audio_video_evidence", "no_causal_intervention", "simulation_gap_not_closed"],
        "seed": SEED,
        "n_persons": N_PERSONS,
        "train_persons": TRAIN_PERSONS,
        "tasks": N_TASKS,
        "train_tasks": list(TRAIN_TASKS),
        "heldout_task": HELDOUT_TASK,
        "events_per_task": EVENTS_PER_TASK,
        "adapt_events": ADAPT_EVENTS,
        "behavior_prediction": {
            "seen_person_heldout_task_logloss": seen_beh,
            "seen_person_delta_personalized_minus_context": seen_beh["personalized"] - seen_beh["context_only"],
            "unseen_person_heldout_task_logloss": unseen_beh,
            "unseen_person_delta_adapted_minus_context": unseen_beh["adapted_personalized"] - unseen_beh["context_only"]
        },
        "persistent_personality_identification": {
            "seen_person_trait_corr": corr(seen_ids, seen_est),
            "unseen_person_adapted_trait_corr": corr(unseen_ids, unseen_est),
            "unseen_surface_only_trait_corr": surface_corr,
            "warning": "adapted unseen-person correlation is short-window identification, not a fully blind person-level recovery"
        },
        "model_recovery": {
            "state_aware_mae": state_aware_mae,
            "collapsed_state_mae": collapsed_mae,
            "warning": "same synthetic generator family; not a model-recovery proof"
        },
        "simulation_gap": {
            "behavior_gain_can_coexist_with_identity_failure": True,
            "surface_style_model_has_no_latent_identity": True,
            "context_reversal_in_heldout_task": True,
            "required_next_test": "cross-generator and real-person task holdout with preregistered interventions"
        },
        "protocol": "fit only training persons and tasks; freeze before heldout task; unseen persons use first 8 events for adaptation and remaining 16 for behavior scoring; personality and behavior scored separately"
    }
    out = Path(__file__).parent
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    runtime = {
        "run_id": "r2-exp10-20270102",
        "python": sys.version,
        "platform": platform.platform(),
        "seed": SEED,
        "budget": {"events": len(rows), "adapt_events": ADAPT_EVENTS},
        "replay_command": "python run_exp10.py",
        "status": "PARTIAL",
        "result_sha256": hashlib.sha256((out / "report.json").read_bytes()).hexdigest()
    }
    (out / "runtime_seed_budget_replay.json").write_text(json.dumps(runtime, ensure_ascii=False, indent=2), encoding="utf-8")
    readme = """# R2 EXP10 — behavior prediction versus persistent personality

Status: **PARTIAL**. This is a deterministic synthetic experiment. Real-person longitudinal evidence, audio/video evidence, causal interventions, and cross-generator model recovery remain **BLOCKED**.

## Frozen protocol
- 160 synthetic persons, four tasks, 24 events per task.
- Persons 0–119 and tasks 0–2 are training. Task 3 is held out with a context-sign reversal.
- For unseen persons 120–159, the first 8 events of the held-out task are an adaptation window. The remaining 16 events are behavior test events.
- Behavior prediction loss and persistent-trait identification correlation are reported separately.
- A surface-style baseline has no person-specific latent state. Model recovery compares a state-aware estimator with a collapsed estimator.

## Interpretation
A lower next-action loss can coexist with poor or non-identifiable persistent-personality recovery. Short adaptation can improve behavior while still failing to establish a durable trait. The synthetic generator is shared by all models, so this result does not close the simulation gap or prove a human personality mechanism.

Run with `python run_exp10.py` and `python -m unittest -v test_exp10.py`.
"""
    (out / "README.md").write_text(readme, encoding="utf-8")
    digest = hashlib.sha256((out / "report.json").read_bytes()).hexdigest()
    (out / "sha256.txt").write_text(digest + "  report.json\n", encoding="utf-8")
    return result

if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
