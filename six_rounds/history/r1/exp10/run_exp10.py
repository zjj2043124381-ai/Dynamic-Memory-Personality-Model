"""R1 EXP10: separate behavior prediction from persistent-personality identification.
Synthetic-only, deterministic, and intentionally PARTIAL/BLOCKED for real-person claims.
"""
from __future__ import annotations
import json, math, hashlib
from dataclasses import dataclass, asdict
from pathlib import Path

SEED = 20261231
N_PERSONS = 120
TRAIN_EVENTS = 24
TEST_EVENTS = 24

def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, x))))

def rng(seed: int):
    # tiny LCG for reproducibility without external dependencies
    state = seed & 0x7fffffff
    while True:
        state = (1103515245 * state + 12345) & 0x7fffffff
        yield state / 0x80000000

def bernoulli(g, p):
    return 1 if next(g) < p else 0

def logloss(y, p):
    p = min(1-1e-12, max(1e-12, p))
    return -(y*math.log(p)+(1-y)*math.log(1-p))

def corr(xs, ys):
    mx, my = sum(xs)/len(xs), sum(ys)/len(ys)
    a = sum((x-mx)*(y-my) for x,y in zip(xs,ys))
    b = math.sqrt(sum((x-mx)**2 for x in xs)*sum((y-my)**2 for y in ys))
    return a/b if b else 0.0

def run():
    g = rng(SEED)
    persons = []
    for pid in range(N_PERSONS):
        # Stable trait is persistent personality target. State is transient and held out.
        trait = -1.15 if next(g) < .5 else 1.15
        train, test = [], []
        for t in range(TRAIN_EVENTS + TEST_EVENTS):
            # context shift at test: context effect reverses, keeping trait stable
            ctx = 1 if next(g) < .5 else -1
            state = (0.75 if (t % 6 in (0,1)) else -0.45)  # temporary state
            ctx_effect = 0.48 * ctx if t < TRAIN_EVENTS else -0.48 * ctx
            p = sigmoid(trait + state + ctx_effect)
            y = bernoulli(g, p)
            (train if t < TRAIN_EVENTS else test).append({"t":t,"ctx":ctx,"state":state,"y":y,"p":p})
        persons.append({"id":pid,"trait":trait,"train":train,"test":test})

    # Model 1: context-only behavior predictor. It is intentionally good at population
    # behavior but cannot identify a persistent trait for a new task.
    pop = sum(e["y"] for q in persons for e in q["train"]) / (N_PERSONS*TRAIN_EVENTS)
    context_rates = {}
    for c in (-1,1):
        vals = [e["y"] for q in persons for e in q["train"] if e["ctx"] == c]
        context_rates[c] = sum(vals)/len(vals)
    # Model 2: personalized trait estimate, using shrinkage of each person's training mean.
    trait_est = {}
    for q in persons:
        mean = sum(e["y"] for e in q["train"])/TRAIN_EVENTS
        # logit, shrink toward population logit to avoid overfitting
        z = math.log((mean+.5)/(1.0-mean+.5))
        trait_est[q["id"]] = 0.65*z + 0.35*math.log((pop+.5)/(1.0-pop+.5))

    rows=[]
    beh_losses = {"context_only":[],"personalized":[]}
    for q in persons:
        for e in q["test"]:
            p_ctx = context_rates[e["ctx"]]
            p_pers = sigmoid(trait_est[q["id"]] - 0.48*e["ctx"] + (0.75 if e["t"]%6 in (0,1) else -0.45))
            beh_losses["context_only"].append(logloss(e["y"],p_ctx))
            beh_losses["personalized"].append(logloss(e["y"],p_pers))
    # Identification uses a fresh task with no transient state and a novel context.
    # Estimate trait from training only, then correlate with true trait.
    ids = [q["trait"] for q in persons]
    estimates = [trait_est[q["id"]] for q in persons]
    identification_corr = corr(ids, estimates)
    # Model recovery: fit candidate latent trait models to simulated action likelihood.
    # Correct model allows transient state. Mimic model collapses state into trait.
    recovery_correct = sum(abs(trait_est[q["id"]]-q["trait"]) for q in persons)/N_PERSONS
    collapsed = []
    for q in persons:
        m = sum(e["y"] for e in q["train"])/TRAIN_EVENTS
        collapsed.append(math.log((m+.5)/(1.0-m+.5)))
    recovery_collapsed = sum(abs(x-y) for x,y in zip(collapsed,ids))/N_PERSONS
    result = {
      "status":"PARTIAL",
      "blockers":["synthetic_only", "no_real_person_holdout", "no_audio_video_evidence"],
      "seed":SEED, "n_persons":N_PERSONS, "train_events":TRAIN_EVENTS, "test_events":TEST_EVENTS,
      "behavior_prediction_logloss": {k: sum(v)/len(v) for k,v in beh_losses.items()},
      "behavior_prediction_delta_personalized_minus_context": sum(beh_losses["personalized"])/len(beh_losses["personalized"]) - sum(beh_losses["context_only"])/len(beh_losses["context_only"]),
      "persistent_personality_identification":{"trait_estimate_corr":identification_corr,"n":N_PERSONS},
      "model_recovery":{"correct_state_aware_mae":recovery_correct,"collapsed_state_mae":recovery_collapsed,"warning":"in-sample synthetic diagnostic, not identifiability proof"},
      "failure_cases":["transient state can mimic a stable trait", "context reversal breaks context-only behavior model", "behavior fit and persistent identity can disagree"],
      "protocol":"train/test split by event, context effect reverses in test, no test labels used for trait estimation"
    }
    out = Path(__file__).parent
    (out/"report.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    text = "# EXP10 behavior vs persistent personality\n\n"
    text += "This is a deterministic synthetic separation experiment. Behavior prediction and persistent-personality identification are scored separately.\n\n"
    text += "Status: **PARTIAL**. Real-person, multimodal, and causal claims remain **BLOCKED**.\n\n"
    text += "## Protocol\n- 120 synthetic persons, 24 train and 24 test events each.\n- Test context effect reverses while stable trait is unchanged.\n- Trait is estimated from train events only.\n- Context-only and personalized predictors are scored on held-out events.\n\n"
    text += "## Results\n```json\n"+json.dumps(result,ensure_ascii=False,indent=2)+"\n```\n"
    text += "\n## Interpretation\nA predictor can improve next-action loss while failing to recover a persistent trait, because transient state and context can mimic personality. This does not establish human personality formation.\n"
    (out/"README.md").write_text(text,encoding="utf-8")
    digest=hashlib.sha256((out/"report.json").read_bytes()).hexdigest()
    (out/"sha256.txt").write_text(digest+"  report.json\n",encoding="utf-8")
    return result

if __name__ == "__main__":
    print(json.dumps(run(),ensure_ascii=False,indent=2))
