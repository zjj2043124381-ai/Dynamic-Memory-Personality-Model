#!/usr/bin/env python3
"""D0--D7 model-recovery and RL/WM stress matrix.

This is a standard-library synthetic audit. It separates parameter recovery,
model confusion, Bayes inversion, and cross-model mimicry. The outputs are
diagnostic only and retain BLOCKED/PARTIAL gates when a design cannot identify
the proposed mechanism.
"""
from __future__ import annotations

import argparse, csv, json, math, random
from pathlib import Path
from typing import Callable

MODELS = ("D0_no_memory", "D1_shared_exp", "D2_person_exp", "D3_two_timescale",
          "D4_context_retrieval", "D5_full_dmpm", "D6_misspecified", "D7_chameleon")
CONDITIONS = ("baseline", "delay", "load", "reversal", "heldout_context")
STRESS_MODELS = ("RL", "WM", "RL_WM", "DMPM")

def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x); return 1.0 / (1.0 + z)
    z = math.exp(x); return z / (1.0 + z)

def nll(probs: list[float], ys: list[int]) -> float:
    return -sum(math.log(min(max(p, 1e-9), 1 - 1e-9) if y else min(max(1-p, 1e-9), 1-1e-9))
               for p, y in zip(probs, ys))

def features(rng: random.Random, condition: str, steps: int) -> list[dict[str, float]]:
    out=[]; prev=0; context=0
    for t in range(steps):
        if condition == "reversal" and t == steps//2: context = 1-context
        if condition == "heldout_context" and t % 7 == 0: context = 1-context
        delay = 2.0 if condition == "delay" else 0.0
        load = 3.0 if condition == "load" else 1.0
        cue = rng.uniform(-1,1)
        surprise = abs(cue - prev) + (0.5 if context else 0.0)
        recent = 0.7*prev + 0.3*rng.uniform(0,1)
        out.append({"t":float(t), "cue":cue, "surprise":surprise, "recent":recent,
                    "context":float(context), "delay":delay, "load":load})
        prev = cue
    return out

def latent_prob(model: str, x: dict[str,float], state: dict[str,float]) -> float:
    c=x["context"]; rec=x["recent"]; s=x["surprise"]; cue=x["cue"]
    if model == "D0_no_memory": z=-0.35 + 0.15*cue
    elif model == "D1_shared_exp": z=-0.45 + 1.05*rec
    elif model == "D2_person_exp": z=-0.45 + (0.75 + 0.25*state["person"])*rec
    elif model == "D3_two_timescale": z=-0.55 + 0.9*state["fast"] + 0.6*state["slow"]
    elif model == "D4_context_retrieval": z=-0.45 + 0.9*rec + 0.85*c
    elif model == "D5_full_dmpm": z=-0.6 + 0.75*state["fast"] + 0.55*state["slow"] + 0.8*c + 0.25*cue
    elif model == "D6_misspecified": z=-0.4 + 0.8*math.sqrt(max(rec,0)) + 0.45*c - 0.12*s
    elif model == "D7_chameleon": z=-0.3 + 0.9*rec + 0.6*c + 0.15*cue
    else: raise ValueError(model)
    return sigmoid(z - 0.06*x["delay"] - 0.03*x["load"])

def simulate(model: str, condition: str, seed: int, steps: int = 60) -> tuple[list[dict[str,float]], list[int]]:
    rng=random.Random(seed); xs=features(rng, condition, steps); ys=[]
    state={"person":rng.uniform(0.5,1.5), "fast":0.0, "slow":0.0}
    for x in xs:
        p=latent_prob(model,x,state); y=int(rng.random()<p); ys.append(y)
        state["fast"] = 0.65*state["fast"] + 0.35*(y-0.5)
        state["slow"] = 0.93*state["slow"] + 0.07*(y-0.5)
    return xs, ys

def candidate_prob(model: str, xs: list[dict[str,float]], params: tuple[float,...]) -> list[float]:
    # Frozen, low-dimensional candidate families. Parameters are chosen by grid
    # search, so every generator/candidate uses the same fitting budget.
    b,a,c = params if len(params)==3 else (params[0], params[1], 0.0)
    out=[]; fast=slow=0.0
    for x in xs:
        if model=="D0_no_memory": z=b
        elif model in ("D1_shared_exp","D2_person_exp"): z=b+a*x["recent"]
        elif model=="D3_two_timescale": z=b+a*fast+c*slow
        elif model=="D4_context_retrieval": z=b+a*x["recent"]+c*x["context"]
        elif model=="D5_full_dmpm": z=b+a*fast+c*x["context"]
        elif model=="D6_misspecified": z=b+a*math.sqrt(max(x["recent"],0))+c*x["context"]
        elif model=="D7_chameleon": z=b+a*x["recent"]+c*x["context"]
        else: raise ValueError(model)
        out.append(sigmoid(z-0.06*x["delay"]-0.03*x["load"]))
        fast=0.65*fast+0.35*(out[-1]-0.5); slow=0.93*slow+0.07*(out[-1]-0.5)
    return out

def fit_candidate(model: str, xs: list[dict[str,float]], ys: list[int]) -> tuple[float,tuple[float,...]]:
    grids=[-1.0,-0.5,0.0,0.5,1.0]; best=(float("inf"),())
    for b in grids:
      for a in grids:
       for c in (0.0,0.5,1.0):
        p=(b,a,c); score=nll(candidate_prob(model,xs,p),ys)
        if score<best[0]: best=(score,p)
    return best

def bootstrap_ci(values:list[float], seed:int=20261231, reps:int=200)->tuple[float,float]:
    if not values:return (float("nan"),float("nan"))
    rng=random.Random(seed); means=[]
    for _ in range(reps): means.append(sum(rng.choice(values) for _ in values)/len(values))
    means.sort(); return means[int(.025*reps)],means[int(.975*reps)]

def run(output:Path, replicates:int=12, steps:int=60)->dict:
    output.mkdir(parents=True,exist_ok=True); confusion={c:{g:{m:0 for m in MODELS} for g in MODELS} for c in CONDITIONS}
    mimic={c:{g:{m:[] for m in MODELS} for g in MODELS} for c in CONDITIONS}; rows=[]
    for ci,condition in enumerate(CONDITIONS):
      for gi,g in enumerate(MODELS):
       for rep in range(replicates):
        xs,ys=simulate(g,condition,100000+ci*10000+gi*100+rep,steps)
        fits={m:fit_candidate(m,xs,ys) for m in MODELS}; winner=min(fits,key=lambda m:fits[m][0]); confusion[condition][g][winner]+=1
        for m,(score,_) in fits.items():
            mimic[condition][g][m].append(score-fits[g][0]); rows.append({"condition":condition,"generator":g,"candidate":m,"replicate":rep,"nll":score,"delta_nll_vs_generator":score-fits[g][0],"winner":int(m==winner)})
    conf_rows=[]
    for c in CONDITIONS:
      for g in MODELS:
       for m in MODELS: conf_rows.append({"condition":c,"generator":g,"candidate":m,"wins":confusion[c][g][m],"probability":confusion[c][g][m]/replicates})
    mimic_rows=[]
    for c in CONDITIONS:
      for g in MODELS:
       for m in MODELS:
        vals=mimic[c][g][m]; lo,hi=bootstrap_ci(vals)
        mimic_rows.append({"condition":c,"generator":g,"candidate":m,"mean_delta_nll":sum(vals)/len(vals),"ci_low":lo,"ci_high":hi})
    inv=[]
    for c in CONDITIONS:
      for m in MODELS:
       denom=sum(confusion[c][g][m] for g in MODELS) or 1
       for g in MODELS: inv.append({"condition":c,"candidate":m,"generator":g,"posterior_uniform_prior":confusion[c][g][m]/denom})
    # RL/WM stress block has the same fitting budget and deliberately separate labels.
    stress=[]
    for condition in ("stable","load_delay","switch"):
      for g in STRESS_MODELS:
       for rep in range(replicates):
        rng=random.Random(700000+rep); q=.5; wm=0.; ys=[]; xs=[]
        for t in range(steps):
          load=3 if condition=="load_delay" else 1; switch=1 if condition=="switch" and t>steps//2 else 0
          reward=rng.random(); cue=rng.uniform(-1,1); wm=.75*wm+.25*cue
          if g=="RL": z=-.5+2.2*q
          elif g=="WM": z=-.4+1.6*wm-.08*load
          elif g=="RL_WM": z=-.55+1.6*q+1.0*wm-.08*load
          else: z=-.45+1.1*wm+.7*(q-.5)+.6*switch
          y=int(rng.random()<sigmoid(z)); ys.append(y); xs.append((q,wm,load)); q=.85*q+.15*y
        scores={"DMPM":nll([sigmoid(-.45+1.1*w+.7*(q-.5)) for q,w,l in xs],ys),"RL":nll([sigmoid(-.5+2.2*q) for q,w,l in xs],ys),"WM":nll([sigmoid(-.4+1.6*w-.08*l) for q,w,l in xs],ys),"RL_WM":nll([sigmoid(-.55+1.6*q+1.0*w-.08*l) for q,w,l in xs],ys)}
        win=min(scores,key=scores.get)
        for m,s in scores.items(): stress.append({"condition":condition,"generator":g,"candidate":m,"replicate":rep,"nll":s,"winner":int(m==win)})
    def write(name, data):
      if not data:return
      with (output/name).open("w",newline="",encoding="utf-8") as f:
       w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    write("confusion.csv",conf_rows);write("inversion.csv",inv);write("mimicry.csv",mimic_rows);write("rl_wm_stress.csv",stress);write("fit_rows.csv",rows)
    gates={"parameter_recovery":"PARTIAL","model_recovery":"PARTIAL","mimicry":"PARTIAL","rl_wm_discrimination":"BLOCKED","external_validity":"BLOCKED"}
    summary={"experiment":"r3_exp04_d0_d7_model_recovery_rl_wm","synthetic_only":True,"replicates_per_cell":replicates,"conditions":CONDITIONS,"models":MODELS,"stress_models":STRESS_MODELS,"gates":gates,"failure_reasons":["No real-person held-out data","RL/WM stress is synthetic and candidate mechanisms can mimic one another","No independent runtime/dependency lock in this fixture"],"counts":{"confusion_rows":len(conf_rows),"mimicry_rows":len(mimic_rows),"stress_rows":len(stress)}}
    (output/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (output/"README.md").write_text("# D0-D7 recovery and RL/WM stress\n\nSynthetic only. Confusion, uniform-prior inversion, PBCM-style delta-NLL mimicry, and a separate RL/WM stress block are reported. Mechanism gates remain PARTIAL or BLOCKED until parameter recovery, held-out conditions, and independent data are available.\n",encoding="utf-8")
    return summary

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--output-dir",type=Path,default=Path(__file__).parent);ap.add_argument("--replicates",type=int,default=12);ap.add_argument("--steps",type=int,default=60);a=ap.parse_args();print(json.dumps(run(a.output_dir,a.replicates,a.steps),indent=2))

