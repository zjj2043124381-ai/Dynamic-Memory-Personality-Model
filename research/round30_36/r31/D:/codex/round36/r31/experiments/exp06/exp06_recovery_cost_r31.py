"""R30 exp06 recovery under hidden context reversal with total-cost and tail-risk accounting.
Synthetic contract only. Policies observe cue, chosen action and feedback prefix. Latent regime is scoring-only.
"""
from __future__ import annotations
import hashlib, json, math, random
from dataclasses import dataclass, asdict
from pathlib import Path

STATUS='PARTIAL'; RELEASE_GATE='BLOCKED'
POLICIES=('always_read','pause_on_surprise','hysteresis_probe','dynamic_gate')
COST={'read':1.0,'payload':0.25,'detector':0.08,'recovery':0.5,'serialization':0.1,'write':0.2,'queue':0.05}

@dataclass
class PersonResult:
    person:int; scenario:str; policy:str; loss:float; total_cost:float; coverage:float
    false_recovery:int; missed_recovery:int; recovery_delay:int; reads:int; probes:int

def world(seed, person, scenario, horizon=80):
    # random.Random accepts a scalar seed only.  The tuple is encoded
    # deterministically so the ledger can reproduce every person/scenario.
    # SHA-256-derived integer avoids process-randomized hash() and records a
    # cross-runtime stable seed derivation for future replay ledgers.
    derived=int.from_bytes(hashlib.sha256(f"{seed}:{person}:{scenario}".encode()).digest()[:8], 'big')
    rng=random.Random(derived); reversal=40
    latent=[]; rewards=[]
    bias=rng.uniform(-.35,.35)
    for t in range(horizon):
        regime=-1 if scenario=='reversal' and t>=reversal else 1
        if scenario=='transient_noise' and 40<=t<46: regime=1
        latent.append(regime)
        p=0.72 if regime==1 else 0.28
        if scenario=='transient_noise' and 40<=t<46: p=0.5
        rewards.append(int(rng.random()<p))
    return latent,rewards,reversal

def run_one(seed, person, scenario, policy, horizon=80):
    latent, rewards, reversal=world(seed,person,scenario,horizon=horizon)
    rng=random.Random(seed*100000+person*97+len(scenario)*11+len(policy))
    memory=.72; active=True; cooldown=0; probes=reads=detector=serialization=queue=writes=0
    loss=0.; false=missed=0; delay=None; recovered=False
    for t,y in enumerate(rewards):
        # decision uses prefix only. Prediction is memory if active, neutral otherwise.
        pred=memory if active else .5
        loss+=(y-pred)**2
        surprise=abs(y-pred)
        detector+=1; serialization+=1
        recovery_cost=False
        was_inactive = not active
        if active:
            reads+=1; queue+=1
            memory=.88*memory+.12*y; writes+=1
        else:
            # probe at most once per cooldown cycle
            if cooldown<=0 and (policy in ('hysteresis_probe','dynamic_gate') or (t%8==0)):
                probes+=1; reads+=1; queue+=1; serialization+=1; recovery_cost=True
                active=True; memory=.5+.5*memory; cooldown=4
                recovery_cost=True
            else: recovery_cost=False
        # Recovery during the transient-noise window is a false-recovery
        # candidate under the frozen synthetic scoring rule.
        if recovery_cost and scenario=='transient_noise' and 40<=t<46: false+=1
        # Count missed post-reversal recovery opportunities before the first
        # successful probe. This is a delay count, not a claim of causal
        # opportunity in human data.
        if was_inactive and scenario=='reversal' and t>=reversal and not recovered and not recovery_cost:
            missed+=1
        if scenario=='reversal' and t>=reversal and active and delay is None: delay=max(0,t-reversal); recovered=True
        # pause decisions based only observed surprise
        if active:
            if policy=='pause_on_surprise' and surprise>.55: active=False; cooldown=4
            elif policy=='hysteresis_probe' and surprise>.5: active=False; cooldown=3
            elif policy=='dynamic_gate' and surprise>.62: active=False; cooldown=2
        elif cooldown>0: cooldown-=1
    if scenario=='reversal' and not recovered: delay=horizon-reversal
    if delay is None: delay=0
    coverage=reads/len(rewards)
    total=reads*COST['read']+reads*COST['payload']+detector*COST['detector']+probes*COST['recovery']+serialization*COST['serialization']+writes*COST['write']+queue*COST['queue']
    return PersonResult(person,scenario,policy,loss/len(rewards),total,coverage,false,missed,delay,reads,probes)

def aggregate(results):
    by={}
    for p in POLICIES:
        rows=[r for r in results if r.policy==p]; losses=sorted(r.loss for r in rows)
        reversal_rows=[r for r in rows if r.scenario=='reversal']
        cvar=sum(losses[int(.95*len(losses)):])/max(1,len(losses)-int(.95*len(losses)))
        by[p]={'n':len(rows),'mean_loss':sum(losses)/len(losses),'worst_person_loss':max(losses),'cvar95_loss':cvar,
               'mean_cost':sum(r.total_cost for r in rows)/len(rows),'mean_coverage':sum(r.coverage for r in rows)/len(rows),
               'false_recovery_rate':sum(r.false_recovery for r in rows)/len(rows),
               # Event rate is the fraction of person-scenarios with at least
               # one skipped post-reversal opportunity. Keep the mean number
               # of skipped steps separately so a rate is never confused with
               # a delay count.
               'missed_recovery_rate':sum(int(r.missed_recovery>0) for r in reversal_rows)/max(1,len(reversal_rows)),
               'mean_missed_recovery_steps':sum(r.missed_recovery for r in reversal_rows)/max(1,len(reversal_rows)),
               'mean_recovery_delay':sum(r.recovery_delay for r in rows)/len(rows),'mean_reads':sum(r.reads for r in rows)/len(rows)}
    return by

def run(seed=203106, persons=72, horizon=96):
    results=[]
    for scenario in ('stable','reversal','transient_noise'):
        for person in range(persons):
            for policy in POLICIES: results.append(run_one(seed,person,scenario,policy,horizon=horizon))
    summary=aggregate(results)
    return {'status':STATUS,'release_gate':RELEASE_GATE,'parameters':{'round':'R31','seed':seed,'seed_derivation':'int.from_bytes(SHA256(f"{seed}:{person}:{scenario}")[:8],big)','persons':persons,'horizon':horizon,'scenarios':['stable','reversal','transient_noise'],'cost_vector':COST,'future_features_used':False},'policies':summary,'results':[asdict(r) for r in results],'limitations':['synthetic Bernoulli worlds','latent regimes used only for scoring','software proxy costs, no hardware or durable storage','no external person-level causal validation']}

def main():
    out=run(); Path(__file__).with_name('exp06_recovery_cost_r31_results.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n',encoding='utf-8'); print(json.dumps({'status':out['status'],'release_gate':out['release_gate'],'policies':out['policies']},sort_keys=True))
if __name__=='__main__': main()


