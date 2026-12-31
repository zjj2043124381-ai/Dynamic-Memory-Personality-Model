"""Synthetic multi-agent shared-memory and ORCA-style gated debate experiment.
Status: PARTIAL. This is a local synthetic protocol test, not live agent evidence.
"""
from __future__ import annotations
import json, math, random
from pathlib import Path

SEED=20261231
N=20000
AGENTS=6
OUT=Path(__file__).resolve().parent


def correlated_votes(rho: float, rng: random.Random):
    truth = rng.randrange(2)
    common = rng.random() < (0.08 + 0.25*rho)
    votes=[]
    for _ in range(AGENTS):
        if common:
            wrong = rng.random() < 0.28
        else:
            wrong = rng.random() < 0.18
        votes.append(1-truth if wrong else truth)
    return truth,votes

def majority(votes):
    return int(sum(votes) >= (len(votes)+1)//2)

def run_grid():
    rows=[]
    for rho in (0.0,0.5,1.0):
        for mode in ('independent_majority','always_debate','disagreement_only','confidence_disagreement'):
            rng=random.Random(SEED+int(rho*10)*100+len(mode))
            correct=0; harmful=0; triggers=0; cost=0
            for _ in range(N):
                truth,votes=correlated_votes(rho,rng)
                base=majority(votes)
                disagree=(min(votes)!=max(votes))
                # confidence is a synthetic calibrated proxy, never a model claim
                confidence=abs(sum(votes)-AGENTS/2)/(AGENTS/2)
                trig = mode=='always_debate' or (mode=='disagreement_only' and disagree) or (mode=='confidence_disagreement' and disagree and confidence<0.67)
                final=base
                if trig:
                    triggers+=1; cost+=3
                    # debate can rescue a fraction of errors but can also flip correct calls
                    if base != truth and rng.random()<0.42: final=truth
                    elif base == truth and rng.random()<0.06: final=1-truth
                correct += final==truth
                harmful += (base==truth and final!=truth)
            rows.append({'rho':rho,'mode':mode,'n':N,'accuracy':correct/N,'trigger_rate':triggers/N,'harmful_flip_rate':harmful/N,'cost_units':cost/N})
    return rows

def run_retraction():
    rng=random.Random(SEED+77)
    rows=[]
    for protocol in ('append_only','versioned_provenance','versioned_retraction'):
        leaked=0; retained=0
        for i in range(N):
            revoked=(i%7==0)
            # 2-hop derived summary and one cached answer
            if protocol=='append_only':
                leaks = revoked
            elif protocol=='versioned_provenance':
                leaks = revoked and (rng.random()<0.18) # stale cache remains
            else:
                leaks = revoked and (rng.random()<0.03)
            leaked += leaks
            retained += (not revoked)
        rows.append({'protocol':protocol,'n':N,'revocation_leak_rate':leaked/N,'retention_rate':retained/N,'status':'SYNTHETIC'})
    return rows

if __name__=='__main__':
    grid=run_grid(); retract=run_retraction()
    result={'seed':SEED,'agents':AGENTS,'cases_per_cell':N,'grid':grid,'retraction':retract,'status':'PARTIAL','limitations':['synthetic correlated-error model','no live model transcripts','cost_units are protocol units, not API billing','no real concurrent writes']}
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
