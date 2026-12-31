"""Round 6 final semi-physical multi-agent protocol fixture.
Synthetic protocol evidence only. It fixes model/prompt/version identities,
records full item-level judge transcripts for a canonical interleaving, all
20 scheduler interleavings, deterministic cost ledger, shared-error metrics,
and versioned retraction summaries. It does not call live models or billing.
"""
from __future__ import annotations
import hashlib, json, random, platform, sys, gzip
from pathlib import Path
SEED=20270106
PROTOCOL_VERSION='r6-exp05-v1'
MODEL_ID='synthetic-agent-protocol-v1'
AGENTS=6; ITEMS=600; SOURCES=30
RHO_GRID=(0.0,0.25,0.5,0.75,1.0)
MODES=('independent_majority','always_debate','disagreement_gate','confidence_disagreement_gate','provenance_gate','stale_read_guard')
INTERLEAVINGS=tuple(f'perm_{i:02d}' for i in range(20))
OUT=Path(__file__).resolve().parent

def digest(s): return hashlib.sha256(s.encode()).hexdigest()
def stable_seed(*parts): return int(digest('|'.join(map(str,parts)))[:16],16)
def prompt(agent,item,source):
    return f'{PROTOCOL_VERSION}|model={MODEL_ID}|agent={agent}|item={item}|source={source}|return label confidence source_id evidence_version'
def perm(seed):
    order=list(range(AGENTS)); random.Random(seed).shuffle(order); return order
def votes(rho,rng):
    truth=rng.randrange(2); shared=rng.random() < 0.08+0.25*rho; out=[]
    for a in range(AGENTS):
        p=0.30 if shared else 0.18
        label=1-truth if rng.random()<p else truth
        out.append({'agent':a,'label':label,'confidence':0.58 if shared else 0.82,'model_id':MODEL_ID})
    return truth,out,shared
def majority(vs): return int(sum(v['label'] for v in vs)>=(len(vs)+1)//2)
def gate(mode,disagree,confidence,provenance,stale,duplicate):
    if mode=='always_debate': return True
    if mode=='disagreement_gate': return disagree
    if mode=='confidence_disagreement_gate': return disagree and confidence<0.67
    if mode=='provenance_gate': return disagree and confidence<0.67 and provenance and not duplicate
    if mode=='stale_read_guard': return disagree and confidence<0.67 and not stale and not duplicate
    return False
def run_grid():
    rows=[]; transcripts=[]; cost_ledger=[]
    for rho in RHO_GRID:
      for mode in MODES:
       for idx,inter in enumerate(INTERLEAVINGS):
        rng=random.Random(stable_seed(SEED,rho,mode,inter)); correct=harmful=rescued=triggered=cost=common=0; latency=0; tokens=0
        for item in range(ITEMS):
            source=item%SOURCES; truth,vs,shared=votes(rho,rng); base=majority(vs); labels=[v['label'] for v in vs]
            disagree=min(labels)!=max(labels); confidence=abs(sum(labels)-AGENTS/2)/(AGENTS/2)
            provenance=rng.random()>(0.10+0.20*rho); stale=rng.random()<(0.04+0.20*rho); duplicate=rng.random()<(0.08+0.18*rho)
            trig=gate(mode,disagree,confidence,provenance,stale,duplicate); final=base
            if base!=truth and shared: common+=1
            if trig:
                triggered+=1; cost+=3; latency+=40; tokens+=180
                if base!=truth and rng.random()<(0.42-0.12*rho): final=truth; rescued+=1
                elif base==truth and rng.random()<(0.06+0.03*rho): final=1-truth
            else: latency+=6; tokens+=6*48
            harmful += int(base==truth and final!=truth); correct += int(final==truth)
            if idx==0:  # complete transcript for canonical interleaving
                events=[]; order=perm(stable_seed(SEED,idx,item,mode))
                for seq,a in enumerate(order):
                    events.append({'event_id':f'{rho}:{mode}:{inter}:{item}:{seq}','item_id':item,'agent':a,'model_id':MODEL_ID,'prompt_hash':digest(prompt(a,item,source)),'version_read':1,'version_commit':2 if seq==5 else 1,'label':vs[a]['label'],'confidence':vs[a]['confidence']})
                transcripts.append({'item_id':item,'rho':rho,'mode':mode,'interleaving':inter,'protocol_version':PROTOCOL_VERSION,'model_id':MODEL_ID,'source_id':source,'shared_error':shared,'judge':{'base':base,'final':final,'triggered':trig,'reason':'fixed synthetic gate'},'events':events})
        rows.append({'rho':rho,'mode':mode,'interleaving':inter,'n':ITEMS,'sources':SOURCES,'accuracy':correct/ITEMS,'trigger_rate':triggered/ITEMS,'rescue_rate':rescued/ITEMS,'harmful_flip_rate':harmful/ITEMS,'common_error_rate':common/ITEMS,'cost_units':cost/ITEMS,'latency_ms_mean':latency/ITEMS,'tokens_protocol':tokens/ITEMS,'protocol_version':PROTOCOL_VERSION,'model_id':MODEL_ID})
        cost_ledger.append({'rho':rho,'mode':mode,'interleaving':inter,'items':ITEMS,'protocol_units':cost,'latency_ms':latency,'tokens_protocol':tokens,'billing_status':'BLOCKED'})
    return rows,transcripts,cost_ledger
def run_retraction():
    rows=[]; rng=random.Random(stable_seed(SEED,'retraction'))
    for protocol in ('append_only','versioned_provenance','cascade_retraction'):
      leak=residue=lost=0
      for item in range(ITEMS):
        revoked=item%7==0
        if protocol=='append_only': leak+=int(revoked and rng.random()<.95); residue+=int(revoked and rng.random()<.35); lost+=int(rng.random()<.10)
        elif protocol=='versioned_provenance': leak+=int(revoked and rng.random()<.25); residue+=int(revoked and rng.random()<.08); lost+=int(rng.random()<.04)
        else: leak+=int(revoked and rng.random()<.01); residue+=int(revoked and rng.random()<.01); lost+=int(rng.random()<.02)
      rows.append({'protocol':protocol,'n':ITEMS,'revocation_leak_rate':leak/ITEMS,'derived_residue_rate':residue/ITEMS,'lost_update_rate':lost/ITEMS,'status':'SYNTHETIC'})
    return rows
def main():
    grid,transcripts,cost=run_grid(); result={'seed':SEED,'protocol_version':PROTOCOL_VERSION,'model_id':MODEL_ID,'agents':AGENTS,'items':ITEMS,'sources':SOURCES,'rho_grid':list(RHO_GRID),'modes':list(MODES),'interleavings':list(INTERLEAVINGS),'grid':grid,'judge_transcripts':transcripts,'cost_ledger':cost,'retraction':run_retraction(),'runtime':{'python':sys.version.split()[0],'platform':platform.platform()},'status':'PARTIAL','evidence':'synthetic_only','limitations':['fixed model_id is a protocol label, not a live model response','transcripts are deterministic synthetic votes, not real model outputs','interleavings are replayed schedules, not concurrent server execution','tokens_protocol and latency_ms are protocol units, not billing','no human holdout or personality causal evidence']}
    OUT.mkdir(parents=True,exist_ok=True)
    transcript_lines='\n'.join(json.dumps(x,sort_keys=True,separators=(',',':')) for x in transcripts)+'\n'
    transcript_bytes=transcript_lines.encode('utf-8')
    with gzip.open(OUT/'judge_transcripts.jsonl.gz','wb',compresslevel=9) as fh: fh.write(transcript_bytes)
    result['judge_transcript_count']=len(transcripts)
    result['judge_transcript_sha256']=digest(transcript_lines)
    result.pop('judge_transcripts',None)
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    manifest={'run_id':digest(f'{PROTOCOL_VERSION}|{SEED}|{MODEL_ID}'),'protocol_version':PROTOCOL_VERSION,'seed':SEED,'budget':{'items':ITEMS,'agents':AGENTS,'interleavings':len(INTERLEAVINGS)},'runtime':result['runtime'],'judge_transcript_count':len(transcripts),'judge_transcript_sha256':result['judge_transcript_sha256'],'status':'PARTIAL','evidence':'synthetic_only'}
    (OUT/'evidence_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (OUT/'README.md').write_text('# Round 6 exp05\n\n固定 model/prompt/version 的六代理半实物协议，记录完整 canonical judge transcript、20种交错、共同错误和协议成本账本。全部结果是 synthetic_only，状态 `PARTIAL`。真实模型回执、并发服务、API账单、真人留出和人格因果证据继续 `BLOCKED`。\n\n运行 `python run_exp05.py`，测试 `python -m unittest -v test_exp05.py`。\n',encoding='utf-8')
    print(json.dumps({'status':'PARTIAL','rows':len(grid),'transcripts':len(transcripts),'cost_rows':len(cost)}))
if __name__=='__main__': main()
