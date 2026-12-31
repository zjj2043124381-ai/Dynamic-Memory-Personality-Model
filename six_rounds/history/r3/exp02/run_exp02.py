import json, math, random, hashlib
from pathlib import Path
SEED=20270103; N=120; T=80; CAL=20; BUDGET=8

def simulate():
    rng=random.Random(SEED); people=[]
    for pid in range(N):
        trait=rng.gauss(0.0,0.9); shift=rng.choice([0,0,0,1,1]); change=rng.randint(28,60); reliability=max(0.2,min(0.95,0.72+rng.gauss(0,0.12))); people.append((trait,shift,change,reliability))
    rows={k:[] for k in ["no_memory","full_read","risk_capped","mean_only"]}; per={k:{"loss":[],"reads":0,"benefit":0.0} for k in rows}; calibration=[]
    for trait,shift,change,reliability in people:
        obs=[]
        for t in range(CAL):
            latent=trait-(0.8 if shift and t>=change else 0); obs.append(0.010+0.018*latent+rng.gauss(0,0.012))
        calibration.append(sum(obs)/len(obs))
    sorted_est=sorted(calibration); q20=sorted_est[max(0,int(0.20*N)-1)]; q10=sorted_est[max(0,int(0.10*N)-1)]
    for i,(trait,shift,change,reliability) in enumerate(people):
        est=calibration[i]
        for name in rows:
            losses=[]; reads=0; benefit=0.0
            for t in range(T):
                latent=trait-(0.8 if shift and t>=change else 0); base=0.50+rng.gauss(0,0.01); memory_gain=0.016*latent+rng.gauss(0,0.004)
                if name=="no_memory": use=False
                elif name=="full_read": use=True
                elif name=="mean_only": use=est>0.0
                else:
                    use=est>q20 and latent>-0.55
                    if not use and t%16==0 and est>q10: use=True
                if use and reads>=BUDGET: use=False
                if use: reads+=1; loss=base-memory_gain; benefit+=memory_gain
                else: loss=base
                losses.append(loss)
            per[name]["loss"].append(sum(losses)/T); per[name]["reads"]+=reads; per[name]["benefit"]+=benefit
    summaries={}; baseline=per["no_memory"]["loss"]
    for name in rows:
        vals=per[name]["loss"]; diffs=[b-v for b,v in zip(baseline,vals)]; sv=sorted(vals)
        summaries[name]={"mean_loss":sum(vals)/N,"p10_loss":sv[max(0,int(.10*N)-1)],"p90_loss":sv[max(0,int(.90*N)-1)],"harmed_vs_no_memory":sum(d<0 for d in diffs),"service_coverage":sum(d>0 for d in diffs)/N,"mean_gain_vs_no_memory":sum(diffs)/N,"mean_reads":per[name]["reads"]/N,"status":"PARTIAL"}
    diffs=[per["full_read"]["loss"][i]-per["risk_capped"]["loss"][i] for i in range(N)]; boot=[]
    for b in range(1000): boot.append(sum(diffs[rng.randrange(N)] for _ in range(N))/N)
    boot.sort(); summaries["risk_capped_vs_full_read"]={"mean_loss_difference_full_minus_risk_capped":sum(diffs)/N,"bootstrap95":[boot[25],boot[975]],"status":"PARTIAL"}
    meta={"seed":SEED,"n_participants":N,"steps":T,"calibration_steps":CAL,"read_budget":BUDGET,"quantile_caps":{"q10":q10,"q20":q20},"synthetic_only":True,"status":"PARTIAL","blockers":["no_real_person_holdout","no_longitudinal_consent","protocol_cost_scale"]}
    return {"metadata":meta,"results":summaries}
if __name__=="__main__":
    out=Path(__file__).parent; result=simulate(); (out/"results.json").write_text(json.dumps(result,indent=2),encoding="utf-8"); (out/"sha256.txt").write_text(hashlib.sha256((out/"results.json").read_bytes()).hexdigest()+"\n",encoding="ascii"); print(json.dumps(result["results"],indent=2))
