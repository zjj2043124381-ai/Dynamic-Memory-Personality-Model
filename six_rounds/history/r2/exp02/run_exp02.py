"""Joint value and harm estimation with cost-sensitive memory actions.

Synthetic, deterministic fixture for the second research round.  Three heads
estimate incremental read value, false-forgetting harm, and false-restoration
harm.  The policy compares the predicted net value of read, suppress and
restore actions under explicit asymmetric costs.  Results are only a protocol
test and remain PARTIAL.
"""
from __future__ import annotations
import json, math, random
from pathlib import Path

OUT = Path(__file__).resolve().parent
SEED = 20270102

def sigmoid(x: float) -> float:
    x = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-x))

def features(c):
    return [1.0, c["recency"], c["conflict"], c["evidence"],
            c["volatility"], c["source_reliability"],
            c["recency"] * c["conflict"], c["evidence"] * c["volatility"]]

def make_cases(n=4000):
    rng = random.Random(SEED)
    rows=[]
    for i in range(n):
        state = rng.choices(("useful", "harmful", "neutral", "stale"),
                            (0.40, 0.28, 0.18, 0.14))[0]
        recency, conflict, evidence = rng.random(), rng.random(), rng.uniform(-1, 1)
        volatility, reliability = rng.random(), rng.uniform(0.25, 1.0)
        if state == "useful":
            delta = 0.045 + .14*(1-recency) + .04*evidence - .07*conflict
        elif state == "harmful":
            delta = -.055 - .15*conflict - .04*evidence
        elif state == "stale":
            delta = -.02 - .08*volatility + .02*evidence
        else:
            delta = rng.uniform(-.012, .012)
        base = .52 + .23*rng.random()
        read_loss = max(.01, base-delta)
        no_read_loss = base
        read_cost = .008 + .012*recency + .006*(1-reliability)
        increment = no_read_loss-read_loss-read_cost
        ff = max(0.0, delta) * (1.0 + .5*volatility)
        fr = max(0.0, -delta) * (1.0 + .5*conflict)
        rows.append({"id":i,"state":state,"recency":recency,"conflict":conflict,
                     "evidence":evidence,"volatility":volatility,
                     "source_reliability":reliability,"incremental_value":increment,
                     "false_forgetting_cost":ff,"false_restoration_cost":fr,
                     "read_loss":read_loss,"no_read_loss":no_read_loss,
                     "read_cost":read_cost})
    return rows

def fit_head(train, key, steps=900, lr=.08, l2=.002):
    w=[0.0]*8
    # regress bounded cost/value via sigmoid of a scaled positive target
    scale=max(0.03, max(abs(r[key]) for r in train))
    for _ in range(steps):
        grad=[0.0]*8
        for r in train:
            x=features(r); y=sigmoid(r[key]/scale)
            p=sigmoid(sum(a*b for a,b in zip(w,x)))
            err=p-y
            for j,v in enumerate(x): grad[j]+=err*v
        for j in range(8): w[j]-=lr*(grad[j]/len(train)+l2*w[j])
    return w, scale

def predict(w, scale, r):
    p=sigmoid(sum(a*b for a,b in zip(w,features(r))))
    return scale*(2*p-1)

def brier(pred, rows, key):
    vals=[(sigmoid(p/max(.03,max(abs(r[key]) for r in rows))),
           sigmoid(r[key]/max(.03,max(abs(x[key]) for x in rows)))) for p,r in zip(pred,rows)]
    return sum((a-b)**2 for a,b in vals)/len(vals)

def ece(pred, rows, key, bins=10):
    scale=max(.03,max(abs(r[key]) for r in rows)); vals=[]
    for p,r in zip(pred,rows): vals.append((sigmoid(p/scale),sigmoid(r[key]/scale)))
    out=0.0
    for b in range(bins):
        g=[x for x in vals if b/bins<=x[0]<(b+1)/bins or (b==bins-1 and x[0]==1)]
        if g: out += len(g)/len(vals)*abs(sum(x[0] for x in g)/len(g)-sum(x[1] for x in g)/len(g))
    return out

def evaluate(test, heads, costs=(1.0,1.0,1.0)):
    wv,sv= heads["incremental_value"]; wf,sf=heads["false_forgetting_cost"]; wr,sr=heads["false_restoration_cost"]
    total=0.0; actions={"read":0,"suppress":0,"restore":0}
    oracle=0.0
    for r in test:
        v=max(-.2,min(.2,predict(wv,sv,r))); ff=max(0,predict(wf,sf,r)); fr=max(0,predict(wr,sr,r))
        # read gets value, suppress pays missed useful-memory cost, restore pays harmful activation
        scores={"read":v-costs[0]*r["read_cost"],"suppress":-costs[1]*ff,"restore":-costs[2]*fr}
        action=max(scores,key=scores.get); actions[action]+=1
        actual={"read":r["incremental_value"],"suppress":-r["false_forgetting_cost"],"restore":-r["false_restoration_cost"]}[action]
        total+=actual
        oracle+=max(r["incremental_value"],-r["false_forgetting_cost"],-r["false_restoration_cost"])
    return {"mean_net_value":total/len(test),"oracle_upper_bound":oracle/len(test),"actions":actions}

def run():
    rows=make_cases(); split=int(.7*len(rows)); train,test=rows[:split],rows[split:]
    heads={k:fit_head(train,k) for k in ("incremental_value","false_forgetting_cost","false_restoration_cost")}
    preds={k:[predict(*heads[k],r) for r in test] for k in heads}
    result={"status":"PARTIAL","synthetic_only":True,"seed":SEED,"n_cases":len(rows),
            "split":{"train":len(train),"test":len(test),"ordered":True},
            "heads":list(heads),
            "calibration":{k:{"brier":brier(preds[k],test,k),"ece":ece(preds[k],test,k)} for k in heads},
            "policies":{
              "joint_cost_sensitive":evaluate(test,heads,(1.0,1.25,1.5)),
              "equal_cost":evaluate(test,heads,(1.0,1.0,1.0)),
            },
            "limitations":["synthetic counterfactuals","no human or external holdout",
                            "cost units are protocol-defined","heads are simple linear sigmoid estimators"]}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"labels.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    (OUT/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    (OUT/"README.md").write_text("# Round 2 Exp02\n\nJoint synthetic estimator for incremental read value, false-forgetting harm, and false-restoration harm. The policy uses explicit asymmetric costs. This is a deterministic protocol fixture only. Status remains `PARTIAL` and no human or external holdout is claimed.\n\nRun `python run_exp02.py` and `python -m unittest -v test_exp02.py`.\n",encoding="utf-8")
    return result

if __name__ == "__main__": print(json.dumps(run(),indent=2))
