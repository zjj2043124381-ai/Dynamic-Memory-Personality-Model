"""Reconstruct R58 from private files and verify primary and companion receipts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dmpm import recoverable as m
from dmpm.activation_cost import encode
from research.round50.source import read
from research.round54 import ledger
from . import (attainable, blend, chain, cost, evaluate, lean, matched, patience,
               person_value, recovery,
               replay, scenarios, source)

HERE = cost.HERE
BILL = "f447ed51f420eb323b8460072f50ae33fce1eb7cb6168b041257a15347fb1109"
LEAN = "3396d5d2e673086e9d33c746e86adb6d965f93acc49aff40be034e19d89e6a0f"
LOCK_SHA = "0a1b8c8bfbcac98426f4049aaecfc6907ab61767295db7484633205b32ff6ed8"
LOCKED = {
    m: "45ed9daff8d6bba480da8ff4d4506a436471cb97f2decd63e7938c016177ad82",
    cost: "eca3b5028cc723980e1136d67ca97b6cbb460bdb07174fee02d73f6951b651f3",
    source: "8e0fca6cbfed81f8d2970191f07c0564ead55617f98ded68359f5a03fcb630fe",
    replay: "217437940d0d81aec27faac8496d18dfb54ab327b113a5ea9095f9db1c4c1bbd",
    scenarios: "99b9766b684c258f4b6df14b4e5f792f04a3733c485128b4feded4a815f3429a",
}


def sources():
    for module, expected in LOCKED.items():
        blob = Path(module.__file__).read_bytes().replace(b"\r\n", b"\n")
        if sha256(blob).hexdigest() != expected:
            raise ValueError("executable drift: " + module.__name__)
    if sha256((HERE/"lock.json").read_bytes()).hexdigest() != LOCK_SHA:
        raise ValueError("lock drift")


def consistent(results, detail):
    for name in ("all","short"):
        p = results["panels"][name]
        a = detail["attainable"][name]
        b = detail["matched"][name]
        h = detail["recovery"][name]["adaptive"]
        w = detail["patience"][name]["adaptive"]
        if (p["people"] != a["people"] or b["people"] != p["people"]
                or a["forecasts"] != p["counts"]["forecasts"]
                or b["blocks"] != h["counts"]["starts"]
                or b["recipients"] != w["recipients"] or b["recipients"] != p["counts"]["reached"]
                or p["counts"]["probes"] != h["counts"]["queries"]
                or w["harmed"] != p["arms"]["base"]["adaptive_minus"]["harmed"]
                or b["branches"]["chosen"]["moves"] != h["counts"]["moves"]):
            raise ValueError("coverage or harm mismatch")
        for arm in ("adaptive", "base", "logit", "window"):
            if abs(a["loss"][arm]-p["arms"][arm]["charged"]["mean"])>1e-12:
                raise ValueError("unmatched loss")
        if abs(h["charged"]["mean"]-a["loss"]["adaptive"])>1e-12:
            raise ValueError("account gap")
        for ref in ("logit","window"):
            if abs(a["paired"][ref]["adaptive"]["cvar05_gap"]-
                   p["gates"][ref]["bounds"]["paired"]["estimate"]) > 1e-12:
                raise ValueError("paired CVaR mismatch")
        if (p["max_reserve"]>m.LIMIT+m.EPS or
                p["peaks"]["maximum"]>m.LIMIT+m.EPS):
            raise ValueError("budget breach")


def diagnostics(rows, model, passed, dev):
    return dict(status="PARTIAL",release="BLOCKED",
                scope="Diagnostics on scored data. No additional independent validation.",
                lean=dict(**lean.check(rows, model), process=passed),
                chain=chain.report(rows,model), blend=blend.report(rows,model,dev),
                person_value=person_value.report(rows,model,dev),
                matched=matched.report(rows,model), recovery=recovery.report(rows,model),
                patience=patience.report(rows,model), attainable=attainable.report(rows,model))


def artifacts(test, lock, bill, side, archived=True):
    meta, rows = read(test,"test")
    model = lock["models"]["1"]
    ledger.check(bill,test,lock,m,BILL if archived else None)
    ledger.check(side,test,lock,lean,LEAN if archived else None)
    scores = {k:m.losses(rows,model,k) for k in m.ARMS}
    flags = cost.verify(bill,scores,meta,lock)
    alt = {k:lean.losses(rows,model,k) for k in lean.ARMS}
    lean_flags = lean.verify(side,alt,meta,lock)
    results, raw = evaluate.results(rows,model,flags)
    if scores != raw or alt["lean"] != scores["adaptive"]:
        raise ValueError("metered forecast drift")
    _,dev = read(Path(test).parent/"dev","dev")
    detail = diagnostics(rows,model,lean_flags,dev)
    consistent(results,detail)
    return {"results.json":results, "analysis.json":detail, "synthetic.json":scenarios.report()}


def run(folder, destination=None):
    sources()
    with TemporaryDirectory() as temp:
        root = Path(temp)
        source.build(folder,root/"dev","dev")
        lock = cost.train(root/"dev")
        if encode(lock)+b"\n" != (HERE/"lock.json").read_bytes():
            raise ValueError("development refit disagreement")
        source.build(folder,root/"test","test")
        if encode(replay.rebuild(folder)) != (root/"test"/"blocks").read_bytes():
            raise ValueError("independent test packet disagreement")
        out = Path(destination) if destination else HERE
        if destination:
            out.mkdir()
            cost.measure(root/"test",out/"budget.json")
            lean.measure(root/"test",out/"lean_budget.json")
        bills = []
        for path, digest in (("budget.json",BILL),("lean_budget.json",LEAN)):
            body = (out/path).read_bytes()
            if not destination and sha256(body).hexdigest()!=digest:
                raise ValueError("receipt drift: "+path)
            bills.append(json.loads(body))
        for path,data in artifacts(root/"test",lock,*bills,archived=not destination).items():
            payload = encode(data)+b"\n"
            if destination:
                (out/path).write_bytes(payload)
            elif payload != (HERE/path).read_bytes():
                raise ValueError("aggregate drift: "+path)
    print("R58 private refit, independent input, panels, diagnostics and 42 + 30 bills checked. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--fresh",type=Path)
    args = parser.parse_args()
    run(args.folder,args.fresh)
