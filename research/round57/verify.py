"""R57 private replay, aggregate reproduction and separate post hoc diagnostics."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dmpm import forward_memory as m
from dmpm.activation_cost import encode
from research.round50.source import read
from research.round54 import ledger
from . import (ceiling, compact, cost, evaluate, lockout, reanchor, replay,
               restart, shrink, source, stress)

HERE = cost.HERE
BILL = "5f8da366b98fed72bc432790c7fd3fac086164156f808d458440bbeaf7a2f4e9"
COMPACT = "dac0ecda59b7348f0f43be2eef277845de4d8d462d6a97c8d5ff40f1f4d38746"
LOCK_SHA = "938a9f2e2f145aa6ee4cb8ed0939057161c4bc0e284b263e9e9cc53093769f3e"
LOCKED = {
    m: "5ac02380db5a04cc4447cb3ae60242d26b814ceb0b80fca6fdddddf65f3767ab",
    cost: "fb4593240e5a7f2163dd31fb84760e3f7a318d4c928a8814866b56a03c21f098",
    source: "048556f7d65d847b65fb3c0e78aad1a1e068f819328dfb9e6ac662710a4d1b92",
    stress: "503c44062fb02439c22426bc17f2e9be7e63a77ee2dad8850672c7156d0f4906",
    replay: "342f9f4c4dda34bc1857a92812bfec7d542cb4c614e1b3a9d0fc3c4972dac32a",
}


def sources():
    for module, expected in LOCKED.items():
        blob = Path(module.__file__).read_bytes().replace(b"\r\n", b"\n")
        if sha256(blob).hexdigest() != expected:
            raise ValueError("executable drift: " + module.__name__)
    if sha256((HERE/"lock.json").read_bytes()).hexdigest() != LOCK_SHA:
        raise ValueError("lock drift")


def collapse(table):
    """Test whether the two learned tests jointly reduce to a single sign test."""
    cells = {}
    for sign in (-1, 1):
        selected = [v for k, v in table.items() if k.isdigit() and (int(k) >= 1000) == (sign > 0)]
        def decision(pair):
            return all(g - e*d > m.PROBE for g, e, d in pair)
        cells[str(sign)] = dict(cells=len(selected), admitted=sum(map(decision, selected)),
                                fallback=decision(table["dir"+str(sign)]))
    equivalent = all(group["fallback"] == (key == "1") and
                     group["admitted"] == (group["cells"] if key == "1" else 0)
                     for key, group in cells.items())
    return dict(cells=cells, upward_only_after_prescreen=equivalent)


def consistent(res, extra):
    counts = extra["lockout"]["groups"]["all"]["counts"]
    panel = res["profiles"]["all"]
    if (counts["people"] != panel["people"] or
            counts["harmed_capped"] != panel["references"]["window"]["harmed"] or
            counts["harmed_uncapped"] != panel["arms"]["uncapped"]["vs_window"]["harmed"] or
            counts["uncapped_crossings"] != res["account"]["unlimited_crossed"] or
            extra["restart"]["all"]["harmed_before"] != counts["harmed_capped"]):
        raise ValueError("paired participants disagree")
    if extra["direction"]["upward_only_after_prescreen"] and panel["counts"]["down"]:
        raise ValueError("sign contradiction")
    for name, data in res["profiles"].items():
        target = extra["ceiling"][name]
        if any(abs(data["arms"][a]["raw"]["mean"]-target[a]) > 1e-12
               for a in ("logit", "window")):
            raise ValueError("wrong anchor")
        if target["oracle"] > data["arms"]["forward"]["raw"]["mean"]+1e-12:
            raise ValueError("invalid hindsight bound")
        if extra["restart"][name]["peak"]["maximum"] > m.LIMIT + m.EPS:
            raise ValueError("restart overrun")
        for a in extra["reanchor"]["panels"][name].values():
            if max(a["max_reserved"], a["peak"]) > m.LIMIT + m.EPS:
                raise ValueError("alternative account overrun")


def diagnostics(rows, model, dev, paired):
    return dict(status="PARTIAL", release="BLOCKED",
                scope="Post hoc on the scored R57 cohort. No new holdout or release gate.",
                direction=collapse(model["table"]), compact=dict(**compact.check(rows, model),
                process=paired), shrink=shrink.report(rows, model), lockout=lockout.report(rows, model),
                restart=restart.report(rows, model), ceiling=ceiling.report(rows, model),
                reanchor=reanchor.report(rows, model, dev))


def artifacts(test, lock, bill, side, archived=True):
    meta, rows = read(test, "test")
    _, dev = read(Path(test).parent/"dev", "dev")
    model = lock["models"]["1"]
    ledger.check(bill, test, lock, m, BILL if archived else None)
    ledger.check(side, test, lock, compact, COMPACT if archived else None)
    scores = {a:m.losses(rows, model, a) for a in m.ARMS}
    passes = cost.verify(bill, scores, meta, lock)
    small = {a:compact.losses(rows, model, a) for a in compact.ARMS}
    paired = compact.verify(side, small, meta, lock)
    results, raw = evaluate.results(rows, model, passes)
    if any(raw[k] != scores[k] for k in scores) or small["compact"] != scores["forward"]:
        raise ValueError("raw and metered predictions disagree")
    detail = diagnostics(rows, model, dev, paired)
    consistent(results, detail)
    return {"results.json":results, "synthetic.json":stress.report(), "analysis.json":detail}


def run(archive, destination=None):
    sources()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        source.build(archive, root/"dev", "dev")
        lock = cost.train(root/"dev")
        if encode(lock)+b"\n" != (HERE/"lock.json").read_bytes():
            raise ValueError("development refit disagreement")
        source.build(archive, root/"test", "test")
        if encode(replay.rebuild(archive)) != (root/"test"/"blocks").read_bytes():
            raise ValueError("independent reconstruction disagreement")
        out = Path(destination) if destination else HERE
        if destination:
            out.mkdir()
            cost.measure(root/"test", out/"budget.json")
            compact.measure(root/"test", out/"compact_budget.json")
        budgets = []
        for name, expected in (("budget.json", BILL), ("compact_budget.json", COMPACT)):
            payload = (out/name).read_bytes()
            if not destination and sha256(payload).hexdigest() != expected:
                raise ValueError("receipt drift in "+name)
            budgets.append(json.loads(payload))
        files = artifacts(root/"test", lock, *budgets, archived=not destination)
        for name, obj in files.items():
            payload = encode(obj)+b"\n"
            if destination:
                (out/name).write_bytes(payload)
            elif payload != (HERE/name).read_bytes():
                raise ValueError("aggregate mismatch in "+name)
    print("R57 refit, packet, paths, aggregates and 42 + 18 receipts checked. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--fresh", type=Path)
    args = parser.parse_args()
    run(args.archive, args.fresh)
