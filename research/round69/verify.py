"""R69 frozen evidence audit and exact aggregate replay. PARTIAL / BLOCKED."""
import json
from hashlib import sha256
from pathlib import Path

from dmpm.activation_cost import encode
from . import recall, audit, meter

HERE = Path(__file__).parent
REG = "93ab156985f7a65218a4c5de43b3385170d01cf0"
LOCKED = {
    "research/round69/PROTOCOL.md": "7f2e7e80d2be80f36a6bf26bcb5592e9a8eb2943ecbee47aa78cacf2ee56fcdb",
    "research/round69/__init__.py": "3c077fe4640e2a62bfdb2cf7413501a2da6c49a4128df1eee3b944855c15ad88",
    "research/round69/audit.py": "08c41e9e1d62016b372a3b2e49686c55cda2d8bad8bbbfe64a698a0cdf4a9162",
    "research/round69/meter.py": "92e876b1410f4520733c6cbbaa114e7d7b72ca5480018f6a662c6c59cc0cee75",
    "research/round69/recall.py": "2c4bd712059be65447e7c0a4061d4f8b9c2b52483bc13730a68903e0f94f2baf",
    "tests/test_r69_audit.py": "546206d877ca44b335d3533cdd82da9745379fdb1017c8089b1fa37142bc92e7",
    "tests/test_r69_meter.py": "9a90d93e5d615ea21860851a9756c2fde889a7a9158c868a1a6e4d86c1603fab",
    "tests/test_r69_recall.py": "cbeeb0b8d8265588bb44c40a9e006214a9548b30fae7a67aa8ad1e5dac616aab",
    "research/round69/results.json": "7a48e4e91b4724f5af80f05117b8029c2d2a75436ca402237e59c0a5482d3eb8",
    "research/round69/audit.json": "7e46c64652594e58e5821a4859a240e961d38f763c6161cf7278531c57a23480",
    "research/round69/budget.json": "d780beb3c1d4abc9cc39c8439c232c7922650bbce84152727ee1dc553ad985da"
}


def check():
    for key, expected in LOCKED.items():
        raw = (HERE.parents[1]/key).read_bytes().replace(b"\r\n", b"\n")
        if sha256(raw).hexdigest() != expected:
            raise ValueError("changed lock: "+key)


def load(key):
    return json.loads((HERE/(key+".json")).read_bytes())


def match(key, value):
    if encode(value)+b"\n" != (HERE/(key+".json")).read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError("aggregate mismatch: "+key)


def assess(z, a, bill):
    """Call after independently replaying the registered reports and clock ledger.

    recall.report checks decisions, reasons and voter sets per request.
    This second pass checks aggregation and cross-reader agreement.
    """
    loads = {str(k) for k in recall.LOADS}
    if any(set(d) != loads for d in (z["panels"], a["panels"], bill["costs"])):
        raise ValueError("incomplete load set")
    panels = {}
    for key in sorted(loads, key=int):
        primary, proof, price = z["panels"][key], a["panels"][key], bill["costs"][key]
        if set(primary) != set(recall.ARMS) or set(proof) != set(recall.ARMS):
            raise ValueError("incomplete control set")
        for arm, s in primary.items():
            c, p = s["counts"], proof[arm]
            if (s["profiles"] != 48 or p["queries"] != c["queries"] or p["queries"] != 816
                    or p["loss16"] != c["loss16"] or p["aba"] != 48
                    or p["answered_unrequested"] != c.get("substitution", 0)
                    or p["answered_wrong"] != c.get("wrong", 0)
                    or p["aba_correct"] != s["cases"]["aba"].get("correct", 0)
                    or p["checks"] != s["operations"].get("checks", 0)
                    or p["payloads"] != s["operations"].get("payloads", 0)):
                raise ValueError("readers disagree on "+key+"/"+arm)
        x, y = primary["three"], primary["scan"]
        stats = ("counts", "cases", "reasons", "brier", "harmed_vs_silence", "excess_tail5")
        if any(x[k] != y[k] for k in stats):
            raise ValueError("scanner divergence")
        scan = bool(price["paired_cost_pass"]["scan"])
        provenance = proof["three"]["aba_all_sources"] == proof["three"]["aba"] == 48
        safety = x["counts"].get("substitution", 0) == 0
        errors = lambda d: sum(d["counts"].get(k, 0) for k in ("wrong", "substitution"))
        controls = {}
        for arm in sorted(set(recall.ARMS)-{"three", "scan"}):
            v = primary[arm]
            rules = dict(strict_mean=x["brier"] < v["brier"], safe_errors=errors(x) <= errors(v),
                         harm=x["harmed_vs_silence"] <= v["harmed_vs_silence"],
                         tail=x["excess_tail5"] <= v["excess_tail5"],
                         process=bool(price["paired_cost_pass"][arm]))
            controls[arm] = dict(tests=rules, passes=all(rules.values()))
        panels[key] = dict(controls=controls, scan_cost=scan, full_aba=provenance,
                           zero_substitutions=safety,
                           joint=scan and provenance and safety and all(v["passes"] for v in controls.values()))
    return dict(status="PARTIAL", release="BLOCKED", synthetic_only=True, registration=REG,
                panels=panels, joint=all(d["joint"] for d in panels.values()))


def run():
    check()
    z = recall.report(recall.FRESH)
    a = audit.report(recall.FRESH)
    bill = load("budget")
    if not meter.verify(bill, REG, fresh=True):
        raise ValueError("ledger")
    match("results", z)
    match("audit", a)
    match("gates", assess(z, a, bill))
    print("R69: 3 loads, 48 linked profiles, 6 readers and 54 process receipts. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    run()
