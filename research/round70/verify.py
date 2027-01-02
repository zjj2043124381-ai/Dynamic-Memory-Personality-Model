"""R70 frozen evidence audit and exact aggregate replay. PARTIAL / BLOCKED."""
import json
from hashlib import sha256
from pathlib import Path

from dmpm.activation_cost import encode
from . import compare, evidence, oracle

HERE = Path(__file__).parent
REG = "10c436d3780d481be680b5c50ef952f6d0686949"
LOCKED = {
    "research/round70/PROTOCOL.md": "e3495eb20e6e09ddeba0bb55f3251b9922194e6102a2fc77e98123a76ee4b2f1",
    "research/round70/__init__.py": "6bdb0b7703d01ee6e1e906927b917976e89fcb1a319f8b0b5192adbebf3e7371",
    "research/round70/compare.py": "ab083180912f566e74e5e9ff517505000d67897244f582fd40120dae49857535",
    "research/round70/evidence.py": "cba833fac9cc17ec4c2aaf80cd71aed45a55c77517c151d47b47d634c6d4461f",
    "research/round70/oracle.py": "014867a8ab0521dd2e098046865416bf076596324c6d47aca06133b7cbe7c492",
    "tests/test_r70_compare.py": "90c21308bed23dbd5dd8b8e37c0a5d375ed49092535a75d609ff73639b562cad",
    "tests/test_r70_evidence.py": "9b91242941bca628d02a833e4861648b700cd11a03466dd288ed44f4a58c6903",
    "tests/test_r70_oracle.py": "f32f603f239aad21d6712e5789212cba69b52d7a1461342ed01bc4e2d62955d0",
    "research/round70/results.json": "e46e44ead71179fae587b930facf28bea439c0c976f900ac2942db9f5681f9aa",
    "research/round70/comparisons.json": "7301434922486517022839c6849579b1d8b4301d4698518b662494fd1676cb5c",
    "research/round70/oracle.json": "de2e03e40f7d60fe0d2c516099e82c054dc2d20cbb8eab1b921fbcdd6477c5a2"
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


def crosscheck(z, bounds, analytic):
    n = len(compare.SEEDS)*12
    if (z["seeds"] != list(compare.SEEDS) or n != bounds["independent_bases"]
            or bounds["seed"] != 70091 or bounds["bootstraps"] != 2000
            or z["independent_bases_per_seed"] != 12 or z["profiles_per_seed"] != 96
            or set(bounds["comparisons"]) != {"verified-joint", "joint-votes"}
            or set(analytic["cells"]) != set(evidence.CASES)):
        raise ValueError("changed profile or reference design")
    for name, data in bounds["comparisons"].items():
        specs = data["scenarios"]
        if set(specs) != set(evidence.CASES) | {"all"}:
            raise ValueError("missing condition")
        flags = []
        for k, row in specs.items():
            prediction = analytic["equal_regime_mean"] if k == "all" else analytic["cells"][k]["paired"]
            paired = z["paired"][k][name]
            if (paired != row["difference"] or prediction[name] != row["expected"]
                    or paired["harmed"] + paired["helped"] > paired["n"]
                    or paired["n"] != (8*n if k == "all" else n)):
                raise ValueError("changed contrast "+k)
            passed = (paired["mean"] < 0 and paired["harmed"] <= paired["helped"]
                      and row["left"]["harmed"] <= row["right"]["harmed"]
                      and row["left"]["tail5"] <= row["right"]["tail5"])
            if passed != row["passes"] or passed != all(row["gates"].values()):
                raise ValueError("changed gate "+k)
            if k != "all":
                flags.append(passed)
        if all(flags) != data["universal"]:
            raise ValueError("changed generalization claim")
    return True


def run():
    check()
    z = evidence.report(compare.SEEDS, people=96)
    bounds = compare.compare()
    analytic = oracle.report()
    crosscheck(z, bounds, analytic)
    match("results", z)
    match("comparisons", bounds)
    match("oracle", analytic)
    print("R70: 120 paired bases, eight mechanisms, whole-base draws and analytic oracle. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    run()
