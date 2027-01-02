"""R74 audit of locked public artifacts. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from research.round72 import timing
from . import option

REG = "60dff4a99227d5f8bedbbb39e7bc02f8c6df0b7f"
PINS = {
    "research/round74/PROTOCOL.md": "0a9a488be7676af2fc2457e60492c565d32fdef1862d35299ee855f01259441b",
    "research/round74/__init__.py": "e7605e8f3c54a00e23c75ef0d735a0eb9f7025543349915270863df300708529",
    "research/round74/option.py": "32431335f0c6e9ce30f2dc6be187aca770587054d3eb453866f76c3caed87b42",
    "tests/test_r74_option.py": "bce6e8d44400dbc7ea306b8e1a84de42dc29df86d75fc88863d71b3fb639b9b8",
    "research/round74/results.json": "571ec15f84844974d561ad7ab72cd832c0496ab932be48a228e26637c92a6bc8",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f",
    "research/round72/timing.py": "786e17c83eaeb40bed3b8fbee301402745836ec94a85857ece7b5bdcd73c767b"
}
archive = Archive(__file__, PINS)

FRESH = tuple(range(74071,74101))


def gates(r):
    if r["seeds"] != list(FRESH) or r["training"] != list(option.TRAIN) or r["calibration"] != option.CALIBRATE:
        raise ValueError("seed role mismatch")
    panels = {}
    for k in timing.SCENARIOS:
        info = r["panels"][k]
        scores, spend = info["vs_no_check"], info["counts"]
        h, events = scores["primary"], spend["primary"]
        if (info["people"] != 2880 or events["fixed"]+events["spoiled"] != events["flips"]
                or events["fee_micro"] != events["checks"]*timing.FEE
                or events["gross_harmed"]+events["fee_only"] != h["harmed"]
                or events["checks"] > events["checked_people"]*timing.K
                or events["flips"] > events["changed_people"]*option.LIMIT
                or len({spend[a]["checks"] for a in option.PAIRED}) != 1):
            raise ValueError("order or harm ledger")
        net = (timing.UNIT*(events["spoiled"]-events["fixed"])+events["fee_micro"])/(info["people"]*timing.N)
        if abs(h["mean"]-net) > 1e-10:
            raise ValueError("variable price error")
        controls = {a: dict(mean=h["mean"] < scores[a]["mean"], harm=h["harmed"] <= scores[a]["harmed"],
                            tail=h["tail5"] <= scores[a]["tail5"]) for a in option.ONLINE if a != "primary"}
        base = dict(coverage=events["flips"] > 0, net=h["mean"] < 0, cap=h["worst"]*timing.N <= option.WORST+1e-9)
        panels[k] = dict(controls=controls, tests=base,
                         passes=all(base.values()) and all(all(q.values()) for q in controls.values()))
    return dict(status="PARTIAL", release="BLOCKED", registration=REG, panels=panels,
                joint=all(d["passes"] for d in panels.values()))


def run():
    archive.check()
    results = option.report(FRESH, timing.SCENARIOS)
    archive.match("results", results)
    archive.match("gates", gates(results))
    print("R74: optional verification, marginal risks and fee sensitivity matched. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    run()
