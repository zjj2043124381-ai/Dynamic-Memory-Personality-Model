"""R72 audit of locked public artifacts. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from statistics import fmean
from . import timing, dose

REG = "60dff4a99227d5f8bedbbb39e7bc02f8c6df0b7f"
PINS = {
    "research/round72/PROTOCOL.md": "65960bf2e78254abbaced39d638bc18e981ddca78130573fa85d12592d1b2df5",
    "research/round72/__init__.py": "05ddc7d0aa36b48796727f9dc73aefa78969418d7bf69b00b9bb1efc9f961670",
    "research/round72/dose.py": "87a11a4fe8d7481ac7b79c5a371a8b86a4b26de86a3d3a48e0837fa04e84b66c",
    "research/round72/timing.py": "786e17c83eaeb40bed3b8fbee301402745836ec94a85857ece7b5bdcd73c767b",
    "tests/test_r72_dose.py": "65ad6b8b1b135783d38782fb40f7937cfd5f2200d6cf8c05a8a74f41354b7333",
    "tests/test_r72_timing.py": "3ee3d56980fa74196d34677557843b7a6aab5946b4534529f56177b4113c0652",
    "research/round72/results.json": "81cce81c6ceee0fbc3eca1a1a7a4662d9d6469bf257d6db693afb63ff4b140e3",
    "research/round72/dose.json": "864085a01603e5f0993dffd04d5a8f096e7fd54d03cfe24f2784985d8c11b5cd",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)

FRESH = tuple(range(72071, 72101))


def gates(main, detail):
    """Lower charged losses are better. Matched timing is a saving."""
    if main["seeds"] != list(FRESH) or main["seeds"] != detail["seeds"]:
        raise ValueError("seed mismatch")
    out = {}
    for k in timing.SCENARIOS:
        a, b = main["panels"][k], detail["panels"][k]
        scores = a["versus_no_check"]
        h = scores["history"]
        if (b["people"] != h["people"] or h["people"] != 2880 or
                any(a["spend"][name]["orders"] != h["people"]*6 for name in timing.ONLINE)):
            raise ValueError("changed person or quota")
        for arm in ("history", "current"):
            cc = b[arm]["counts"]
            value = b[arm]["gain_over_uniform"]
            spend = a["spend"][arm]
            if (cc["hurt_with_fee"] != scores[arm]["harmed"] or
                    cc["hurt_before_fee"]+cc["fee_only"] != cc["hurt_with_fee"] or
                    cc["moved"] != spend["fixed"]+spend["spoiled"] or
                    cc["possible"] != spend["flippable"] or
                    abs(value["support"]+value["dose"]+value["timing"]-value["total"]) > 1e-10):
                raise ValueError("dose or fee mismatch")
        rules = {c: dict(mean=h["mean"] < scores[c]["mean"], harm=h["harmed"] <= scores[c]["harmed"],
                         tail=h["tail5"] <= scores[c]["tail5"]) for c in timing.ONLINE if c != "history"}
        by_history, by_current = [b[m]["timing_gain_by_seed"] for m in ("history", "current")]
        delta = [by_history[str(s)]-by_current[str(s)] for s in FRESH]
        timing_gain = b["history"]["gain_over_uniform"]["timing"]
        check = timing_gain > 0 and timing_gain > b["current"]["gain_over_uniform"]["timing"]
        out[k] = dict(online=rules, timing=check, timing_minus_current=fmean(delta),
                      positive_seeds=sum(x > 0 for x in delta),
                      passes=check and all(all(v.values()) for v in rules.values()))
    return dict(status="PARTIAL", release="BLOCKED", registration=REG, panels=out,
                joint=all(s["passes"] for s in out.values()))


def run():
    archive.check()
    a = timing.report(FRESH, timing.SCENARIOS)
    b = dose.report(FRESH, timing.SCENARIOS)
    archive.match("results", a)
    archive.match("dose", b)
    archive.match("gates", gates(a, b))
    print("R72: timing, doses, price and paired seeds verified. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    run()
