"""R91 reproducibility checks. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from . import study, meter, cohort

REG = "e20204dc3485ef940bb3fb20f1f6db90b39969d1"
PINS = {
    "research/round91/PROTOCOL.md": "a86d44bb4f11d96aa3db0e066b606a27f2f1f2a4b1ba205ded76e9fd1d173350",
    "research/round91/budget.json": "2363d42d39a3b03c1eaad21bd67febb6a082483fadc24375e50de716be08cd82",
    "research/round91/cohort.py": "dd9759ad8e489d1008cc539b4980d0bfe09f3e89a2c6d220c80a9a29b679ff5f",
    "research/round91/engine.py": "5e6427fba14eee801c13a0f93eb0ef39455a7e2679362699687e5318f7a6b200",
    "research/round91/meter.py": "987913ad5ac1218443fa9ab37e8c14989439941f50f42b875d9c0acc1ecbcc67",
    "research/round91/replay.py": "faf150612e02911382bbc013d5ee6bd02acbace6ea0ee394933385f50a1387de",
    "research/round91/results.json": "5d4efa58cde40a092f9b78a63d330b528a9f14fe851c42cf34493a2761560c16",
    "research/round91/study.py": "9e6a1ee6a6a518d1e850c71512cea6cdd4eb4bb9725129f095a60db9a5770494",
    "tests/test_r91_evidence.py": "590fbaf8e6e2a352c601fcccc975a79793248942995081fa49a78c486caf0159",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def run():
    archive.check()
    result = study.report(fresh=True)
    archive.match("results", result)
    bill = archive.load("budget")
    if (result["people"] != 120 or result["seeds"] != list(cohort.FRESH)
            or set(result["panels"]) != set(cohort.MODES)
            or len(bill["jobs"]) != 33 or result["strict_cost"] or bill["strict_cost"]):
        raise ValueError("unexpected work scope")
    for panel in result["panels"].values():
        if len(panel["arms"]) != 11:
            raise ValueError("arm count")
        for arm in panel["arms"].values():
            if (arm["n"], arm["contacts"], arm["frame_bytes"],
                    arm["feedback_bytes"]) != (17280, 4320, 8640, 3600):
                raise ValueError("unequal evidence budget")
    if not meter.verify(bill, REG, fresh=True):
        raise ValueError("serving receipt mismatch")
    print("R91 nine synthetic conditions, 33 serving receipts verified. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    run()
