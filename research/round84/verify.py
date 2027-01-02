"""Verify R84 archived aggregates and implementation. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from . import audit, engine

REG = "3dd7990e3f30d79e063930326e88eeaef7741810"
PINS = {
    "research/round84/PROTOCOL.md": "399d971a5a5ddde4d8d3f042b15980d3fadb9bffa5c702dab1fbc9c2c6648c26",
    "research/round84/__init__.py": "ebe0f467e82caa838e423b29178d889ba45accff43cc44e554b646f08e13d6c3",
    "research/round84/audit.py": "afc3435ec8e704ffec39b80f7b81ec44bdee23739c3bd7974753876bb059da71",
    "research/round84/engine.py": "3fd5e081901b4b138372ef330d226d0cce131a9530f38c06b4ec9c0d41ae4cba",
    "research/round84/replay.py": "bf15f98c927929f85d1b13f43ec6535836148c3e884d0a6e80b9ae7af6984d42",
    "research/round84/witness.py": "bf6a90a1d14f01578cc1a371db727966ccbacbe731e5814d067e0dc717ef9023",
    "tests/test_r84_timing.py": "9e2f4733cda25b7724f75bee7c7f3f3c9b478b70216daf968bd6ede066722802",
    "research/round84/results.json": "a2452ec8f6e8d2fcc8b0146fa4424342b3fc428809e0cdc83a1302fb92246a09",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def check(x):
    if x["seeds"] != list(engine.FORMAL) or x["strict_cost"] is not False:
        raise ValueError("incorrect split or cost status")
    groups = x["scenes"]
    if set(groups) != set(engine.SCENES):
        raise ValueError("missing stress scenario")
    for panel in groups.values():
        if set(panel) != {"first", "recovery"}:
            raise ValueError("missing decision stage")
        for stage in panel.values():
            if (stage["checks"] != {"ledgers": 6720, "quota_solutions": 390}
                    or set(stage["arms"]) != set(engine.ARMS)
                    or stage["arms"]["conditional"]["operations"]["orders"] != 240):
                raise ValueError("unverified allocation or coverage")


def run():
    archive.check()
    result = audit.report(engine.FORMAL)
    check(result)
    archive.match("results", result)
    print("R84 paired simulation and independent replay verified. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    run()
