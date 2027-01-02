"""Verify R82 archived aggregates and implementation. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from . import audit, engine

REG = "3dd7990e3f30d79e063930326e88eeaef7741810"
PINS = {
    "research/round82/PROTOCOL.md": "31fb2b619b645506bebdc800fae84aa0359c3d885a8c33c7bceeb1b3a2d0d395",
    "research/round82/__init__.py": "a63d2d67f2ff15dda1177d7051f8bba582ce14ac2f3edf359f73f5d42156dfb7",
    "research/round82/audit.py": "f3117666633b62fe3a10edcba8ce0945b6fc2e24a6f2a0f4d77d86ae1feef7cb",
    "research/round82/engine.py": "abe97836d26ce93948263c52d0327b84849ff0f6c5e7f758f9467674a0a5d899",
    "research/round82/replay.py": "2af7430524581957d1293499b99cde43fdaec8b8db1e9675de5404eea705b6fe",
    "tests/test_r82_design.py": "a283f7f0c937f12929238139ff100dc4abba0a57bb69b5f18656ef8c266eb5c2",
    "research/round82/results.json": "e2b4f187516eb2d49e91496b22acf7824a9dfa53d99eb5d4117f42cdd3170d9d",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def check(x):
    if x["seeds"] != list(engine.FORMAL) or x["strict_process_cost"] is not False:
        raise ValueError("incorrect split or cost status")
    groups = x["results"]
    if set(groups) != set(engine.SCENES):
        raise ValueError("missing stress scenario")
    for panel in groups.values():
        if (panel["replay_blocks"] != 10080 or set(panel["arms"]) != set(engine.ARMS)
                or panel["estimates"]["profiles"] != 480):
            raise ValueError("missing ledger or arm")
        bounds = panel["estimates"]["identified_union"]["harmed"]
        harmed = panel["arms"]["adaptive"]["risk"]["harmed"]
        if not bounds[0] <= harmed <= bounds[1]:
            raise ValueError("identification interval excludes the observed truth")


def run():
    archive.check()
    result = audit.report(engine.FORMAL)
    check(result)
    archive.match("results", result)
    print("R82 paired simulation and independent replay verified. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    run()
