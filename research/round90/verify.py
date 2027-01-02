"""Verify R90 archived aggregates and implementation. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from . import examples

PINS = {
    "research/round90/__init__.py": "b6212819163fd4431cdfc66145441b19727579f020e9bd12b037030524d314d8",
    "research/round90/examples.py": "3f8efb87c6f091e0d9a75d3eeed5ce3f8499bf4767fac29caee87045271ef488",
    "tests/test_r90_examples.py": "c64cc0633c0b8e0147e6332444cd309282855447fcc0c27b106c4e91ab45b8a7",
    "research/round90/PROTOCOL.md": "66fc18a95a014a42a4e12cda921c93d3b3efc7791cbce5d463528bc97396722c",
    "research/round90/results.json": "e8667b54db2cb767c8adb21cc98841263134d2072a4fd1a5001c98fc7564446e",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def run():
    archive.check()
    result = dict(status="PARTIAL", release="BLOCKED", posthoc=True, synthetic=True,
                  cases=examples.report())
    archive.match("results", result)
    print("R90 retrospective cases verified. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    run()
