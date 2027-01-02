"""Verify R87 archived aggregates and implementation. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
import argparse
from pathlib import Path
from . import validation

PINS = {
    "research/round87/PROTOCOL.md": "c73e5d86a437f859c344a9742b309640e43f4192bae5211910811af8455293d4",
    "research/round87/model.py": "33d7727c981a4421245274a60001b5531c220910fb123c3cde8610f4af9fa5fb",
    "research/round87/replay.py": "27a472daa0c83b2b7d024dd6e1c55d8fb1a0919fab2bbeeed19569caef8981c5",
    "research/round87/validation.py": "f486b2d4e7b32a877a58da44191de26b344b2ab599ba44e318b4a9b23ddc13a7",
    "tests/test_r87_value.py": "221c43d1878c52d593993492fe9afe549378869a618323f2986e41a6f7a08851",
    "research/round87/results.json": "b64d6a721cb0c9dfa6951ae14875dfbfd43a0f2ce398dd3464ff7ec5c007c94c",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def run(directory=None):
    archive.check()
    x = archive.load("results")
    if x["strict_cost"] or not x["development"]:
        raise ValueError("retrospective assessment only")
    if directory is None:
        print("R87 public digests only. PARTIAL / BLOCKED.")
        return
    result = validation.development(Path(directory)/"r75")[0]
    archive.match("results", result)
    print("R87 development refits verified. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", nargs="?", type=Path)
    run(cli.parse_args().directory)
