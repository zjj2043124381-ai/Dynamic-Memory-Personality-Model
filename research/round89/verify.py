"""Verify R89 archived aggregates and implementation. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
import argparse
from pathlib import Path
from . import audit

PINS = {
    "research/round89/PROTOCOL.md": "cac63b8af325ad62f00e230cded2caa90a04213b6af44e454bdfd5e115016fd1",
    "research/round89/audit.py": "673b4a005461b69b44121a4fedc4bf6f58270c0055fe5889ab6f4fd59014ab70",
    "research/round89/data.py": "1a4824c56432d5525ed8113ea217c2a3efe52214df7ceea1efb8a50f9604aa8d",
    "research/round89/model.py": "8b1e46b0fefce0d8cea119afafc0ee6dd075ac85f5b93b1807179b02ad5eb641",
    "research/round89/replay.py": "cf927cf087dd5b586b25978b96741f407fd441c519865c7dc78f5e33cdb39d7c",
    "tests/test_r89_transfer.py": "23e1876706110989f556497ae884339700fb8133705acdb1f46f7665f795ff29",
    "research/round89/results.json": "69bbb35b9c3bf5f084666aa500c01f07335c6b0050e100964d8d9575edddbb43",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def run(directory=None):
    archive.check()
    x = archive.load("results")
    if x["strict_cost"] or x["new_cohort"]:
        raise ValueError("retrospective assessment only")
    if directory is None:
        print("R89 public digests only. PARTIAL / BLOCKED.")
        return
    result = audit.report(Path(directory), Path(directory)/"r75")
    archive.match("results", result)
    print("R89 development refits verified. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", nargs="?", type=Path)
    run(cli.parse_args().directory)
