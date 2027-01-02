"""R100 reproducibility checks. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from pathlib import Path
import argparse
from . import audit

PINS = {
    "research/round100/PROTOCOL.md": "3cc61777ae559e7ab674e3b88653cc971414b0c8b1697a9618ea550dedd9295e",
    "research/round100/audit.py": "0e0724e0d5ef74ca8cc2a39a2cbefd3a8a2a805ba46e7b05af7c8e2f52a5fbf7",
    "research/round100/engine.py": "ce4a334a6518cb55c708581ffe60d477a19360f53886aedf96eb4bc3815a96cc",
    "research/round100/replay.py": "6718e5a4283bdb167ccc03253719161d87054cb01dec9ec51e1f4c18754c0089",
    "research/round100/results.json": "44a66cb63734e68c2d3dce1ef4c2d58038c5761988334e749a5f8d3f03832391",
    "tests/test_r100_gate.py": "c46ab7b0ddbc9957469c3b18eed0517d2f961902a6346a0be029c7c1ddf3da52",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def run(directory=None):
    archive.check()
    record = archive.load("results")
    if record["status"] != "PARTIAL" or record["release"] != "BLOCKED":
        raise ValueError("scope or gate mismatch")
    if directory is None:
        print("R100 public digests verified. PARTIAL / BLOCKED.")
        return
    root = Path(directory)
    archive.match("results", audit.report(root, root/'r75'))
    print("R100 private replay matched. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", nargs="?", type=Path)
    run(cli.parse_args().directory)
