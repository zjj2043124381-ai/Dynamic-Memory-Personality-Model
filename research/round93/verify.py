"""R93 reproducibility checks. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from pathlib import Path
import argparse
from . import study

PINS = {
    "research/round93/PROTOCOL.md": "7817e5a93905be2cc94656a4c1603b8ad6df9bc17b18183a3ea46e84a25d5177",
    "research/round93/index.py": "8bac29eba4d2faa52f64dc64ccaee0f890d3e560b3809850a1048a831fe0beb9",
    "research/round93/results.json": "59a543fc3660036973012e082f81ce4c8b9bf07627f955ac048aca5400f70e43",
    "research/round93/study.py": "9ae0b13c102df2eac979c0e653ce4ca3f88ead303a42c147cf675721e234c6b1",
    "tests/test_r93_propagation.py": "777a142adbbff0e12afd1c7a4cb2a2958383bffe267db0cb30e813ab7dde3c10",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def run(directory=None):
    archive.check()
    record = archive.load("results")
    if record["strict_cost"] or not record["reused_outcomes"] or record["chronology_observed"]:
        raise ValueError("scope or gate mismatch")
    if directory is None:
        print("R93 public digests verified. PARTIAL / BLOCKED.")
        return
    root = Path(directory)
    archive.match("results", study.report(root))
    print("R93 private replay matched. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", nargs="?", type=Path)
    run(cli.parse_args().directory)
