"""R92 reproducibility checks. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from pathlib import Path
import argparse
from . import audit

PINS = {
    "research/round92/PROTOCOL.md": "31bed556dd3383a894d7c7b1d1ec6e78fe147a6f54a3b43cff1595074190397d",
    "research/round92/audit.py": "30ea52b47cb8f384587d4a689cbf545014835ee062aa2516e90d3ebb09d05a69",
    "research/round92/permission.py": "94c9a71a05a1203f06dd627f83e4680789820af1c01e808cb075946627d8e38c",
    "research/round92/replay.py": "cebe18c8923d8a9782d9065669caabc0928c6f1c0d431b01e82e9efb03c432c7",
    "research/round92/results.json": "c8fc3742f0a5d81a71b37ed8a4f076c97f7c6b47aa2d26457e9667a7d210e194",
    "tests/test_r92_permission.py": "4eeafd05e130aaeb1b478bd9bcf12378aac7ec48127a80c98791776eb4210878",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def run(directory=None):
    archive.check()
    record = archive.load("results")
    if record["strict_cost"] or record["new_data"] or record["replay"]["heads"] != 860:
        raise ValueError("scope or gate mismatch")
    if directory is None:
        print("R92 public digests verified. PARTIAL / BLOCKED.")
        return
    root = Path(directory)
    archive.match("results", audit.report(root, root/"r75"))
    print("R92 private replay matched. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", nargs="?", type=Path)
    run(cli.parse_args().directory)
