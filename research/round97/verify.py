"""R97 reproducibility checks. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from pathlib import Path
import argparse
from . import audit

PINS = {
    "research/round97/PROTOCOL.md": "05db907034e2f53a806e1f1c38944e3c96b1c327b5d14081223cb62076b084f7",
    "research/round97/audit.py": "03269649223fb5a5d37eb0ff7b05152784d91b4fc446d184f0b52d675ac3ecd1",
    "research/round97/model.py": "55080aa1d31fce4e9786778e944a1a0715ae704565f7400051a90c1de293b590",
    "research/round97/replay.py": "7e4d1b924d796c6e9b444bc12f0c6bcd73237ab17780f627699c15f8b13689b7",
    "research/round97/results.json": "7d816da429afac586a463e905fdb425dba4419517e66c38842815d96baccd4a3",
    "tests/test_r97_model.py": "b29e9183b442eba667bc39abd8a853b5e045917b7f15852a8db607ee536a4c4a",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def run(directory=None):
    archive.check()
    record = archive.load("results")
    if record["new_data"] or record["strict_cost"]:
        raise ValueError("scope or gate mismatch")
    if directory is None:
        print("R97 public digests verified. PARTIAL / BLOCKED.")
        return
    root = Path(directory)
    archive.match("results", audit.report(root, root/'r75'))
    print("R97 private replay matched. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", nargs="?", type=Path)
    run(cli.parse_args().directory)
