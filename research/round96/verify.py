"""R96 reproducibility checks. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from pathlib import Path
import argparse
from . import study

PINS = {
    "research/round96/DESIGN.md": "b745cc9441eddb819da466f25030ae6f5d9de3e9dddc659b2ca4cb039936c7ec",
    "research/round96/FALLBACK.md": "c93d5bbda966a203f6ab52bab32916656b93a5483efed80482e7c8f008590606",
    "research/round96/PROTOCOL.md": "d9e59a478087eec7688952a575489cac799840863547c428acc29e76df6df490",
    "research/round96/boundary.py": "79af386d01e3ed834cc5e111d0ae000bcec78ed9e38b7c24ed0b88e439a29f37",
    "research/round96/fallback.py": "76d8042f268d18879e3bfe0791ec02eb419ebbfbbc621bfa851324f7c2c7bf9f",
    "research/round96/results.json": "61d6864c0f0768a0f09319617eba38e52bf86f6a950621818b776d046e1d496b",
    "research/round96/study.py": "123b64def4d969b30c2fc395c21096d327614aef9acd962e5afabfa5d35fb13b",
    "tests/test_r96_boundary.py": "1f595a4d876c90e2b8a66170e1ee58cf1f4ac7db4b3e7686fc0241b26584d8a3",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def run(directory=None):
    archive.check()
    record = archive.load("results")
    if record["origin"] != "R83 retrospective":
        raise ValueError("scope or gate mismatch")
    if directory is None:
        print("R96 public digests verified. PARTIAL / BLOCKED.")
        return
    root = Path(directory)
    archive.match("results", study.report(root/'r83'))
    print("R96 private replay matched. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", nargs="?", type=Path)
    run(cli.parse_args().directory)
