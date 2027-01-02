"""R98 reproducibility checks. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from . import study, paired

PINS = {
    "research/round98/PROTOCOL.md": "590c71ff8448ea9f30a3634822d380ef858e3fe53248735d9e589425bf8d787f",
    "research/round98/__init__.py": "8ea22b7c46380b46fd4243305d58d351f140d8e2dc01874173151ac0b1ed39cd",
    "research/round98/paired.py": "56c26d8f191e18e3c444f182e15e9f91e8d88f04a292065de5dbd6afbe8abe96",
    "research/round98/results.json": "f0b9eaad653caf022e2fa031547c0d128e10078d5e361c2ade7753b368c177a3",
    "research/round98/study.py": "af93ea90e5e69a4b4ef90079fef147db326c0140559d4592b59b3b2db612b577",
    "tests/test_r98_paired.py": "55d306fdc2f2bc1a8c565b07a194b548ae601049451cf969b4080f23d54c4b3c",
    "tests/test_r98_withdrawal.py": "cb3c61052e5add152d8da97a6cdc228bfb4baeb63f55c34c9c608337bc65f644",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def run():
    archive.check()
    result = dict(status="PARTIAL", release="BLOCKED", posthoc=True, synthetic=True,
                  withdrawal=study.report(), matched=paired.paired())
    archive.match("results", result)
    print("R98 logical withdrawals and dependent pairings verified. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    run()
