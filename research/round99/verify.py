"""R99 reproducibility checks. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from . import study, engine

REG = "07e04b07f292780a1ac87d84f080e8e1b83e029a"
PINS = {
    "research/round99/PROTOCOL.md": "dafe156821f3df1a4c8f343d5922f99da27b8dfd5e1eebb9e07a23a6ab3018cb",
    "research/round99/diagnostic.py": "30fc7b0766f6c6362caa8af92d1e114ee6fa51816c9378e7576c74eeb7c77689",
    "research/round99/engine.py": "6d0e6e1b76d33e5e7fd9550d0f4d0a70432db9edf019c139317fbdc5880cf53c",
    "research/round99/replay.py": "5c9627e3ac51592349760b48e2c23c292c26f30a583c32480307f1bd44471c6f",
    "research/round99/results.json": "246169bf43f7bdd040fa07cbc0e6b2d6bd6337cf55d0a9fb21cb28bc00d9eb67",
    "research/round99/study.py": "aeaeaeb104976151a5a57daa580c85419557e02fedd24b1c2fa57557891c2622",
    "tests/test_r99_diagnostic.py": "40d483bc4de9cdcf8874013f5461879a5f214f51c2405a6c68961a68b8b6649a",
    "tests/test_r99_propagation.py": "28b596a8f325ec5b3f8478fc41125a20505f8c000780ceaf8e82d4181ab80f06",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def run():
    archive.check()
    report = study.report(engine.FORMAL)
    if report["checks"] != 1710720 or report["people"] != 120:
        raise ValueError("incomplete synthetic replay")
    archive.match("results", report)
    print("R99 paired propagation replay verified. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    run()
