"""R101 reproducibility checks. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from . import study

REG = "ae07026ebc342a1e11eaffcd3faff236ab0f5130"
PINS = {
    "research/round101/PROTOCOL.md": "3246db2ca69aa64000ed68e9a1600cb53226270204cc718f3c1d7a2239eca276",
    "research/round101/bounds.py": "a882bf61f86074f2542e0c414dcd755ef3ae390932de8c8f8a24c88f8e6864c9",
    "research/round101/engine.py": "e306f5a32a2733bb215a88a5c74936139954b2b8c57797f65e5bdc9d8b79e6ec",
    "research/round101/replay.py": "20e9210d92d844ccc15028c0211235dd05c3a7089a8ac8f59d407922d01b64d0",
    "research/round101/results.json": "fe5d661447e25a9aceef68b8ebd5fe4a5e8ebb0444e5f994731d26623cb6efab",
    "research/round101/study.py": "11c0990c648b2aa466af2dc81b18079ca212f51be36ecb5c9adc044ad87c6550",
    "tests/test_r101_admission.py": "61af640cdd9dd0926e07ac7ac21299108d23055fe88661094d753403ff69a04c",
    "tests/test_r101_bounds.py": "bee918909d6b57a9e73520e6f6a3f41df695a79e4cadcda6546912aab3eef81b",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def run():
    archive.check()
    report = study.report(formal=True)
    if report["checks"] != 552960 or report["n"] != 120:
        raise ValueError("incomplete synthetic replay")
    archive.match("results", report)
    print("R101 reversible admission replay verified. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    run()
