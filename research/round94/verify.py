"""R94 reproducibility checks. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from . import examples

PINS = {
    "research/round94/PROTOCOL.md": "5030b784c265a39decf5f48ae796a9a87218f2cb1f438cc50c2d0cf2e73c29b5",
    "research/round94/__init__.py": "829dc6a896d32b61d3f8b3541182c88391b2f86e169a0eb1597ffcd8cbfcf7ef",
    "research/round94/examples.py": "ca3ccd575b2011a39e55ecc9d80b2ac168cba02dd3687c517d900b080afabe64",
    "research/round94/results.json": "aaa4636dc19b7ae9b3ec3396697e9a508ea31dd66683b8c481e3b5a7459922b2",
    "tests/test_r94_examples.py": "ec4cd551a504ad6012588077bdafa03d18ee94cbd528d86b9020ff279781414c",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def run():
    archive.check()
    result = dict(status="PARTIAL", release="BLOCKED", posthoc=True, synthetic=True,
                  cases=examples.report())
    archive.match("results", result)
    print("R94 retrospective cases verified. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    run()
