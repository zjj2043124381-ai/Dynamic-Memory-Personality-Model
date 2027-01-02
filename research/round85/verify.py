"""Verify R85 archived aggregates and implementation. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
from . import examples

PINS = {
    "research/round85/__init__.py": "7decb52ee85422ca7ef53876eb3740070de02844f7e1cb3565e666bdcad864aa",
    "research/round85/examples.py": "89384b40f511fe2555622282c4b4cc7f2c6dce27e2c1ae28914a3de9c7916c1a",
    "tests/test_r85_examples.py": "4b7bea1cb05dce9f14b0a54f33758b30a9ddbd0cd0180611d59a0e9c7c7cc539",
    "research/round85/PROTOCOL.md": "c7f07f22e2c89b39aa5f12d569d27572716cfb83d36eee7d516c1fe3229854be",
    "research/round85/results.json": "162ec8b256b7cb5b16adf9e81d3b646a5b87b102e7363db764445f4f6ba83ef5",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f"
}
archive = Archive(__file__, PINS)


def run():
    archive.check()
    result = dict(status="PARTIAL", release="BLOCKED", posthoc=True, synthetic=True,
                  cases=examples.report())
    archive.match("results", result)
    print("R85 retrospective cases verified. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    run()
