"""R79 audit of locked public artifacts. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
import argparse
from pathlib import Path
from research.round63 import source
from . import evaluate, options, education

REG = "490f34804ed463767d0dd078e34b3911304258d4"
PINS = {
    "research/round79/PROTOCOL.md": "8088c725c2af22c105f76728a7799dca4e91f7617d3745281f7d07376afb922c",
    "research/round79/__init__.py": "0fbbb37bcdc7ba05603350a58a02f8fb94c5b75daeb8c1413183b28d55474768",
    "research/round79/cost.py": "0ee1ebf4f16e42b335159e768e21e23f96d2a15ff78f9d2cc0b1744675975570",
    "research/round79/education.py": "6cf60d88b55f6c28a9c1846f169e69463b4f3407181a9caa441b1b6c0e025e83",
    "research/round79/evaluate.py": "deb23bd270b468211dc4493186a0ea07611db7e6492f080065013245cd89c61f",
    "research/round79/options.py": "0be9012cae8249e6c459a0ec49b2ec654370051a93b3e457bfcfc5bc010cf615",
    "research/round79/replay.py": "dceb0c048f11c85539ee283217997760dff0f4b3b2ed48c977b956cde09cf97b",
    "tests/test_r79_options.py": "430cce35149ea86ae0f1e242ff5ccb3a88a5a2584e7fd0574349c3830475b4a0",
    "research/round79/results.json": "31e9aeba191d9b3f950146e63079002aca41bca49c0b3c360718b13ca028e35d",
    "research/round79/development.json": "1dcec0d855648772ebeb0b49b7953554159a9b28f4d40c529a113a31d8d91384",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f",
    "research/round78/gate.py": "615685eafb4b77245aa1ea5eef2d7287c98a754f05702ac0c20a30e9950503ff"
}
archive = Archive(__file__, PINS)

CONTROLS = ("first_stop", "always", "fixed", "window", "q", "price_matched")


def gates(r):
    if (r["status"] != "PARTIAL" or r["release"] != "BLOCKED"
            or r["seeds"] != list(options.FRESH) or r["counts"]["people"] != 2160
            or r["simultaneous"]["blocked"] or r["simultaneous"]["seeds"] != 30):
        raise ValueError("unexpected formal panel")
    tests = {}
    for arm in CONTROLS:
        check = {"positive_lower": r["simultaneous"]["lower"][arm] > 0}
        for name in ("short", "paired"):
            row = r[name][arm]
            if row["n"] != r["counts"]["short" if name == "short" else "people"]:
                raise ValueError("different denominator")
            check[name+"_harm"] = 2*row["harm"] <= row["n"]
            check[name+"_tail"] = row["paired_tail5"] <= 0
        tests[arm] = check
    return dict(status="PARTIAL", release="BLOCKED", registered=REG,
                tests=tests, joint=all(all(z.values()) for z in tests.values()))


def run(folder=None):
    archive.check()
    result = evaluate.report(fresh=True)
    archive.match("results", result)
    archive.match("gates", gates(result))
    if folder is not None:
        italy = education.development(source.extract(folder, "dev")[0])
        archive.match("development", dict(status="PARTIAL", release="BLOCKED", **italy))
    print("R79 matched", "including Italian development." if folder else "(synthetic only).",
          "PARTIAL / BLOCKED.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", nargs="?", type=Path)
    run(cli.parse_args().folder)
