"""R78 audit of locked public artifacts. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from research.round63 import source as italian
from research.round68 import source as training
from research.round75 import student, verify as prior
from . import source, gate, replay, study

REG = "490f34804ed463767d0dd078e34b3911304258d4"
PINS = {
    "research/round78/DEVELOPMENT.md": "c50388c3fbe4ef4e14f4cadc97ad0a84face05f01240925356f7d966a99fae6e",
    "research/round78/PROTOCOL.md": "3a30f31883ca781901d526b9f28055562c0956c8af9d6492bb947c5f351428dc",
    "research/round78/__init__.py": "a0946e81116d71c7f39fd579ce768732f12641db8fa18a78bf8a80e608592e47",
    "research/round78/development.json": "1c13823b7450dbc02c7dee6a3db384eb63e93c9e4b3ab067075124e34be23d43",
    "research/round78/gate.py": "615685eafb4b77245aa1ea5eef2d7287c98a754f05702ac0c20a30e9950503ff",
    "research/round78/replay.py": "7c6f08cde86bff9ddc50f11be81ab045cd89f30e74acb7fb6b15d4833f6b01ea",
    "research/round78/source.py": "668d4f293166666b2891b69810e36089869bca911168ff9360ae99bc92f714af",
    "tests/test_r78_gate.py": "37e0e4a4c4e0dbee306c7a4dbbec1b81ae7911a59723e461a8e577dcbb90c0fb",
    "research/round78/study.py": "3fd4264224fff0a8ff70522acfcda03fccc6fd1ff6c286056ef12929784a2824",
    "tests/test_r78_study.py": "c7e90aadac5b486c6a346550df51320145f9c2d9f566d197e0e729b731b2537a",
    "research/round78/MODEL_LOCK.md": "b58bfddea7c9400e4f31d7d646b3ea9c99630e86d824a4d717fe44ad8043f24c",
    "research/round78/results.json": "fc8ff4301f960c3e09533c2c197603e04914457149f4ce7644f37bc48607b6cf",
    "research/round78/diagnostics.json": "6f55172a0775aba0ff22cff88803a9619d4060672a16cbd139b5ed1cbf5e93b3",
    "research/round78/budget_hun.json": "6307a739bd481b00427b6b71934b140e4d2e6f2dc36ceaf91873185874adff74",
    "research/round78/budget_irl.json": "e4c75bdbd1a97332c4cf2e39b9275d18e6c30032eca252650a65bb0956e89632",
    "research/round78/budget_prt.json": "394fed66d22ead102a0a658d48c4f1de2583179db2c5ba48484f32b1386340c3",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f",
    "research/round75/source.py": "c1cff71d0faec8f0253f5aca11bae1fe08351841c9afe4354d8360bdbe16cdb9",
    "research/round75/reader.py": "44f0eee7d11a421bd4ebd3732a02dcf4e2359dafa17bb9fb12ab6b38604d0ab4",
    "research/round75/release.py": "d6b81920f1e8439894c4f4d836e52c9f3a6a7da0bc6eb61536d2e2241251b065",
    "research/round75/student.py": "6e4951b5bb7c07ef8fa59b61fc59ed0b1a47278204922a53954c82548ceab507",
    "research/round75/replay.py": "1a69d5ccadf1e4004f0bd4ebdaeac8e8373a3b849cce2fa58cb3a10102c6930e",
    "research/round66/meter.py": "96bd94e290bdb87035c746b556d79aa4106f9ace2e0dfccef01eb5416a78c9b3",
    "research/round66/evaluate.py": "5fcfce132d231a0fc3850e2f9332409d01882d5d4819ed9f37a0da83ce305744"
}
archive = Archive(__file__, PINS)

EXECUTABLE = "17d11093f9672251e8157c53953b33d77d48ce70"


def check():
    prior.archive.check()
    archive.check()
    results, audits = archive.load("results"), archive.load("diagnostics")
    for table in (results, audits):
        if set(table["panels"]) != set(source.PINS):
            raise ValueError("missing panel")
    for k in source.PINS:
        p = results["panels"][k]
        support = audits["panels"][k]["support"]
        if (support["masked_and_flipped"] != p["counts"]["forecasts"]*len(gate.ARMS)
                or set(p["prefixes"]) != set((*study.ANCHORS, "any"))):
            raise ValueError("failed visibility accounting")


def run(folder=None):
    check()
    if folder is None:
        print("R78 public digests and coverage only. PARTIAL / BLOCKED.")
        return
    with TemporaryDirectory() as name:
        root = Path(name)
        training.development(folder, root/"dev")
        lock = study.fit(root/"dev")
        train, validation = student._italy(italian.extract(folder, "dev")[0])
        models = lock["models"]["1"]
        scores = {a:gate.losses(validation, models[a], a) for a in gate.ARMS}
        archive.match("development", replay.compare(train, validation, models, scores))
        panels, diagnostics = {}, {}
        for country in source.PINS:
            loc = root/country
            info, roster = source.build(folder, loc, country)
            key = "budget_"+country.lower()
            panels[country], diagnostics[country] = study.analyze(
                country, loc, roster, lock, archive.load(key),
                PINS["research/round78/"+key+".json"])
            print(country, info["counts"]["scored"], "pupils with 13 arms verified", flush=True)
        archive.match("results", study.aggregate(panels))
        archive.match("diagnostics", study.aggregate(diagnostics, audit=True))
    print("R78: all 234 process records matched. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", nargs="?", type=Path)
    run(cli.parse_args().folder)
