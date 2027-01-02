"""R75 audit of locked public artifacts. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from research.round63 import source as italian
from research.round68 import source as train, verify as prior
from . import source, study, student
from .release import publish

REG = "26d3242dfaaf90eaec17ffba0b86006713740e28"
PINS = {
    "research/round75/PROTOCOL.md": "b47c59f0d7d911e65012bd48907b0fb28fb724d6802d31611d89e59b800257b8",
    "research/round75/__init__.py": "9abcaf7cc22198b392f92cdf34342f3c349a7814c9c04ba766bbe279c653ca04",
    "research/round75/development.json": "a6350e31152956fc0ae4ec9c08d076d4d4e254d5c2d3f4ddb60adeddfd708bdc",
    "research/round75/replay.py": "1a69d5ccadf1e4004f0bd4ebdaeac8e8373a3b849cce2fa58cb3a10102c6930e",
    "research/round75/student.py": "6e4951b5bb7c07ef8fa59b61fc59ed0b1a47278204922a53954c82548ceab507",
    "tests/test_r75_replay.py": "a055aa94cd191e6435faa35f128f8e356a94c9339c32da1372577370aac7f3cc",
    "tests/test_r75_student.py": "594a8589bb2307d6cd475d76ad97ca9a8579aa8ff8980e65c125d90e7ffd1936",
    "research/round75/MODEL_LOCK.md": "4de6f81c44ca291606ea96ba38fa31285aef077a3622dddd1deca00ffa49966c",
    "research/round75/study.py": "701d389d6750d4a894efea49efef8a952882c1b8e71bce4a4f8595f330fec810",
    "tests/test_r75_projection.py": "0cbd9ed1a820c757c68f45b4722aedc830054bd2a9d6b38af514a705d558586c",
    "research/round75/results.json": "3e28a62d09c143c576a410b62a01c9ccd269cb850f2c32b7f3d150f7da1410ce",
    "research/round75/diagnostics.json": "eb224bc4d49a8d47698c5e5e752fa20517fead8c187f764fb61880651176439b",
    "research/round75/budget_chl.json": "bbb3f0e2035dce71b52375d56fb69983a8cb200b7fa897ed67eae7b0edba0b0a",
    "research/round75/budget_fin.json": "9ab9cd95f741d1ce3cbc4ee47c92426fefc6edf482391afe1491e55954e4c295",
    "research/round75/budget_jpn.json": "aaf919e005c23e740fa0e3099e3b4b94f3d3c0a320e663190f2f50b43f6c72a0",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f",
    "research/round75/source.py": "c1cff71d0faec8f0253f5aca11bae1fe08351841c9afe4354d8360bdbe16cdb9",
    "research/round75/reader.py": "44f0eee7d11a421bd4ebd3732a02dcf4e2359dafa17bb9fb12ab6b38604d0ab4",
    "research/round75/release.py": "d6b81920f1e8439894c4f4d836e52c9f3a6a7da0bc6eb61536d2e2241251b065",
    "research/round66/meter.py": "96bd94e290bdb87035c746b556d79aa4106f9ace2e0dfccef01eb5416a78c9b3",
    "research/round66/evaluate.py": "5fcfce132d231a0fc3850e2f9332409d01882d5d4819ed9f37a0da83ce305744"
}
archive = Archive(__file__, PINS)

EXECUTABLE = "8bb70d6fd181049baf75beb442a77d1404155b02"


def run(folder=None):
    prior.check()
    archive.check()
    for name in ("diagnostics", "results"):
        value = archive.load(name)
        if set(value["panels"]) != set(source.PINS) or publish(value) != value:
            raise ValueError("missing panel or unsafe subgroup release")
    if folder is None:
        print("R75 public checksums and reporting only. PARTIAL / BLOCKED.")
        return
    with TemporaryDirectory() as name:
        root = Path(name)
        archive.match("development", student.development(italian.extract(folder, "dev")[0]))
        train.development(folder, root/"dev")
        lock = study.fit(root/"dev")
        panels, diagnostics = {}, {}
        for country in source.PINS:
            loc = root/country
            info, roster = source.build(folder, loc, country)
            key = "budget_"+country.lower()
            panels[country], diagnostics[country] = study.analyze(
                country, loc, roster, lock, archive.load(key),
                PINS["research/round75/"+key+".json"])
            print(country, info["counts"]["scored"], "students, 11 arms checked", flush=True)
        archive.match("results", publish(study.aggregate(panels)))
        archive.match("diagnostics", publish(study.aggregate(diagnostics, audit=True)))
    print("R75 matched, 198 process records. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", nargs="?", type=Path)
    run(cli.parse_args().folder)
