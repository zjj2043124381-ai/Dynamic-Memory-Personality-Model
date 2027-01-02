"""Verify R83 archived aggregates and implementation. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from . import source, study

REG = "8da199e4e06ca11c93181b558019a56423795f46"
PINS = {
    "research/round83/DATA.md": "faee69f441e613a3cf06192c0d551b5ba9565b787258f41a8963872d862024af",
    "research/round83/MODEL_LOCK.md": "004e5322a83a22707f947849b63f45c97738e2b942e11f84142caa7d0a3132d8",
    "research/round83/PROTOCOL.md": "1c4137f593bc53a34d8612519667f0652f81a1ac7cd5044cf5412497c95d7bbd",
    "research/round83/__init__.py": "ed9ceaced70dada5abcb9a33b641ed42928663a5106f72ca36cae5864e3d4e39",
    "research/round83/model.py": "7de7983e9a36292e237eab8dacea194d86cfdad2104a080930f804be1dac885a",
    "research/round83/replay.py": "4e57d0293de75c700a3305e71afe3c5e4bb5f01e2039d3b8dfa648b4e8c53018",
    "research/round83/source.py": "821bbd1df0523df4168140166fff487f67dddf1afae5f0da316464d51906b410",
    "research/round83/study.py": "a6ba6ea1003c3b280ca57ad9cc7652b207d1a0ad23359a1f126f24a3c33cccca",
    "tests/test_r83_audit.py": "c8f14a1afad1f4ccd1218098a1cd9499966522f79399027b23d064024840ef18",
    "tests/test_r83_prediction.py": "9cf251d3c4867999c194774a06a236a38a707c555d13bcb88bbedc63bdca895b",
    "tests/test_r83_source.py": "d6e75f331822ecb5f8b4f42d2dcabd3e5a372863665bc7547fa999d2931154a6",
    "research/round83/results.json": "445b67388ff9f115ca7c3049d19cc91632263c207770c735e354d1690e606b95",
    "research/round83/budget_tutorial.json": "77561a18d4771332ef78118c78325b0815810bc6774009e201525c8adc5e30d3",
    "research/round83/budget_alevchem.json": "509ac32e212f19e4ef7307d3f85d2faa1ae441f3c6457777c707555b7ba7bfc4",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f",
    "research/round66/meter.py": "96bd94e290bdb87035c746b556d79aa4106f9ace2e0dfccef01eb5416a78c9b3",
    "research/round66/evaluate.py": "5fcfce132d231a0fc3850e2f9332409d01882d5d4819ed9f37a0da83ce305744",
    "research/round54/ledger.py": "3fb274e06cc58124b64f2eab97c9c149d4d23a47b787657b6e57b73d08784662",
    "research/round49/risk.py": "47ad2f1a3e4bd95040c494367bc73192aa4c262d41f656fa493cf3263413d8ab",
    "research/round59/panels.py": "f596eee2879d192dfc6c1fed93bee8ee44c2a57a40cbee0bee3c84edcbf975f8",
    "research/round54/source.py": "ae50e558c68ba1dd2c0993d3e3ae700bb775d2a59fd3d58bed14a3ea20c0f8b5",
    "research/round54/cost.py": "9e3ff345f418dc8facd0645532297f9851e3937aad1e54b1a7861da10ce9bf68"
}
archive = Archive(__file__, PINS)

EXECUTABLE = "d3d98710e8d490b924a44ec75e6ea900daf66c69"


def check():
    archive.check()
    panels = archive.load("results")["panels"]
    if set(panels) != set(source.PANELS):
        raise ValueError("missing assessment")
    for key, p in panels.items():
        people = source.SPEC[key]["people"][-1]
        audit = p["audit"]
        if (p["counts"]["scored"] != people or audit["people"] != people or
                audit["masked_flipped"] != people*12 or audit["replay"]["comparisons"] != people*12
                or len(p["gates"]) != 11 or audit["replay"]["max_difference"] > 1e-10):
            raise ValueError("unverified coverage")


def run(folder=None):
    check()
    if folder is None:
        print("R83 public digests only. PARTIAL / BLOCKED.")
        return
    panels = {}
    for panel in source.PANELS:
        with TemporaryDirectory() as name:
            root = Path(name)
            source.build(folder, root/"dev", "dev", panel)
            lock = study.fit(root/"dev", panel)
            source.build(folder, root/"test", "test", panel)
            key = "budget_"+panel
            panels[panel] = study.analyze(panel, root/"test", lock, archive.load(key),
                                          PINS["research/round83/"+key+".json"])
    archive.match("results", study.combine(panels))
    print("R83 two school samples, 12 heads and 144 receipts verified. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("input", nargs="?", type=Path)
    run(cli.parse_args().input)
