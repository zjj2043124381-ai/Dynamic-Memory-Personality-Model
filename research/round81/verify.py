"""R81 audit of locked public artifacts. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from research.round68 import source as training
from research.round75 import verify as prior
from . import context, source, study

REG = "3dd7990e3f30d79e063930326e88eeaef7741810"
PINS = {
    "research/round81/DEVELOPMENT.md": "c3abb443ddff8d3bca877f2138dd40b640de202a530e8a6ffdc5def1aefb3286",
    "research/round81/PROTOCOL.md": "cbb6dcabb5553e68e71cc93f058b054d06c30b5f9e991e1c4de8354700aefa59",
    "research/round81/__init__.py": "3bb30bfe4a7d5e98b415be5e6f08281960396247e9f8eee57957646b0865b984",
    "research/round81/context.py": "c670d540950757d908a91c2000aefda1346015064c4aec386d3c6a9eab79e5ab",
    "research/round81/replay.py": "b8a82a79aa0ff3947aef4aaa6663821ba2ecb57d77e56e7fa435312d54b6995a",
    "research/round81/source.py": "b96a46c8de376cdde1cf391b703a363d1a3d2ffc9274b71b7a6b9a9d75b616c7",
    "tests/test_r81_context.py": "da94775388423cf3848f5f39b235831bf4259ad4a28af71e4c9e268917e88629",
    "tests/test_r81_source.py": "c5a7ecdcf72e3005106668c54be0cb250cdd4989ca849be7fe6ee9c1abeb1d58",
    "research/round81/study.py": "642233b0531aaf3cecb6d76ae2aae77bdf913962460b7e4f1e51f32b0d0ef2f0",
    "research/round81/MODEL_LOCK.md": "8a15b5c150835279192c0d3d4f33df58350e4f57024f13c6c5c7e76279ec9dab",
    "tests/test_r81_study.py": "a1c16dfa5e8647c5e296e3ad45b9cc8806aa76b99898780e11e495130309e3b4",
    "research/round81/results.json": "5254cbb8f2953da6935107196f24e614cb144f623c881411f0f6641ebe3751ba",
    "research/round81/diagnostics.json": "01b9f6bfbf7ec72328ccc158695e7c2a1bbe47fe8fb8f0874cc4db6566a3cb3b",
    "research/round81/budget_aus.json": "5afa7f4d84ea9dd937ab7858e8653bf4ebafbcd93947986149983cf341c79b8e",
    "research/round81/budget_tur.json": "68909a9b72a649b7fb8a3941863a78172c88aea0352aeaf807a3151b2aae8626",
    "research/round81/budget_nor.json": "5292fff94dcd163c6167339471b93e7a6e5080eb2cca0d0f454805d2a1a2548c",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f",
    "research/round75/source.py": "c1cff71d0faec8f0253f5aca11bae1fe08351841c9afe4354d8360bdbe16cdb9",
    "research/round75/reader.py": "44f0eee7d11a421bd4ebd3732a02dcf4e2359dafa17bb9fb12ab6b38604d0ab4",
    "research/round75/release.py": "d6b81920f1e8439894c4f4d836e52c9f3a6a7da0bc6eb61536d2e2241251b065",
    "research/round75/student.py": "6e4951b5bb7c07ef8fa59b61fc59ed0b1a47278204922a53954c82548ceab507",
    "research/round75/replay.py": "1a69d5ccadf1e4004f0bd4ebdaeac8e8373a3b849cce2fa58cb3a10102c6930e",
    "research/round66/meter.py": "96bd94e290bdb87035c746b556d79aa4106f9ace2e0dfccef01eb5416a78c9b3",
    "research/round66/evaluate.py": "5fcfce132d231a0fc3850e2f9332409d01882d5d4819ed9f37a0da83ce305744",
    "research/round49/risk.py": "47ad2f1a3e4bd95040c494367bc73192aa4c262d41f656fa493cf3263413d8ab",
    "research/round54/ledger.py": "3fb274e06cc58124b64f2eab97c9c149d4d23a47b787657b6e57b73d08784662"
}
archive = Archive(__file__, PINS)

EXECUTABLE = "5c037b11a0b11d3df48f89a49c6dbb13f8bd7f00"


def check():
    prior.archive.check()
    archive.check()
    results, audits = archive.load("results"), archive.load("diagnostics")
    for table in (results, audits):
        if set(table["panels"]) != set(source.PINS):
            raise ValueError("missing assessment")
    for c, spec in source.PINS.items():
        p, d = results["panels"][c], audits["panels"][c]
        if (d["target_blind_checks"] != p["counts"]["forecasts"]*len(context.ARMS)
                or d["diagnostics"]["counts"]["roster"] != spec[1]
                or d["support"]["counts"]["queries"] != p["counts"]["forecasts"]
                or d["replay"]["prefixes"] != p["prefixes"] or not p["conditional_on_census"]
                or set(p["gates"]) != set(context.ARMS[1:])
                or set(p["prefixes"]) != set((*context.ANCHORS, "any"))):
            raise ValueError("failed coverage audit")


def run(folder=None):
    check()
    if folder is None:
        print("R81 public digests and census checks only. PARTIAL / BLOCKED.")
        return
    with TemporaryDirectory() as name:
        root = Path(name)
        training.development(folder, root/"dev")
        lock = study.fit(root/"dev")
        panels, diagnostics = {}, {}
        for country in source.PINS:
            loc = root/country
            info, roster = source.build(folder, loc, country)
            key = "budget_"+country.lower()
            panels[country], diagnostics[country] = study.analyze(
                country, loc, roster, lock, archive.load(key),
                PINS["research/round81/"+key+".json"])
            print(country, info["counts"]["scored"], "pupils, 17 arms verified", flush=True)
        archive.match("results", study.aggregate(panels))
        archive.match("diagnostics", study.aggregate(diagnostics, audit=True))
    print("R81 forecasts, census and 306 process records verified. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", nargs="?", type=Path)
    run(cli.parse_args().folder)
