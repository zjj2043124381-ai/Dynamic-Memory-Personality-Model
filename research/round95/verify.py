"""R95 audit of locked public artifacts. PARTIAL / BLOCKED."""
from research.round71.artifact import Archive
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from research.round50.source import read
from research.round66 import meter
from . import engine, source, study, replay

REG = "06418a49f1d3798a8e12ace3ef95113ea2ee33ef"
PINS = {
    "research/round95/MODEL.md": "10ce26431cdc86a926db84eec06f1714be6b35759c152d538328611d1cc455c8",
    "research/round95/MODEL_LOCK.md": "12918f70c6c045c329cc783e8039debbeac842b1b31f78c25a4de2e27d7657c1",
    "research/round95/PROTOCOL.md": "cabc7e75bd18508e5285004e76de50a603ceb3d5b22ff8357352a76dd128967a",
    "research/round95/engine.py": "6124c294e2d60d9dab69b9154a5e148fb43018055c9075e35b496fc95dab7e76",
    "research/round95/replay.py": "f5f2f6c6c644b8a80f903a945bb0a8e1b074e460d432e50daeeb87d3ba965396",
    "research/round95/run.py": "866fcb6bf626eb9dd9a593ea6da0fbe877b1c831d27aa5690a1ac36b9502e6d5",
    "research/round95/source.py": "8edba35c926b6df56af183f9821459fedc2be566e471ab592df62dbe9de876cb",
    "research/round95/study.py": "877f796af896bd01963ab6eaee81013f9d003e61f5df9e3a95901269baeb11aa",
    "tests/test_r95_audit.py": "158524ddfe70259044a9e5bb36de18728e78f3bacfa2a9d546275494cf5516a9",
    "tests/test_r95_model.py": "490d2615fa850f07dcd31b48c71e2c6a236620eff2fb973242ee7ae07116e417",
    "research/round95/results.json": "57086a602939813445271e4bb0b135c675b03b2c129e790dfae8ea291e72634f",
    "research/round95/diagnostics.json": "c8e7b14fb4704f878c942c510c0720938b6044f9ffb88d0d2374f90efe8e2513",
    "research/round95/budget_sgp.json": "01fafae884575c2db1ff010bb10634090259b47f45ea26fdf2b83c18d3877305",
    "research/round95/budget_mar.json": "f161d3079864acb12f12fffbd78b5470e100f5178f16805ba8a35bbcd8fc6e56",
    "research/round71/artifact.py": "5dd6939441758461436eeadff672a55bd4a4aec62ddf3b5e41b3cd87e46ee77f",
    "research/round92/permission.py": "94c9a71a05a1203f06dd627f83e4680789820af1c01e808cb075946627d8e38c",
    "research/round89/data.py": "1a4824c56432d5525ed8113ea217c2a3efe52214df7ceea1efb8a50f9604aa8d",
    "research/round75/source.py": "c1cff71d0faec8f0253f5aca11bae1fe08351841c9afe4354d8360bdbe16cdb9",
    "research/round75/reader.py": "44f0eee7d11a421bd4ebd3732a02dcf4e2359dafa17bb9fb12ab6b38604d0ab4",
    "research/round75/release.py": "d6b81920f1e8439894c4f4d836e52c9f3a6a7da0bc6eb61536d2e2241251b065",
    "research/round66/meter.py": "96bd94e290bdb87035c746b556d79aa4106f9ace2e0dfccef01eb5416a78c9b3",
    "research/round66/evaluate.py": "5fcfce132d231a0fc3850e2f9332409d01882d5d4819ed9f37a0da83ce305744",
    "research/round49/risk.py": "47ad2f1a3e4bd95040c494367bc73192aa4c262d41f656fa493cf3263413d8ab",
    "research/round54/ledger.py": "3fb274e06cc58124b64f2eab97c9c149d4d23a47b787657b6e57b73d08784662",
    "research/round50/cost.py": "7d823100624801275f8a7bcc7beb44fe55ccdbbf9135558b2167bfece92a4614",
    "research/round54/cost.py": "9e3ff345f418dc8facd0645532297f9851e3937aad1e54b1a7861da10ce9bf68",
    "research/round59/panels.py": "f596eee2879d192dfc6c1fed93bee8ee44c2a57a40cbee0bee3c84edcbf975f8",
    "research/round54/evaluate.py": "ad510647109fbde83ccfcda353ca1ed029a4bcc2fff2a90cd9ddc0e0d6bba12a"
}
archive = Archive(__file__, PINS)

EXECUTABLE = "8d7524bc859c5964fe21f346a8c18d9b217e826b"


def check():
    archive.check()
    result, audit = archive.load("results"), archive.load("diagnostics")
    if (REG != study.REG or set(result["panels"]) != set(source.PINS)
            or set(audit["panels"]) != set(source.PINS)
            or result["joint"] != all(p["joint"] for p in result["panels"].values())):
        raise ValueError("R95 panel set")
    for country, spec in source.PINS.items():
        p, d = result["panels"][country], audit["panels"][country]
        count = p["counts"]
        checks = count["forecasts"]*len(engine.ARMS)
        moves = p["actions"]["counts"]
        u, v = moves["double"], moves["matched"]
        if (count["roster"] != spec[1] or count["schools"] > spec[2]
                or p["country"] != country or p["seed"] != study.SEEDS[country]
                or set(p["gates"]) != set(engine.ARMS[1:])
                or set(p["prefixes"]) != set((*study.ANCHORS, "any"))
                or d["masks"]["mask"] != checks or d["masks"]["flip"] != checks
                or d["masks"]["shorten"] != checks-count["scored"]*len(engine.ARMS)
                or d["independent"]["comparisons"] != checks
                or d["independent"]["people"] != count["scored"]
                or sum(a["queries"] for a in d["support"].values()) != count["forecasts"]
                or any(u[k] != v[k] for k in ("people", "actions", "dose", "fee"))
                or u["actions"] > 2*u["people"] or p["prefixes"]["logit"]):
            raise ValueError("R95 incomplete transfer")
        bill = archive.load("budget_"+country.lower())
        if (bill["lock"] != REG or bill["test"]["counts"] != count
                or bill["dev"]["sha256"] != source.DEV):
            raise ValueError("R95 meter mismatch")
        for phase in ("serve", "full"):
            arms = bill[phase]["arms"]
            if set(arms) != set(engine.ARMS) or any(len(x["runs"]) != 3 for x in arms.values()):
                raise ValueError("incomplete process jobs")
        for name, gate in p["gates"].items():
            process = all(bill[ph]["paired_cost_pass"][name] for ph in ("serve", "full"))
            joint = (all(gate["tests"].values()) and process and p["short_pass"]
                     and p["actions"]["coverage"] and not p["prefixes"]["any"])
            if (gate["process"] != process or gate["prediction"] != all(gate["tests"].values())
                    or gate["joint"] != joint):
                raise ValueError("unsupported decision")
        if p["joint"] != all(g["joint"] for g in p["gates"].values()):
            raise ValueError("panel pass mismatch")


def run(folder=None):
    check()
    if folder is None:
        print("R95 public digests, coverage, charges and gates verified. PARTIAL / BLOCKED.")
        return
    results, audits = {}, {}
    with TemporaryDirectory() as name:
        root = Path(name)
        source.development(folder, root/"dev")
        lock = study.train(root/"dev")
        fit = replay.refit(read(root/"dev", "dev")[1], lock["models"]["1"])
        if fit["heads"] != 645 or fit["flags"] != 3440 or meter.fingerprint(lock) != study.FIT:
            raise ValueError("R95 refit mismatch")
        for country in study.SEEDS:
            loc = root/country
            info, roster = source.build(folder, loc, country)
            key = "budget_"+country.lower()
            results[country], audits[country] = study.analyze(
                country, loc, roster, lock, archive.load(key),
                PINS["research/round95/"+key+".json"])
            print(country, info["counts"]["scored"], "people verified", flush=True)
    archive.match("results", study.aggregate(results))
    archive.match("diagnostics", study.aggregate(audits, audit=True))
    print("R95 nine heads, two systems, 108 archived jobs verified. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", nargs="?", type=Path)
    run(p.parse_args().folder)
