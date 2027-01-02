"""Public integrity and private reconstruction. Keep original packets private."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dmpm.activation_cost import encode
from research.round50.source import read
from research.round65 import verify as previous
from . import ablate, anonymous, evaluate, identifiability, keys, meter, ordering, replay, source

HERE = Path(__file__).parent
FIT = "997eea271a1d29f64b1f6a94fa09ab266f77f6dcf7106f4df5b0f2db3594bcc3"
LOCKED = {
    "research/round66/KEY_PROTOCOL.md": "3b70117cf9017f19e769aad777780eddd65ade38d4e1ddab21782171c3bdbd90",
    "research/round66/MODEL_LOCK.md": "7217984aa9781897cce420e34e6278f33d22071bf1c338eae34dcea929d1df35",
    "research/round66/PROTOCOL.md": "48d94bf248d86e45c630c3edfa6a08869f9fe45177636b756d624690df1f815e",
    "research/round66/ablate.py": "a6d4b773417e4342b2b10fab47e202f1260eecc9549a4ec017c361f70bbe2210",
    "research/round66/anonymous.py": "10a8423c87cd524089419fa3c2101c1e8c9ad7a7e8a702a89fe100f01cefd9ef",
    "research/round66/budget_mkd.json": "550f987254954c4079f6f98e0b98c1dbe37e05457a64cf251db08d8b2c799eed",
    "research/round66/budget_mne.json": "a6ae6baac88d039674fe1d8883a3da4a71783c6de77a556f772f1f19742671fa",
    "research/round66/diagnostics.json": "d5e0e85203be29e004263e4736fecdbac3ba2129ebd71f0f659dff14424fd227",
    "research/round66/evaluate.py": "5fcfce132d231a0fc3850e2f9332409d01882d5d4819ed9f37a0da83ce305744",
    "research/round66/identifiability.py": "6f0f7a10d2bb85e858b21474f3c2800b790cd666a0a803e3655f6bebc0cad094",
    "research/round66/keys.json": "d00a949143e6d8133cd08fd3b47e263c3d973bd64fc902db00d4f913707a31f1",
    "research/round66/keys.py": "f3feb35d34b099c8944758e22ef6246137e352ca637e464da5b34f182cd1e735",
    "research/round66/meter.py": "96bd94e290bdb87035c746b556d79aa4106f9ace2e0dfccef01eb5416a78c9b3",
    "research/round66/ordering.py": "5a3c4b1a52a2cc68ca581653e9fe90fcc1d25369df6efab484e167375d9be886",
    "research/round66/replay.py": "8a4585c81490a84317751430a64d424dc08ba5d29fec2a4392410fc87c6a3daf",
    "research/round66/results.json": "096a281d93364572f91b5914b1f52c64dfd4de94ec445d713cc1cf1deffee3dc",
    "research/round66/source.py": "bd194b7092911193830276c30c0cc991db31a29dab0142d0b486162d705b7fe9"
}


def check():
    previous.check()
    for name, digest in LOCKED.items():
        if sha256((HERE.parents[1]/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
            raise ValueError("public file drift: "+name)


def compare(name, result):
    if (HERE/(name+".json")).read_bytes().replace(b"\r\n", b"\n") != encode(result)+b"\n":
        raise ValueError("changed aggregate: "+name)


def run(folder, fresh=False):
    with TemporaryDirectory() as temp:
        root = Path(temp)
        meta, dev = source.development(folder, root/"dev")
        lock = meter.train(root/"dev")
        if meter.fingerprint(lock) != FIT or lock["development"] != meta:
            raise ValueError("changed training inputs or fit")
        model = lock["models"]["1"]
        panels, diagnostics = {}, {}
        for c in source.PINS:
            path = root/c
            _, raw, roster = source.build(folder, path, c)
            if raw["items"] != dev["items"]:
                raise ValueError("catalog mismatch")
            data = read(path, "test")[1]
            name = "budget_"+c.lower()+".json"
            bill = json.loads((HERE/name).read_bytes())
            passes, vectors = meter.verify(path, bill, lock, archived_digest=LOCKED["research/round66/"+name])
            if fresh:
                alt = meter.measure(path, root/name, lock)
                print(c, "new measurements only", meter.verify(path, alt, lock)[0])
            result, scores = evaluate.evaluate(data, roster, model, passes, seed=evaluate.SEEDS[c])
            if vectors != scores:
                raise ValueError("worker scores")
            result["replay_error"] = replay.compare(replay.report(data, model), scores, result["prefixes"])
            panels[c] = result
            diag = dict(order=ordering.report(data, model),
                        identifiability=identifiability.report(dev, raw, model),
                        ablation=ablate.report(dev, raw, model))
            if (diag["order"]["breaches"]["standard"] != result["prefixes"]
                    or diag["ablation"]["original_floor"] != result["alias"]):
                raise ValueError("independent denominator or prefix mismatch")
            diagnostics[c] = diag
            print(c, result["counts"]["scored"], "pupils, six independent score vectors OK", flush=True)
        compare("results", dict(status="PARTIAL", release="BLOCKED", panels=panels,
                                joint=all(p["joint"] for p in panels.values())))
        compare("diagnostics", dict(status="PARTIAL", release="BLOCKED", panels=diagnostics,
                                    exploratory=True))
    print("72 archived measurements, school and design checks, order and alias tests OK. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    check()
    compare("keys", keys.report(primary=True))
    if args.folder:
        run(args.folder, args.fresh)
    elif args.fresh:
        parser.error("supply the private input folder for fresh costing")
    else:
        print("Public hashes and synthetic replay only. PARTIAL / BLOCKED.")
