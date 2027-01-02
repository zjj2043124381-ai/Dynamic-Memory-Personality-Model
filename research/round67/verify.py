"""R67 runs match the canonical registered packet, development and external artifacts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dmpm.activation_cost import encode
from research.round66 import meter, source, verify as previous
from . import study

HERE = Path(__file__).parent
FIT = "d40a29704c8f40ea38660737f767d70740c83a6806637cb33d5fc05de551183a"
LOCKED = {
    "research/round67/MODEL_LOCK.md": "ba5efc9b2f6dfe417f2f6e26d3e1e2b26ee87ad8df87ee8a866e33a1e62d16fe",
    "research/round67/PROTOCOL.md": "643e8a6bd825e5d79538a83ce0e9a39567e17170f4e5916d92312465b19806a9",
    "research/round67/budget.json": "19c2df99cb74e671d7206fc6d7bb1608d111c756a308a5770f4aa84a7f839167",
    "research/round67/development.json": "d80b56aae00638d99f8e041a03065d5bd0f5fd680519d1ea6b804e470ba9b8b1",
    "research/round67/diagnostics.json": "822d958bf39d2752914b574d4be557cd153bb9862930848d2c7fea6732c9e83c",
    "research/round67/liability.py": "e3dd6b726bd39a8f9f4230adef2b8abf6411603503250bc9d66abe00889692b2",
    "research/round67/replay.py": "9512bd16754a8d2ee3f256560e7d9c31da3a89d788846b00734548d4761f9ddd",
    "research/round67/results.json": "875a98d5c14b1f2f633af330d2b045a017551c7d7634d41fd714c68006a71e53",
    "research/round67/selective.py": "f770435f0897340f8be091079f363659654380d630a2dc58fe325849e918c702",
    "research/round67/study.py": "db94854d7f00068b11aeed02ba280685f78fc66e963e54b823d06365d5af5527"
}


def check():
    previous.check()
    for name, expected in LOCKED.items():
        body = (HERE.parents[1]/name).read_bytes().replace(b"\r\n", b"\n")
        if sha256(body).hexdigest() != expected:
            raise ValueError("registered file mismatch: "+name)


def compare(name, value):
    if encode(value)+b"\n" != (HERE/(name+".json")).read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError("aggregate mismatch: "+name)


def run(folder, fresh=False):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        _, dev = source.development(folder, root/"dev")
        lock = study.fit(root/"dev")
        if meter.fingerprint(lock) != FIT:
            raise ValueError("changed private fit")
        compare("development", study.development(dev, lock["models"]["1"]))
        path = root/"XKX"
        _, raw, design = source.build(folder, path, "XKX", pins=study.PINS)
        bill = json.loads((HERE/"budget.json").read_bytes())
        z, diag = study.results(path, dev, raw, design, lock, bill,
                               archived_digest=LOCKED["research/round67/budget.json"])
        compare("results", z)
        compare("diagnostics", diag)
        if fresh:
            kw = dict(engine=study.engine, registration=study.REG)
            alt = meter.measure(path, root/"fresh.json", lock, **kw)
            print("New comparison only", meter.verify(path, alt, lock, **kw)[0])
        print("Checked", z["counts"]["scored"], "pupils, nine heads, 54 archived measurements, "
              "prefixes, conflict and repairability. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", nargs="?", type=Path)
    cli.add_argument("--fresh", action="store_true")
    args = cli.parse_args()
    check()
    if args.folder:
        run(args.folder, args.fresh)
    elif args.fresh:
        cli.error("supply the two private inputs for fresh costing")
    else:
        print("Public checksums only. PARTIAL / BLOCKED.")
