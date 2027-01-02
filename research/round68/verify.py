"""R68 public integrity checks and full private reconstruction."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dmpm.activation_cost import encode
from research.round66 import meter
from research.round67 import verify as previous
from . import reserve, source, study, catalog

HERE = Path(__file__).parent
FIT = "5644ed6615fa6e8dacf7a51230c822045c41e65a4f621e78c9159b30cc9d9c68"
LOCKED = {
    "research/round68/MODEL_LOCK.md": "bae497de888e386cf53b7e034770437bbe5274ccf650185e3efa230f1e9ab01d",
    "research/round68/PROTOCOL.md": "d750eed01eac4f6c34d17fc4f3a50c4d2a2b15e39fc09609e35de84a29a5b64b",
    "research/round68/budget_jor.json": "ad6577ad602c224f3119511f4c02629472c6d22eec7404544c307bcd658eab1c",
    "research/round68/budget_kor.json": "e7ba159728a4c77d5a816285d2910a0360d69cd929f0f326b05c840b4abf1b04",
    "research/round68/budget_swe.json": "5e5876b42b2a52f2edc29cf3c7574ed3f6f5c05bf9cc50cf75f44a042cfa5488",
    "research/round68/catalog.json": "dba129e4fcc51f0704184d0e16dbb6a7f40e2f63aa0111081d4a6ba9c015c802",
    "research/round68/catalog.py": "3cc51e52dcd36cece4a5e02dfd2f5ad80a6e59a1cabaa7fbf039e1c74d489f83",
    "research/round68/certificate.py": "8927c66510f6efd7610f023c0c6dae8b776f8b63c98ee75cc1ed9f10e878d10a",
    "research/round68/diagnostics.json": "81bb6e67e5e9d630519ed1efd32cbffcae46a265e209f6eca9bb93d7532a6833",
    "research/round68/reader.py": "eaabb6e8732cb1f35922600e26ce94f2d898178daa14520c2731ed317275d3ff",
    "research/round68/replay.py": "ee86334e0fdc988ec1ad9f6e9f7ee6396c511a3aaee36d0e2f3a45a92f3f8e19",
    "research/round68/reserve.py": "95b5b4280d48e044412c7a26c71d376b72a5ea1124059c54ad2a7c89c37de97f",
    "research/round68/results.json": "c88d1ea5e91b4191ff7142253144c4be46eb0371bbe472313d8e6331e5cb3ca3",
    "research/round68/source.py": "8bb97e440b892b655458105309caeb5d9b267cce082ddeb9b37feef4d6d3d7ab",
    "research/round68/study.py": "f13dffd13028af7ac0ac90d9b013c86949dfb1b4bcfdcbf73c6b3255638cc42f",
    "research/round68/transfer.py": "c69cb5344e6140be72637a3898380f1650edc62bd797060acb276c2c09594211"
}


def check():
    previous.check()
    for name, expected in LOCKED.items():
        body = (HERE.parents[1]/name).read_bytes().replace(b"\r\n", b"\n")
        if sha256(body).hexdigest() != expected:
            raise ValueError("locked file mismatch: "+name)


def compare(name, result):
    if encode(result)+b"\n" != (HERE/(name+".json")).read_bytes().replace(b"\r\n", b"\n"):
        raise ValueError("changed aggregate: "+name)


def run(folder, fresh=False):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        compare("catalog", catalog.report(folder))
        source.development(folder, root/"dev")
        lock = study.fit(root/"dev")
        if meter.fingerprint(lock) != FIT:
            raise ValueError("grade-4 training drift")
        panels, diagnostics = {}, {}
        for country in source.PINS:
            path = root/country
            _, design, alternate = source.build(folder, path, country)
            suffix = "budget_"+country.lower()+".json"
            bill = json.loads((HERE/suffix).read_bytes())
            if fresh:
                kw = dict(engine=reserve, registration=study.REG)
                new = meter.measure(path, root/suffix, lock, **kw)
                print("fresh only", country, meter.verify(path, new, lock, **kw)[0])
            z, audit = study.analyze(country, path, design, alternate, lock, bill,
                                     LOCKED["research/round68/"+suffix])
            panels[country], diagnostics[country] = z, audit
            print(country, "verified", z["counts"]["scored"], "pupils, two readers, eight score vectors",
                  flush=True)
        compare("results", dict(status="PARTIAL", release="BLOCKED", panels=panels,
                                joint=all(q["joint"] for q in panels.values())))
        compare("diagnostics", dict(status="PARTIAL", release="BLOCKED", panels=diagnostics,
                                    exploratory=True))
    print("All grade transfers, 144 process receipts and debit audits matched. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", nargs="?", type=Path)
    cli.add_argument("--fresh", action="store_true")
    args = cli.parse_args()
    check()
    if args.folder:
        run(args.folder, args.fresh)
    elif args.fresh:
        cli.error("supply private input folder for fresh costing")
    else:
        print("Public checksums only. PARTIAL / BLOCKED.")
