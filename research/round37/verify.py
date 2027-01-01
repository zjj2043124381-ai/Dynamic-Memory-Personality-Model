"""Offline release checks. Optional account replay consumes a local official ZIP."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from dmpm import account_holdout as external
from dmpm.archived_risk import ROOT, rerun
from dmpm.person_risk import paired_risk
from dmpm.replay_check import check

HERE = Path(__file__).resolve().parent
COMMON = "bb2900fecdfefbbe11c47db86cd5d021f276267fb85e4fdcf06e9304c4e9448b"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def public_evidence():
    for row in json.loads((ROOT / "release_manifest.json").read_bytes())["entries"]:
        payload = (ROOT / row["path"]).read_bytes()
        require(len(payload) == row["bytes"] and external.digest(payload) == row["sha256"],
                "legacy manifest mismatch " + row["path"])
    require(external.digest((ROOT / "exp04_persistent_common.py").read_bytes()) == COMMON,
            "original SQLite dependency changed")
    ext, parity, withdrawal = read("external"), read("parity"), read("withdrawal")
    history = read("history")
    for v in (ext, parity, withdrawal, history, *read("stress").values()):
        require((v["status"], v["release_gate"]) == ("PARTIAL", "BLOCKED"), "status")
    require(ext["protocol"] == external.PROTOCOL and ext["archive_sha256"] == external.ARCHIVE,
            "release pins")
    require(withdrawal["physical_erasure"] == "BLOCKED", "physical gate")
    require(parity["external"]["people"] == ext["support"]["eligible_people"], "replay set")
    for k in ("synthetic", "external"):
        result = parity[k]
        require(result["byte_equal"] is True and result["rust_sha256"] == result["python_sha256"]
                and result["rust_source_sha256"] == external.digest((HERE/"replay.rs").read_bytes()),
                "parity metadata")
    require(check()["python_sha256"] == parity["synthetic"]["python_sha256"], "synthetic replay")
    require(history == rerun(), "historical person ledger")
    rows = ext["resources"]["policies"]
    require(set(rows) == set(external.ARMS) and ext["resources"]["caps"] == external.CAPS,
            "resource arms")
    for name, result in rows.items():
        repetitions = result["measurements"]
        require(len(repetitions) == 3 and {r["repetition"] for r in repetitions} == {0, 1, 2},
                "incomplete timing")
        for row in repetitions:
            computed = external.metering(row)
            require(row["complete"] and not row["violations"] and
                    all(row[k] == v for k, v in computed.items()), "metering")
        require(sorted(r["units"] for r in repetitions)[1] == result["median_units"], "median")
    return ext, parity


def account_replay(path, ext, parity):
    from dmpm.recovery_forecast import ARMS
    data, counts = external.load_external(path)
    require(all(ext["support"][k] == v for k, v in counts.items()), "split changed")
    replay = check(([b for _, b in u] for u in data))
    for key in ("batches", "input_sha256", "python_sha256"):
        require(replay[key] == parity["external"][key], "external replay " + key)
    ledger = {k: [external.evaluate(u, k)[0] for u in data] for k in ARMS}
    matrix, n = external.score_matrix(ledger)
    delayed, m = external.score_matrix(ledger, 2)
    require(len(matrix) == ext["support"]["eligible_people"] and
            n == ext["support"]["scored_events"] and m == ext["support"]["day_events"]
            and len(delayed) == ext["support"]["day_people"], "denominators")
    for arm, value in zip(ARMS, delayed.mean(axis=0)):
        require(math.isclose(value, ext["day_means"][arm], abs_tol=1e-12), "day sensitivity")
    require(paired_risk(matrix, ARMS) == ext["primary"], "external point or interval drift")
    print(f"Reproduced {len(matrix)} accounts and {n} forecasts. Timings are host-dependent.")


def legacy_tests():
    """Run the reviewed R30–36 archive tests in isolated per-module processes."""
    # Keep old fixtures below a short writable path on Windows.
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
        folder = Path(td)
        common = folder / "exp04_persistent_common.py"
        common.write_bytes((ROOT/common.name).read_bytes())
        modules = []
        for n in range(30, 37):
            with ZipFile(ROOT / f"artifacts/round{n}.zip") as archive:
                for key in archive.namelist():
                    if not key.endswith((".py", ".json", ".rs", ".txt", ".md", ".toml", ".jsonl")):
                        continue
                    require(key.startswith(f"r{n}/") and ".." not in key
                            and ":" not in key and chr(92) not in key, "bad member")
                    target = folder/key
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(key))
                    if target.name.startswith("test_") and target.suffix == ".py":
                        modules.append(target)
        require(len(modules) == 46, "test file count")
        for module in sorted(modules):
            subprocess.run([sys.executable, "-B", "-m", "unittest", "-q", module.stem],
                           cwd=module.parent, timeout=90, check=True)
        for n in range(31, 37):
            ref = folder / f"r{n}/experiments/exp04/exp04_persistent_erasure_r{n}_results.json"
            got = subprocess.check_output([sys.executable, "-B", str(common), str(n)],
                                          cwd=folder, timeout=90)
            require(json.loads(got)["final_hash"] == json.loads(ref.read_bytes())["final_hash"],
                    f"SQLite state changed in R{n}")
        print("46 historical test modules and six archived SQLite final hashes matched.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--movielens", type=Path)
    parser.add_argument("--archives", action="store_true")
    args = parser.parse_args()
    evidence, hashes = public_evidence()
    if args.movielens:
        account_replay(args.movielens, evidence, hashes)
    if args.archives:
        legacy_tests()
    print("Evidence consistent. Status PARTIAL, release BLOCKED.")
