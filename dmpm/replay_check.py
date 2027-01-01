"""Independent Rust check for the R37 fixed-point forecaster, no network."""
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile

from .recovery_forecast import Forecast


def challenge(seed=37003):
    rng = random.Random(seed)
    for size in (1, 2, 8, 9, 20, 100):
        for _ in range(12):
            data = [tuple((rng.randrange(2), rng.randrange(2))
                          for _ in range(rng.randint(1, 12))) for _ in range(size)]
            yield data
            # Reconstruct from retained observations after withdrawing a batch.
            if size > 1:
                yield data[:size//2] + data[size//2+1:]


def check(streams=None, require=False):
    source = Path(__file__).resolve().parents[1] / "research/round37/replay.rs"
    lines, reference = [], []
    for batches in challenge() if streams is None else streams:
        lines.append("-")
        model = Forecast()
        for batch in batches:
            lines.append(" ".join(f"{c}{y}" for c, y in batch))
            before = [model.predict(0), model.predict(1)]
            model.update(batch)
            reference.append(" ".join(map(str, [*before, model.q, *model.risks])))
    if not reference:
        raise ValueError("empty replay")
    wire = ("\n".join(lines) + "\n").encode("ascii")
    expected = ("\n".join(reference) + "\n").encode("ascii")
    result = dict(status="PARTIAL", release_gate="BLOCKED",
                  batches=len(reference), input_sha256=hashlib.sha256(wire).hexdigest(),
                  python_sha256=hashlib.sha256(expected).hexdigest(),
                  rust_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  rust_sha256=None, byte_equal=None, rustc=None)
    rustc = shutil.which("rustc")
    if not rustc:
        if require:
            raise RuntimeError("rustc missing")
        return result
    with tempfile.TemporaryDirectory() as folder:
        exe = str(Path(folder) / ("r37.exe" if os.name == "nt" else "r37"))
        result["rustc"] = subprocess.check_output([rustc, "--version"], text=True).strip()
        subprocess.run([rustc, "--edition=2021", "-O", "-D", "warnings", str(source),
                        "-o", exe], check=True, timeout=120)
        actual = subprocess.run([exe], input=wire, stdout=subprocess.PIPE,
                                timeout=120, check=True).stdout
        result["rust_sha256"] = hashlib.sha256(actual).hexdigest()
        result["byte_equal"] = actual == expected
        if not result["byte_equal"]:
            raise ValueError("cross-language replay disagreement")
        for bad in (b"\n", b"01 02\n", b"not binary\n"):
            if subprocess.run([exe], input=bad, capture_output=True, timeout=10).returncode == 0:
                raise ValueError("Rust accepted invalid input")
    return result


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 2:
        from .account_holdout import load_external
        accounts, _ = load_external(sys.argv[1])
        streams = ([batch for _, batch in user] for user in accounts)
        result = check(streams=streams, require=True)
        result["people"] = len(accounts)
    else:
        result = check(require=True)
    print(json.dumps(result, sort_keys=True))
