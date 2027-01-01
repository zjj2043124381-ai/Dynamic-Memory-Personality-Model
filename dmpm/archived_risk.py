"""Descriptive reanalysis of archived R30-R36 simulations without executing ZIP code."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from .person_risk import panel, cvar95, paired_risk

ROOT = Path(__file__).resolve().parents[1] / "research/round30_36"
ARMS = ("dynamic_gate", "always_read", "hysteresis_probe", "pause_on_surprise")
STRATA = ("stable", "reversal", "transient_noise")


def rerun():
    manifest = json.loads((ROOT / "release_manifest.json").read_bytes())
    pins = {r["path"]: r["sha256"] for r in manifest["entries"]}
    result = {}
    for n in range(30, 37):
        filename = f"artifacts/round{n}.zip"
        path = ROOT / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != pins[filename]:
            raise ValueError("unverified archive")
        with ZipFile(path) as z:
            data = json.loads(z.read(f"r{n}/experiments/exp06/exp06_recovery_cost_r{n}_results.json"))
        rows = [(r["person"], r["scenario"], r["policy"], r["loss"]) for r in data["results"]]
        people = range(data["parameters"]["persons"])
        losses = panel(rows, people, STRATA, ARMS)
        reverse = panel([r for r in rows if r[1] == "reversal"], people, ["reversal"], ARMS)
        harm = losses[:, 0] - losses[:, 1]
        result[f"R{n}"] = dict(people=len(people), rows=len(rows), mean_harm=float(harm.mean()),
            worst_harm=float(harm.max()), harmed=int((harm > 0).sum()),
            cvar95_harm=float(cvar95(harm)), reversal_harm=float((reverse[:, 0]-reverse[:, 1]).mean()),
            cvar95={arm: float(cvar95(x)) for arm, x in zip(ARMS, losses.T)})
        if n == 36:
            result["r36_family"] = paired_risk(losses, ARMS)
    return dict(status="PARTIAL", release_gate="BLOCKED", simulations=result)


if __name__ == "__main__":
    print(json.dumps(rerun(), sort_keys=True, indent=2))
