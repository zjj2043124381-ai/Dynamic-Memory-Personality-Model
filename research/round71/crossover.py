"""R71 cost crossover. The legacy control is a second implementation of reserve."""
import json
from pathlib import Path
from statistics import fmean

from dmpm.activation_cost import encode
from research.round50.source import read
from research.round66 import meter
from research.round68 import reserve, study, verify as original
from . import fused

ARMS = (*fused.ARMS[:5], "legacy", *fused.ARMS[5:])
HERE = Path(__file__).parent


def fit(data, arm=None):
    if arm is None:
        versions = fused.fit(data)
        legacy = reserve.fit(data, "reserve")
        if encode(versions["reserve"]) != encode(legacy):
            raise ValueError("reserve fit mismatch")
        return {**versions, "legacy": legacy}
    return reserve.fit(data, "reserve") if arm == "legacy" else fused.fit(data, arm)


def subset(model, arm):
    if arm == "legacy":
        if model[arm]["arm"] != "reserve" or encode(model[arm]) != encode(model["reserve"]):
            raise ValueError("legacy and fused must use the same parameters")
        return model[arm]
    return fused.subset(model, arm)


def losses(data, model, arm="reserve"):
    return reserve.losses(data, model, "reserve") if arm == "legacy" else fused.losses(data, model, arm)


def train(path, registration):
    """Re-fit both algorithms. Never accept a statistically different head."""
    from . import crossover
    previous = study.fit(path)
    if meter.fingerprint(previous) != original.FIT:
        raise ValueError("legacy lock changed")
    lock = meter.train(path, engine=crossover, registration=registration)
    keys = lock["models"]["1"]
    if any(encode(keys[k]) != encode(previous["models"]["1"][k]) for k in fused.ARMS):
        raise ValueError("fitted heads changed")
    return lock


def exact(data, models):
    """Check every output rather than just equality of per-person loss."""
    counts = {}
    for k in fused.ARMS:
        a, b = fused.compile_model(models, k), reserve.compile_model(models, k)
        n = 0
        for row in data["rows"]:
            visible = [None, None, None, row[3], [[item[0]] for item in row[4]]]
            left, right = fused.forecasts(visible, a), reserve.forecasts(visible, b)
            for p, q in zip(left, right, strict=True):
                if float(p).hex() != float(q).hex():
                    raise ValueError("changed probability in "+k)
                n += 1
        if n != data["counts"]["forecasts"]:
            raise ValueError("missing predictions")
        counts[k] = n
    return counts


def analysis(path, lock, country, bill, registration, digest=None):
    from . import crossover
    if country not in study.SEEDS:
        raise ValueError("unknown panel")
    old = HERE.parent/"round68"
    prior = json.loads((old/("budget_"+country.lower()+".json")).read_bytes())
    if prior["test"] != bill["test"] or prior["dev"] != bill["dev"]:
        raise ValueError("changed study populations")
    for key in ("models", "scores"):
        if (bill[key]["reserve"] != bill[key]["legacy"] or
                any(bill[key][k] != prior[key][k] for k in fused.ARMS)):
            raise ValueError("changed R68 vector or model")
    passing, scores = meter.verify(path, bill, lock, engine=crossover, registration=registration,
                                   archived_digest=digest)
    if scores["legacy"] != scores["reserve"]:
        raise ValueError("unequal sibling arms")
    checks = exact(read(path, "test")[1], lock["models"]["1"])
    study_results = json.loads((old/"results.json").read_bytes())["panels"][country]
    means = {k: fmean(v) for k, v in scores.items()}
    for k in fused.ARMS:
        if abs(study_results["arms"][k]["mean"]-means[k]) > 1e-14:
            raise ValueError("mean mismatch")
    phases = {}
    for phase in ("serve", "full"):
        summary = bill[phase]["arms"]
        phases[phase] = {k: dict(cpu_ms=d["median_cpu_ns"]/1e6, units=d["median_units"],
                                 peak_bytes=max(t["peak_rss_bytes"] for t in d["runs"]))
                         for k, d in summary.items()}
    return dict(country=country, people=len(scores["reserve"]), checks=checks,
                score_vectors_match=True, means=means, phases=phases, cost_pass=passing,
                strict_implementation_pass=passing["legacy"],
                three_anchor_breaches=study_results["prefixes"]["any"],
                prior_joint=study_results["joint"], joint=False)


def aggregate(panels):
    if set(panels) != set(study.SEEDS):
        raise ValueError("incomplete country set")
    if any(p["three_anchor_breaches"] <= 0 or p["prior_joint"] or p["joint"] for p in panels.values()):
        raise ValueError("unexpected release status")
    return dict(status="PARTIAL", release="BLOCKED", reuse="R68, no new human holdout",
                implementation_pass=all(p["strict_implementation_pass"] for p in panels.values()),
                panels=panels, joint=False)


if __name__ == "__main__":
    import sys
    from research.round54.cost import worker
    worker(*sys.argv[1:], engine=sys.modules[__name__])
