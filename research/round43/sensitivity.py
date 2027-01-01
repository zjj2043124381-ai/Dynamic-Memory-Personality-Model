"""Post hoc selection audit, no access to new accounts or refitting."""
from collections import defaultdict
from pathlib import Path
from statistics import fmean
import json

from dmpm.activation_cost import encode
from dmpm.evidence_memory import WARM, priors
from dmpm.repeat_guard import run
from .cost import load, manifest_for
from .replication import selections


def audit_case(h, model):
    guard, weak = [], []
    run(h, "guard", model, guard)
    run(h, "local_fixed", model, weak)
    keys = selections(guard)
    full = any(row[3] >= 3 for row in guard)
    scored = "with_run" in keys
    category = "scored" if scored else "warm_or_boundary" if full else "no_run"
    # First scored trigger eligible without conditioning on the response being issued.
    j = next((t for t in range(WARM, len(h)) if guard[t][2]), None)
    prior_clean = j is not None and j >= WARM+2 and not any(r[3] >= 3 for r in guard[:j])
    gain = [weak[t][0]-guard[t][0] for t in range(WARM, len(h))]
    first = (gain[j-WARM], int(bool(guard[j][3]))) if prior_clean else None
    # Alternative rule forbids promotion on the first two scored batches.
    delayed = sum(gain[2:])/len(gain)
    return dict(category=category, gain=fmean(gain), exposure=j is not None,
                delayed=delayed, active_late=any(r[2] for r in guard[WARM+2:]), first=first)


def summary(panel, model):
    cases = [audit_case(h, model) for h in panel]
    part = defaultdict(list)
    for r in cases:
        part[r["category"]].append(r)
        if r["category"] != "scored":
            part["without_scored_run"].append(r)
    out = {}
    for group, rows in part.items():
        out[group] = dict(n=len(rows), triggered=sum(r["exposure"] for r in rows),
                          mean_gain=fmean(r["gain"] for r in rows),
                          contribution=sum(r["gain"] for r in rows)/len(cases))
    first = [r["first"] for r in cases if r["first"] is not None]
    result = dict(groups=out, accounts=len(cases),
                  late_only_gain=fmean(r["delayed"] for r in cases),
                  late_only_exposed=sum(r["active_late"] for r in cases))
    if first:
        result["first_trigger"] = dict(n=len(first), confirmed=sum(y for _, y in first),
                                       gain=fmean(x for x, _ in first),
                                       better=sum(x > 1e-14 for x, _ in first),
                                       worse=sum(x < -1e-14 for x, _ in first))
    return result


def evaluate(folder):
    manifest_for(folder, True)
    fit = priors(load(folder, "fit"))
    return dict(post_hoc=True, status="PARTIAL", release="BLOCKED",
                discovery=summary(load(folder, "test"), fit),
                replication=summary(json.loads((Path(folder)/"second").read_bytes()), fit))


if __name__ == "__main__":
    import sys
    print(encode(evaluate(sys.argv[1])).decode("ascii"))
