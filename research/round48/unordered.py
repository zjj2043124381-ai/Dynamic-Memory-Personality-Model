"""R48 descriptive replay of the order-independent follow-up, no model search."""
from collections import Counter
from math import fsum, sqrt
import json
from pathlib import Path

from dmpm import safe_strength
from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from . import cost, unordered_cost as meter
from .unordered_risk import summarize

SPEC = "5351ed5782fa923cc8c36c5ed01cc4b4c902081d"


def _reference(history, fit, traces, counters):
    """Independent prefix computation via power sums, without picking a first label."""
    groups = {}
    observed = {}
    n = days = 0
    w = recent = None
    for ts, cs in history:
        if ts:
            if w is None:
                raise ValueError("unreleased prefix")
            total = fsum(fsum(v) for v in observed.values())
            for j, (k, _) in enumerate(ts):
                v = observed.get(k, ())
                i = min(.99, max(.01, fit[k]))
                d = .75*total/(n+6)+.25*fsum(v)/(len(v)+6)
                a = min(.99, max(.01, fit[k]+d))
                if n < 50 and abs(d) <= .05+1e-14:
                    a = i
                for arm in meter.NEW:
                    z = .85 if arm == "unordered_static" else w
                    p = traces[arm][days][j]
                    lo = max(min(i, a), 1-sqrt((1-z)*(1-i)**2+z*(1-a)**2))
                    hi = min(max(i, a), sqrt((1-z)*i**2+z*a**2))
                    if not lo-1e-12 <= p <= hi+1e-12:
                        raise ValueError("two-label envelope failure")
                    offset = z*(a-i)
                    prefer = (a-i)*(recent-offset) > 0
                    expected = i+offset if arm == "unordered_fixed" else (
                        hi if (a > i) == prefer else lo)
                    if abs(p-expected) > 1e-12:
                        raise ValueError("independent arithmetic mismatch")
                    c = counters[arm]
                    c["targets"] += 1
                    c["away_from_prior"] += abs(p-i) > 1e-14
                    c["different_switch"] += abs(p-traces["switch"][days][j]) > 1e-12
                    c["different_fixed"] += abs(p-traces["unordered_fixed"][days][j]) > 1e-12
            days += 1
        if not cs:
            continue
        recent = fsum(y-fit[k] for _, k, y in cs)/len(cs)
        for src, k, y in cs:
            observed.setdefault(k, []).append(y-fit[k])
            if w is None:
                groups.setdefault(src, []).append(y)
        n += len(cs)
        if w is None and len(groups) >= 3:
            r = [sum(v)/len(v) for v in groups.values()]
            m, s = len(r), fsum(r)
            prob = (s**3-3*s*fsum(x*x for x in r)+2*fsum(x**3 for x in r))/(m*(m-1)*(m-2))
            w = .85-.13*prob
    if not days or any(len(x) != days for x in traces.values()):
        raise ValueError("incomplete score trace")
    return w


def evaluate(root, ledger):
    meta = cost.validate(root)
    model = cost.fit(root)
    columns = {k: [] for k in meter.ARMS}
    prior = []
    counters = {k: Counter() for k in meter.NEW}
    levels = Counter()
    for h in cost.histories(root):
        alt = [(t, c[::-1]) for t, c in h]
        traces = {k: [] for k in (*meter.NEW, "switch")}
        prior.append(safe_strength.predict(h, "item", model))
        for k, values in columns.items():
            fn = meter.predictor(k)
            score = fn(h, k, model, trace=traces.get(k))
            if k in meter.NEW:
                rev = []
                if fn(alt, k, model, trace=rev) != score or rev != traces[k]:
                    raise ValueError("within-day permutation changed a forecast")
            values.append(score)
        w = _reference(h, model, traces, counters)
        levels["low" if w <= .72+1e-12 else "high" if w >= .85-1e-12 else "interior"] += 1
    n = sum(meta["flow"][b] for b in "AB")
    total = sum(meta["support"][b]["steps"] for b in "AB")
    hashes = {k: digest(encode(v)) for k, v in columns.items()}
    valid = dict(receipt=meter.RECEIPT, model=digest(encode(model)), accounts=n,
                 targets=total, days=sum(meta["support"][b]["days"] for b in "AB"),
                 persisted_bytes={k: len(encode(v)) for k, v in columns.items()},
                 scores={k: hashes[k] for k in meter.CONTROLS})
    meter.check(ledger, valid, hashes)
    if (n != len(prior) or any(c["targets"] != total for c in counters.values())
            or digest(encode(prior)) != meter._frozen()["scores"]["item"]
            or cost.validate(root) != meta):
        raise ValueError("inconsistent references or exposure")
    risk = summarize(columns, prior, meta["flow"]["A"])
    prices = {k: all(ledger[p]["paired_cost_pass"][k] for p in meter.PHASES)
              for k in meter.GATE}
    return dict(status="PARTIAL", release="BLOCKED", exploratory=True, reused_panel=True,
                amendment=SPEC, accounts=n, targets=total, scores=hashes, counts=counters,
                coefficients=levels, reverse_day_equal=True, reference_tolerance=1e-12,
                risk=risk, cost_pass=prices,
                screening_only=[k for k in meter.GATE if risk[k]["joint_point"] and prices[k]])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_suffix(".json")
    ledger = json.loads(path.with_name("unordered_budget.json").read_bytes())
    body = encode(evaluate(args.folder, ledger))+b"\n"
    if args.replay:
        if body != path.read_bytes():
            raise ValueError("non-identical unordered replay")
    else:
        with path.open("xb") as f:
            f.write(body)
    print(digest(body))
