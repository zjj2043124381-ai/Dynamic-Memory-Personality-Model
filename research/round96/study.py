"""R96. Retrospective only. Export aggregate statistics, never a person trace."""
import argparse
from collections import Counter, defaultdict
from math import fsum
from pathlib import Path
from statistics import fmean, median

from dmpm.activation_cost import encode
from research.round50.diagnostic import _tail
from research.round50.source import read
from research.round83 import model, study, verify
from . import boundary as b, fallback

PANELS = {
    "tutorial": (96001, "8eed8354dac45075a10900aefc6530034eb3ddc1443d175e055c4b6bcbdfca2b"),
    "alevchem": (96002, "9e473dc7ebf92a3160cc759873c6615c02d1fbea9bf56f6486afebcf2e95f782")
}
MODES = "minimax protected by_school probability severity random".split()


def _check(valid, why):
    if not valid:
        raise ValueError(why)


def _visible(rows):
    return [r[:4] for r in rows]


def cases(dev, frame, table, seed):
    """Require only frozen label-free enrollment fields for evaluation."""
    _check(all(len(row) == 4 and row[2] == "test" for row in frame), "test label exposed")
    _check(not {r[0] for r in dev} & {r[0] for r in frame}, "school overlap")
    _check(not {r[1] for r in dev} & {r[1] for r in frame}, "person overlap")
    cal = [r for r in dev if r[2] == "cal"]
    _check(cal, "no calibration data")
    p, q = [model.forecast(_visible(cal), table[key], key) for key in ("logit", "joint")]
    estimates = b.calibrate(zip(p, q, (r[4] for r in cal), strict=True))
    vectors = [model.forecast(frame, table[key], key) for key in ("logit", "joint", "dual")]
    return b.make([r[0] for r in frame], *vectors, estimates, seed)


def verify_geometry(rows):
    error = 0.
    for row in rows:
        p, q = row.p, row.q
        for hard, actual in ((False, row.m), (True, row.safe)):
            alt = b.bisect(p, q, hard)
            error = max(error, abs(actual-alt), abs(b.worst(p, q, alt)-b.worst(p, q, actual)))
        _check((row.cap > b.B+b.TOL) == row.impossible, "geometry classification")
        for y in (0, 1):
            adverse = row.impossible and (bool(y) == (row.q > row.p))
            for x, expected in ((row.dual, adverse), (row.safe, adverse), (row.m, row.impossible)):
                _check((b.gap(p, q, x, y) > b.B+b.TOL) == expected, "label witness")
            _check((row.dual-y)**2 - (p-y)**2 <= b.B+b.TOL, "not personal safe")
    _check(error <= b.TOL, "failed independent bisection")
    return dict(alternative_points=2*len(rows), label_witnesses=6*len(rows),
                personal_checks=2*len(rows), error_bound=b.TOL)


def _actual(row, y, x):
    loss = (x-y)**2
    p, q = loss-(row.p-y)**2, loss-(row.q-y)**2
    return dict(brier=loss, relative_p=p, relative_q=q, excess=max(0., p-b.B, q-b.B),
                harmed_p=p > study.EPS, breach_p=p > b.B+b.TOL, breach_q=q > b.B+b.TOL,
                breach_either=max(p, q) > b.B+b.TOL)


def full(rows, labels):
    profiles = defaultdict(list)
    for row, y in zip(rows, labels, strict=True):
        for name, x in row.options().items():
            profiles[name].append((_actual(row, y, x), b.worst(row.p, row.q, x)))
    results = {}
    for name, values in profiles.items():
        data, caps = zip(*values)
        def vector(key):
            return [v[key] for v in data]
        results[name] = dict(
            brier=fmean(vector("brier")), paired_tail_p=_tail(vector("relative_p")),
            paired_tail_q=_tail(vector("relative_q")), harm_p=sum(vector("harmed_p")),
            breach_p=sum(vector("breach_p")), breach_q=sum(vector("breach_q")),
            breach_either=sum(vector("breach_either")), mean_excess=fmean(vector("excess")),
            cvar_excess=_tail(vector("excess")), max_required=round(max(caps), 9),
            prospective=sum(x > b.B+b.TOL for x in caps))
    return results


def forecast_risk(rows, labels):
    truth = [_actual(t, y, t.dual) for t, y in zip(rows, labels, strict=True)]
    event = [v["breach_either"] for v in truth]
    severity = [v["excess"] for v in truth]
    results = dict(observed=fmean(event), observed_excess=fmean(severity))
    for kind in ("prior", "cal"):
        estimate = [t.probability(kind == "cal") for t in rows]
        prediction = [p*max(0., t.hard_cap-b.B) for p, t in zip(estimate, rows, strict=True)]
        results[kind] = dict(predicted=fmean(estimate), predicted_excess=fmean(prediction),
                             event_brier=fmean((a-z)**2 for a, z in zip(estimate, event, strict=True)),
                             excess_mse=fmean((a-z)**2 for a, z in zip(prediction, severity, strict=True)))
    return results


def matched(rows, labels):
    ids = b.direction_roster(rows)
    arms = defaultdict(list)
    for i, (row, y) in enumerate(zip(rows, labels, strict=True)):
        for name, shift in b.movements(row).items():
            x = row.p + (shift if i in ids else 0.)
            _check(.005 <= x <= .995 and b.worst(row.p, row.p, x) <= b.B+b.TOL,
                   "dose outside common support")
            arms[name].append(_actual(row, y, x))
    charged = b.FEE*len(ids)/len(rows)
    # Linear expectations only. A tail of per-person expectations is not an expected tail.
    expected = {name: dict(charged_gap_p=fmean(d["relative_p"] for d in values)+charged,
                           harmed_p=sum(d["harmed_p"] for d in values),
                           breaches=sum(d["breach_either"] for d in values),
                           mean_excess=fmean(d["excess"] for d in values))
                for name, values in arms.items()}
    a, c = expected["toward_q"], expected["away_q"]
    expected["fair_sign"] = {key: (a[key]+c[key])/2 for key in a}
    fair = expected["fair_sign"]
    _check(abs(fair["charged_gap_p"] - charged - b.DOSE**2*len(ids)/len(rows)) <= b.TOL
           and fair["harmed_p"] == len(ids)/2, "fair sign inconsistency")
    return dict(seats=len(ids), dose=b.DOSE, fee_per_seat=b.FEE, overall=expected)


def _context(rows, labels):
    scores = []
    for t, y in zip(rows, labels, strict=True):
        observed = _actual(t, y, t.dual)
        personal = _actual(t, y, t.p)
        scores.append((observed, personal))
    return scores


def panel_slice(rows, scores, k, mode):
    if not 0 < k <= len(rows) or len(scores) != len(rows):
        raise ValueError("invalid coverage")
    chosen = b.choose(rows, k, mode)
    total, selected = Counter(t.site for t in rows), Counter(rows[i].site for i in chosen)
    n = len(rows)
    hits = [scores[i][0] for i in chosen]
    fallback = [v[int(i not in chosen)] for i, v in enumerate(scores)]
    calls = sum(t.impossible for i, t in enumerate(rows) if i in chosen)
    minimum = b.seats_bound(rows, k, mode == "by_school")
    _check(len(chosen) == k and calls >= minimum, "quota violation")
    if mode != "random":
        _check(calls == minimum, "failed conflict minimum")
    cost = fsum(v["brier"] for v in hits)+k*b.FEE
    full_personal = fsum(v[1]["brier"] for v in scores)
    return dict(
        quota_lower_bound=minimum, conflict_seats=calls,
        minimum_cap_given_roster=round(max(rows[i].cap for i in chosen), 9),
        minimum_cap_hard_p=round(max(rows[i].hard_cap for i in chosen), 9),
        site_mad=sum(abs(selected[s]-count*k/n) for s, count in total.items())/n,
        selected_brier=fmean(t["brier"] for t in hits),
        selected_breaches=sum(t["breach_either"] for t in hits),
        selected_excess=fmean(t["excess"] for t in hits),
        selected_tail_p=_tail([t["relative_p"] for t in hits]),
        selected_tail_q=_tail([t["relative_q"] for t in hits]),
        selected_harmed_p=sum(t["harmed_p"] for t in hits),
        fallback_breaches=sum(t["breach_either"] for t in fallback),
        fallback_charged=fmean(t["brier"] for t in fallback)+k*b.FEE/n,
        reject18_charged=(cost+(n-k)*.18)/n,
        reject25_charged=(cost+(n-k)*.25)/n,
        reject_break_even=(full_personal-cost)/(n-k) if k < n else None)


def frontier(rows, labels):
    scores = _context(rows, labels)
    table = {}
    for level in (50, 75, 90, 100):
        k = len(rows)*level//100
        variants = MODES if level != 100 else ["minimax"]
        table[str(level)] = dict(seats=k, variants={
            mode: panel_slice(rows, scores, k, mode) for mode in variants})
    return table


def leave_one(rows, labels):
    # Deleting a whole held-out school cannot modify a remaining within-school mean.
    # Regenerate the 75% selection, preserving each survivor's random order.
    sites = sorted({r.site for r in rows})
    updates = defaultdict(list)
    frozen = [(r, y, r.options()) for r, y in zip(rows, labels, strict=True)]
    for site in sites:
        panel = [(r, y, v) for r, y, v in frozen if r.site != site]
        kept = [r for r, _, _ in panel]
        target = [y for _, y, _ in panel]
        scores = _context(kept, target)
        def selected(name):
            use = b.choose(kept, 3*len(kept)//4, name)
            return (sum(scores[i][0]["breach_either"] for i in use)/len(use),
                    fmean(scores[i][0]["excess"] for i in use))
        standard = selected("minimax")
        for mode in ("probability", "severity", "by_school"):
            actual = selected(mode)
            updates[mode+"_minus_minimax75_rate"].append(actual[0]-standard[0])
            updates[mode+"_minus_minimax75_excess"].append(actual[1]-standard[1])
        for name in ("cal_count", "cal_excess", "minimax_all"):
            gaps = [(v[name]-y)**2-(r.dual-y)**2 for r, y, v in panel]
            updates[name+"_minus_dual_brier"].append(fmean(gaps))
    return dict(schools=len(sites), differences={
        key: dict(median=median(values), always_lower=max(values) < -study.EPS,
                  always_higher=min(values) > study.EPS)
        for key, values in updates.items()})


def publish(output):
    """Suppress nonzero rare counts and positive-excess scores with <10 contributors."""
    for panel in output.values():
        records = list(panel["full"].values())+list(panel["matched"]["overall"].values())
        for name in ("frontier", "fallback"):
            levels = panel[name] if name == "frontier" else panel[name]["curves"]
            records.extend(v for block in levels.values() for v in block["variants"].values())
        for record in records:
            for metric in ("breaches", "breach_either", "selected_breaches"):
                if record.get(metric) is not None and 0 < record[metric] < 10:
                    for field in ("mean_excess", "cvar_excess", "selected_excess"):
                        if field in record:
                            record[field] = None
            if 0 < (record.get("exposed") or 0) < 10:
                record["worst_mean_excess"] = None
            for name in ("breaches", "breach_either", "breach_p", "breach_q", "exposed", "minimum",
                         "fallback_breaches", "selected_breaches", "harmed_p", "moved"):
                if record.get(name) is not None and 0 < record[name] < 10:
                    record[name] = None
    return output


def report(root):
    verify.check()
    reference = verify.archive.load("results")["panels"]
    output = {}
    for panel, (seed, digest) in PANELS.items():
        folder = Path(root)/panel
        lock = study.fit(folder/"dev", panel)
        table = lock["models"]["1"]
        dev = read(folder/"dev", "dev")[1]
        manifest, data = read(folder/"test", "test")
        _check(manifest["sha256"] == digest and manifest["counts"] == reference[panel]["counts"]
               and len(data) == manifest["counts"]["scored"], "test projection drift")
        rows = cases(dev, _visible(data), table, seed)
        flipped = [r[:4]+[1-r[4]] for r in data]
        _check(rows == cases(dev, _visible(flipped), table, seed), "outcome leak")
        geometry = verify_geometry(rows)
        # Reproduce the original all-arm audit, including independently computed forecasts.
        scores = {k: model.losses(data, table[k], k) for k in model.ARMS}
        audit = study.diagnostic(data, table, scores)
        ref = reference[panel]
        _check(audit == ref["audit"] and
               all(fmean(scores[k]) == ref["arms"][k]["mean"] for k in scores),
               "legacy R83 score mismatch")
        labels = [r[4] for r in data]
        complete = full(rows, labels)
        dual = complete["dual"]
        _check(dual["breach_q"] == audit["decisions"]["dual"]["breaches"]["joint"]
               and dual["prospective"] == audit["infeasible"]
               and complete["minimax_all"]["breach_either"] == audit["infeasible"],
               "conflict identity")
        output[panel] = dict(n=len(rows), seed=seed, geometry=geometry, full=complete,
                             risk=forecast_risk(rows, labels), matched=matched(rows, labels),
                             frontier=frontier(rows, labels), leave_one=leave_one(rows, labels),
                             fallback=fallback.report(rows, labels))
    return dict(status="PARTIAL", release="BLOCKED", origin="R83 retrospective", panels=publish(output))


def run(root, create=False):
    data = encode(report(root))+b"\n"
    target = Path(__file__).with_name("results.json")
    if create:
        with target.open("xb") as out:
            out.write(data)
    _check(data == target.read_bytes().replace(b"\r\n", b"\n"), "aggregate mismatch")
    print("R96 aggregate verified. PARTIAL / BLOCKED.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--create", action="store_true")
    opts = parser.parse_args()
    run(opts.folder, opts.create)
