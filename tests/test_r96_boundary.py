"""Synthetic independent checks of R96 bounds, selection, charges and disclosure."""
from collections import Counter
from itertools import combinations, product
import json
from math import fsum
from pathlib import Path
import unittest

from research.round96 import boundary as b, fallback as f, study as s


def make(p, q, tie=0, site=1, r=.5):
    lo, hi = sorted((p, q))
    low = (lo*lo+.008)**.5
    high = 1-((1-hi)**2+.008)**.5
    if high > low:
        x = low if p < q else high
    else:
        x = min(low, max(high, p))
    return b.case(site, tie, p, q, x, r)


def panel():
    return [make(p, q, i, site, r) for i, (p, q, site, r) in enumerate([
        (.5, .5, 1, .2), (.5, .51, 1, .3), (.2, .8, 2, .82),
        (.7, .45, 2, .26), (.49, .48, 2, .52), (.01, .01, 3, .1)])]


def oracle(rows, chosen):
    # No calls to the analytical formulas. Test every labeling and every roster.
    traces, mass = [], []
    for ys in product(range(2), repeat=len(rows)):
        values = []
        for i, (t, y) in enumerate(zip(rows, ys, strict=True)):
            x = t.dual if i in chosen else t.p
            values.append(max(0., (x-y)**2-min((t.p-y)**2, (t.q-y)**2)-.008))
        traces.append(sum(v > 1e-12 for v in values))
        mass.append(fsum(values))
    return max(traces), max(mass)


class Geometry(unittest.TestCase):
    def test_all_label_conflicts_and_bisection(self):
        points = [.005, .01, .05, .17, .35, .49, .5, .51, .75, .96, .99, .995]
        rows = [make(p, q) for p, q in product(points, repeat=2)]
        self.assertEqual(s.verify_geometry(rows)["alternative_points"], 2*len(rows))
        for row in rows:
            self.assertLessEqual(row.cap, row.hard_cap+1e-12)
            self.assertTrue(min(row.p, row.q)-1e-12 <= row.m <= max(row.p, row.q)+1e-12)
            self.assertAlmostEqual(row.cap, make(1-row.p, 1-row.q).cap, places=12)
            self.assertAlmostEqual(row.cap, make(row.q, row.p).cap, places=12)

    def test_equalizer_exhaustive(self):
        for row in panel():
            for j in range(5, 996):
                x = j/1000
                reg = [max((x-y)**2-(v-y)**2 for v in (row.p, row.q)) for y in (0, 1)]
                self.assertGreaterEqual(max(reg)+1e-12, row.cap)
                if max((x-y)**2-(row.p-y)**2 for y in (0, 1)) <= .008:
                    self.assertGreaterEqual(max(reg)+1e-12, row.hard_cap)
                    if row.impossible:
                        self.assertEqual(reg[1] > .008, row.q > row.p)
                        self.assertEqual(reg[0] > .008, row.q < row.p)

    def test_equality_boundary(self):
        # Symmetric anchors make the protection intervals just touch at .5.
        m = .5
        p = (m*m-b.B)**.5
        q = 1-p
        self.assertAlmostEqual(b.solve(p, q)[2], m)
        self.assertAlmostEqual(b.solve(p, q)[3], m)
        self.assertAlmostEqual(b.worst(p, q, m), b.B)
        self.assertTrue(make(p, q+.000001).impossible)
        self.assertFalse(make(p, q-.000001).impossible)

    def test_identical_and_out_of_range(self):
        self.assertEqual(make(.8, .8).cap, 0.)
        self.assertEqual(make(.8, .8).probability(), 0.)
        for z in (.004, .996, float("nan")):
            with self.assertRaises(ValueError):
                b.solve(z, .5)
        with self.assertRaises(ValueError):
            b.case(1, 0, .2, .8, .5, .5)
        with self.assertRaises(ValueError):
            b.case(1, 0, .45, .45, .7, .5)

    def test_probability_and_severity_are_distinct(self):
        for r in (0., .2, .4, .5, .6, .8, 1.):
            t = make(.1, .8, r=r)
            choices = t.options()
            def evaluate(x):
                loss = [max(0., (x-y)**2-min((.1-y)**2, (.8-y)**2)-.008)
                        for y in (0, 1)]
                return ((1-r)*(loss[0] > 1e-12)+r*(loss[1] > 1e-12),
                        (1-r)*loss[0]+r*loss[1])
            count = evaluate(choices["cal_count"])[0]
            severity = evaluate(choices["cal_excess"])[1]
            self.assertAlmostEqual(count, min(r, 1-r))
            for j in range(5, 996):
                a, c = evaluate(j/1000)
                self.assertGreaterEqual(a+1e-12, count)
                self.assertGreaterEqual(c+1e-12, severity)
        self.assertNotEqual(choices["cal_count"], t.m)
        t = make(.1, .8, r=.4)
        self.assertNotEqual(t.options()["cal_count"], t.options()["cal_excess"])

    def test_calibration_and_blank_bin(self):
        reg = b.calibrate([(.54, .75, 0), (.5, .9, 1), (.5, .25, 0)])
        self.assertEqual(b.posterior(reg, .32, .7), .32)
        self.assertAlmostEqual(b.posterior(reg, .52, .75), (1+.52*20)/22)
        with self.assertRaises(ValueError):
            b.calibrate([(.7, .3, None)])

    def test_leakage_and_support(self):
        table = {k: dict(center=0., scale=1., logit=[.1, 1.], joint=[.1, 1., .4],
                         weights=[.1, .5]) for k in ("logit", "joint", "dual")}
        cal = [[1, "s", "cal", .4, 1], [1, "v", "cal", .5, 0]]
        frame = [[2, "k", "test", .8], [3, "n", "test", -.8]]
        x = s.cases(cal, frame, table, 96)
        self.assertEqual(x, s.cases(cal, frame, table, 96))
        for bad in (frame+[frame[0]+[1]], [[1, "n", "test", .3]],
                    [[2, "s", "test", .7]], [[3, "o", "test", None]]):
            with self.assertRaises(ValueError):
                s.cases(cal, bad, table, 96)


class Assignment(unittest.TestCase):
    def test_all_subset_all_outcome_fallback(self):
        rows = panel()
        self.assertEqual(Counter(map(f.kind, rows)), Counter(S=2, J=2, C=2))
        for k in range(7):
            experiments = {frozenset(ix): oracle(rows, ix) for ix in combinations(range(6), k)}
            opt = min(experiments.values())
            self.assertEqual(opt[0], f.lower(rows, k))
            self.assertEqual(experiments[f.select(rows, k, "repair")], opt)
            self.assertEqual(experiments[f.select(rows, k, "severity_only")][1],
                             min(v[1] for v in experiments.values()))
            both = f.select(rows, k, "both")
            self.assertEqual(experiments[both][0], opt[0])
            self.assertEqual(sum(rows[i].impossible for i in both), max(k-4, 0))

    def test_school_and_global_rosters(self):
        rows = panel()
        for k in range(7):
            ids = list(combinations(range(6), k))
            for mode, field in (("minimax", "cap"), ("protected", "hard_cap")):
                picked = b.choose(rows, k, mode)
                def profile(ix):
                    return sorted(getattr(rows[i], field) for i in ix)
                self.assertTrue(all(a <= z for ix in ids
                                    for a, z in zip(profile(picked), profile(ix), strict=True)))
            groups, target = b.school_quota(rows, k)
            self.assertEqual(sum(target.values()), k)
            for v in target:
                self.assertLess(abs(target[v]-len(groups[v])*k/len(rows)), 1)
            allowed = [ix for ix in ids if all(sum(rows[i].site == m for i in ix) == t
                                              for m, t in target.items())]
            choices = {frozenset(ix): oracle(rows, ix) for ix in allowed}
            self.assertEqual(choices[f.select(rows, k, "by_school_repair")], min(choices.values()))
            self.assertEqual(min(choices.values())[0], f.lower(rows, k, True))
            self.assertIn(b.choose(rows, k, "by_school"), choices)

    def test_same_dose_exact_coin(self):
        rows = panel()
        labels = [0, 1, 1, 0, 1, 0]
        modes = s.matched(rows, labels)["overall"]
        self.assertAlmostEqual(modes["fair_sign"]["charged_gap_p"], (.001**2+.00003)/2)
        self.assertAlmostEqual(modes["fair_sign"]["harmed_p"], 1.5)
        self.assertEqual(modes["hold"]["harmed_p"], 0)
        self.assertEqual(modes["toward_q"]["harmed_p"]+modes["away_q"]["harmed_p"], 3)
        with self.assertRaises(ValueError):
            b.direction_roster([make(.005, .005)]*6)

    def test_refusal_vs_personal_fallback(self):
        rows = panel()
        y = [0, 1, 1, 0, 0, 0]
        scores = s._context(rows, y)
        stats = s.panel_slice(rows, scores, 2, "minimax")
        self.assertEqual(stats["selected_breaches"], 0)
        self.assertGreater(stats["fallback_breaches"], 0)
        self.assertAlmostEqual(stats["reject25_charged"]-stats["reject18_charged"], .07*4/6)
        self.assertAlmostEqual(stats["reject18_charged"]+4/6*(stats["reject_break_even"]-.18),
                               fsum((a.p-z)**2 for a, z in zip(rows, y, strict=True))/6)
        all_ = s.panel_slice(rows, scores, 6, "minimax")
        self.assertIsNone(all_["reject_break_even"])
        self.assertAlmostEqual(all_["reject25_charged"], all_["fallback_charged"])

    def test_negative_control_identical_anchors(self):
        rows = [make(.5, .5, i, i//3) for i in range(20)]
        labels = [i % 2 for i in range(20)]
        for name in ("both", "repair", "severity_only"):
            result = f.assess(rows, labels, 10, name)
            self.assertEqual(result["exposed"], 0)
            self.assertEqual(result["moved"], 0)
            self.assertAlmostEqual(result["charged_gap_p"], .000015)

    def test_failure_paths(self):
        for k in (-1, True, 10):
            with self.assertRaises(ValueError):
                b.choose(panel(), k, "random")
            with self.assertRaises(ValueError):
                f.select(panel(), k, "both")
        with self.assertRaises(ValueError):
            f.select(panel(), 3, "unregistered")
        with self.assertRaises(ValueError):
            s.full(panel(), [1, 0])
        with self.assertRaises(ValueError):
            s.panel_slice(panel(), [], 3, "random")

    def test_published_totals_and_no_ids(self):
        path = Path(s.__file__).with_name("results.json")
        result = json.loads(path.read_bytes())
        self.assertEqual((result["status"], result["release"]), ("PARTIAL", "BLOCKED"))
        for panel, n, c, deaths in (("tutorial", 1752, 855, 436), ("alevchem", 931, 0, 0)):
            view = result["panels"][panel]
            self.assertEqual(view["n"], n)
            self.assertEqual(view["geometry"]["label_witnesses"], n*6)
            self.assertEqual(view["fallback"]["groups"]["C"], c)
            self.assertEqual(view["full"]["dual"]["breach_q"], deaths)
            self.assertEqual(view["full"]["minimax_all"]["breach_either"], c)
            self.assertEqual(s.publish({panel: json.loads(json.dumps(view))}), {panel: view})
            for v in view["fallback"]["curves"].values():
                self.assertEqual(v["variants"]["repair"]["exposed"], c)
        self.assertIsNone(result["panels"]["alevchem"]["full"]["personal"]["mean_excess"])
        self.assertFalse(any(('"' + word + '"') in path.read_text()
                             for word in ("x", "y", "school", "student", "predictions", "coefficients")))
