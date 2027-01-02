"""Nothing in this test module needs external student data."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from itertools import combinations
from statistics import fmean

from dmpm.activation_cost import encode
from research.round102 import model as m, replay, run, source, study


def cohort(split):
    rows = []
    for i in range(36):
        k = 10 if split == "cal" else 1
        rows.append([k+i%4, k+i%6, split+str(i), split, float((i*7)%11), int(i%7 >= 3)])
    return rows


class Fife(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = cohort("fit")+cohort("cal")
        cls.rows = cohort("test")
        cls.table = m.fit(cls.dev)

    def test_exclusion_and_overlap(self):
        a = [[1, 2, "a", "test", 1.], [1, 2, "b", "test", 2.],
             [2, 2, "c", "test", 3.], [1, 3, "d", "test", -1.],
             [2, 3, "e", "test", 4.], [1, 2, "f", "cal", -4.]]
        target = m.features(a, 0, 1)[0]
        self.assertEqual(target, (1, 3/13, -1/13, 2/13, 5/14, 1/14, 1))
        a[0][-1] = -4.
        self.assertEqual(m.features(a, 0, 1)[0][1:], target[1:])

    def test_singleton(self):
        f = [[1, 2, "a", "test", 9.]]
        self.assertEqual(m.features(f, 0, 1), [(4, 0, 0, 0, 0, 0, 0)])
        for k in m.GATED:
            self.assertEqual(m.serve(f, self.table[k], k)[1], [k == "unlimited"])

    def test_fixed_point_rounding(self):
        self.assertEqual(m._scaled(2.5e-9, 0., 1.), 2)
        self.assertEqual(m._scaled(-3.5e-9, 0., 1.), -4)

    def test_partitions(self):
        src = [(i, i, 1) for i in range(1, 20)]
        labels = source.plan(src)
        self.assertEqual([labels.count(k) for k in ("fit", "cal", "test")], [8, 3, 8])
        first = labels.index("fit")+1
        last = labels.index("test")+1
        both = src+[(first, last, 17), (last, first, 18)]
        new = source.plan(both)
        self.assertEqual((new[first-1], new[-2], new[-1]), ("drop", "drop", "test"))

    def test_bad_stage(self):
        for payload in (self.dev[:36], self.dev+self.dev[:1],
                        self.dev+[[22, 1, "new", "cal", 1., 1]],
                        self.dev+[[1, 22, "new", "cal", 1., 1]],
                        self.dev+[[1, 22, "new", "fit", 1., .5]],
                        self.dev+[[1, 22, "new", "fit", math.nan, 1]]):
            with self.assertRaises(ValueError):
                m.fit(payload)
        with self.assertRaises(ValueError):
            source.build("unused", "unused", "test")
        with self.assertRaises(ValueError):
            source._obscure(b"", [])

    def test_all_individual_payloads_match(self):
        for arm in m.ARMS:
            self.assertEqual(encode(m.fit(self.dev, arm)), encode(m.subset(self.table, arm)))

    def test_calibration_targets_not_in_direct_heads(self):
        flip = [r[:5]+[1-r[-1]] if r[3] == "cal" else r for r in self.dev]
        other = m.fit(flip)
        for arm in m.DIRECT:
            self.assertEqual(self.table[arm], other[arm])

    def test_endpoint_oracle(self):
        for p in (.005, .1, .45, .5, .905, .995):
            for q in (.005, .124, .465, .5, .51, .99):
                for w in (0., .3, 1.):
                    action, fix, reduction, conflict = m.proposal(p, q, w)
                    self.assertTrue(.005 <= action <= .995)
                    for y in (0, 1):
                        self.assertLessEqual((action-y)**2-(p-y)**2+m.PRICE, m.CAP+1e-12)
                    lo, hi = replay._envelope(p, q, m.PRICE)
                    self.assertEqual(conflict, lo > hi)
                    if not conflict:
                        self.assertLessEqual(max(m.risks(p, q, action, m.PRICE)), 1e-12)
                    _, x, f, d = replay._project(p, q, w)
                    self.assertEqual(f, fix)
                    self.assertAlmostEqual(x, action, places=13)
                    self.assertAlmostEqual(d, reduction, places=13)

    def test_fee_can_change_feasibility(self):
        z = .007985
        half = .5-math.sqrt(.25-z)
        self.assertLessEqual(m.interval(.5+half)[0], m.interval(.5-half)[1])
        self.assertTrue(m.proposal(.5-half, .5+half, .5)[3])

    def test_repair_prioritizes_count(self):
        frames = [[1, 1, "a"], [1, 1, "b"], [2, 3, "c"]]
        jobs = [(0., False, .02, True), (0., True, .001, False), (0., True, .1, False)]
        self.assertEqual(m.select(frames, jobs, "repair"), [False, True, False])
        self.assertEqual(m.select(frames, jobs, "severity"), [True, False, False])
        self.assertEqual(m.select(frames, jobs, "lottery"), [True, False, False])

    def test_independent_and_fees(self):
        raw = {k: m.losses(self.rows, v, k) for k, v in self.table.items()}
        charged, audit = study.diagnostic(self.rows, self.table, raw)
        self.assertEqual(audit["independent"]["comparisons"], 36*13)
        self.assertTrue(audit["overlap"]["suppressed"])
        self.assertEqual(audit["allocation"]["repair"]["allocated"], 16)
        for k in m.ARMS:
            count = 36 if k == "unlimited" else 16 if k in m.GATED else 0
            self.assertAlmostEqual(sum(charged[k])-sum(raw[k]), m.PRICE*count, places=13)

    def test_unequal_exposure(self):
        frame = [[1], [1], [1], [1], [1], [2]]
        scores = {"logit": [0., .1, .2, .3, .4, .5], "unlimited": [.2]*6, "repair": [.4]*6}
        actual = study.uniform(scores, {1: 5, 2: 1}, frame)
        trials = [fmean(.2 if i in pair else x for i, x in enumerate(scores["logit"]))
                  for pair in combinations(range(5), 2)]
        self.assertAlmostEqual(actual["mean"], fmean(trials))
        self.assertAlmostEqual(actual["repair_minus_expected"], .4-fmean(trials))

    def test_exposure_not_averaged_predictions(self):
        scores = {"logit": [0., 0.], "unlimited": [1., 1.], "repair": [1., 0.]}
        self.assertEqual(study.uniform(scores, {1: 2}, [[1], [1]])["mean"], .5)

    def test_broken_worker_is_rejected(self):
        raw = {k: m.losses(self.rows, v, k) for k, v in self.table.items()}
        raw["repair"][0] += .00001
        with self.assertRaisesRegex(ValueError, "worker"):
            study.diagnostic(self.rows, self.table, raw)

    def test_replay_rejects_changed_roster(self):
        pred = {k: m.predict(self.rows, v, k) for k, v in self.table.items()}
        f = [r[:5] for r in self.rows]
        overlap = [x[-1] for x in m.features(f, 0., 1.)]
        pred["repair"][1][0] = not pred["repair"][1][0]
        with self.assertRaisesRegex(ValueError, "roster"):
            replay.compare(f, self.table, pred, overlap)

    def test_duplicate_receipt(self):
        with TemporaryDirectory() as t:
            (Path(t)/"budget.json").write_bytes(b"retained")
            with self.assertRaises(FileExistsError):
                run.run("absent", t, t)
            self.assertEqual((Path(t)/"budget.json").read_bytes(), b"retained")
