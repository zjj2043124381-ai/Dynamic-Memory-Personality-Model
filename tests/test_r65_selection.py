"""Synthetic checks for post-selection decomposition and partial identification."""
from itertools import combinations
from math import log
from statistics import fmean
from unittest import TestCase
from unittest.mock import patch

from research.round65 import selection as s


def synthetic():
    # First three pupils receive a first move. All incur debt. The first
    # leaves the eligible pool at 3, the second is selected at 5 and the
    # third never has a fifth observation. Others are outside the roster.
    model = dict(first={"1": [100, 50., 30]}, returns={"1": [100, 50., 30]},
                 base=[[0., log(.2/.8)], [0.]*9], mean=[.5]*2, frozen=False)
    rows = []
    for i in range(12):
        path = [[0, 1], [0, 0], [int(i != 0), 0], [0, 1],
                [0, 0], [0, 0], [0, 1]]
        rows.append([i%4, i, "test", [], path[:2] if i == 2 else path])
    return dict(items=[[0, 0, 0, 0], [0, 1, 1, 1]], rows=rows), model


def probe(school, item, gain):
    return s.Probe(school, item, gain, gain > 0, True)


class SelectionTests(TestCase):
    def test_nested_risk_set_and_missing_response(self):
        data, model = synthetic()
        group, denom, later = s._collect(data, model)
        self.assertEqual([len(group[k]) for k in s.STAGES], [11, 2, 2, 1, 1])
        self.assertEqual(len(group["no_third_slot"]), 2)
        self.assertEqual(len(group["removed_at_three"]), 1)
        self.assertEqual([denom[k] for k in s.STAGES[:-1]], [12, 3, 3, 2])
        report = s._describe(group, denom, later)
        self.assertEqual(report["stages"]["pending"]["missing"], 1)
        self.assertAlmostEqual(report["later"]["now"], .0004197975)
        self.assertAlmostEqual(report["later"]["deferred"], -.0004802025)
        self.assertEqual(report["lottery"]["full_gate"]["replaceable_without_overlap"], 0)

    def test_selection_before_current_or_later_feedback(self):
        data, model = synthetic()
        first, _, a = s._collect(data, model)
        data["rows"][1][4][4][1] = 1
        data["rows"][1][4][6][1] = 0
        second, _, b = s._collect(data, model)
        for k in first:
            self.assertEqual([(r.item, r.school) for r in first[k]],
                             [(r.item, r.school) for r in second[k]])
        self.assertAlmostEqual(a[0][0]-b[0][0], .0009)
        self.assertAlmostEqual(b[0][1]-a[0][1], .0009)

    def test_exact_uniform_without_replacement_and_identical_policy(self):
        pool = [probe(1, 1, .0002), probe(1, 1, -.0001),
                probe(2, 1, -.0003), probe(2, 2, .0004)]
        chosen = [pool[0], pool[1], pool[3]]
        result = s._lottery(chosen, pool)
        brute = fmean(fmean(x.gain for x in (*pair, pool[3]))
                      for pair in combinations(pool[:3], 2))
        self.assertAlmostEqual(result["uniform_gain"], brute)
        self.assertEqual(result["alternative_support"], 2)
        self.assertEqual(result["replaceable_without_overlap"], 1)
        self.assertEqual(s._lottery(chosen, pool, school=True)["alternative_support"], 0)
        self.assertAlmostEqual(s._lottery(chosen, chosen)["selected_minus_uniform"], 0.)
        with self.assertRaises(ValueError):
            s._lottery(pool, chosen)

    def test_no_common_items_and_minimum_supported_mass(self):
        a = [probe(1, 1, .0002), probe(1, 1, .0001), probe(1, 2, .0003)]
        b = [probe(2, 1, -.0002), probe(2, 3, .0001)]
        merged = s._common([a, b])
        self.assertEqual(merged["items"], 1)
        self.assertEqual(merged["matched_per_group"], 1)
        self.assertEqual(merged["outside_shared_items"], [1, 1])
        self.assertEqual(merged["unmatched_after_balancing"], [2, 1])
        self.assertAlmostEqual(merged["gains"][0], .00015)
        self.assertIsNone(s._common([a, b[1:]])["gains"])

    def test_uncoupled_and_missing_outcome_bounds(self):
        for p in (.01, .5, .99):
            for y in (0, 1):
                benefit = s._gain(p, y)
                self.assertAlmostEqual(benefit, (p-y)**2-(p-s.MOVE-y)**2-s.FEE)
                lo, hi = s._uncoupled(p, y)
                self.assertLessEqual(lo-1e-12, benefit)
                self.assertGreaterEqual(hi+1e-12, benefit)
        self.assertAlmostEqual(s.LOW, s._gain(.01, 1))
        self.assertAlmostEqual(s.HIGH, s._gain(.99, 0))
        self.assertEqual(s._stats([], 1)["forced_attempt_bounds"], [s.LOW, s.HIGH])
        with self.assertRaises(ValueError):
            s._gain(.3, None)

    def test_cluster_deletion_and_no_replication_claim(self):
        p = [probe(1, 2, .0005), probe(1, 2, .0005), probe(2, 3, -.0001)]
        self.assertIsNone(s._cluster(p[:2])["interval95"])
        result = s._cluster(p)
        lo, hi = result["interval95"]
        self.assertLess(lo, .0003)
        self.assertGreater(hi, .0003)
        self.assertAlmostEqual(result["deletion_range"][0], -.0001)
        self.assertAlmostEqual(result["deletion_range"][1], .0005)

    def test_oracle_ceiling_and_flip_count(self):
        out = s._future([(-.0004, .0002), (-.0001, None), (.0001, None)])
        self.assertEqual(out["label_flips_to_reverse"], 1)
        self.assertEqual(out["deferred_moves"], 1)
        self.assertIsNone(out["now_minus_wait_on_both"])
        self.assertAlmostEqual(out["oracle"], .0001)
        self.assertGreater(out["oracle"], max(out["now"], out["deferred"]))

    def test_lock_and_duplicate_identity_rejected(self):
        with patch("pathlib.Path.read_bytes", return_value=b"wrong") as mock:
            with self.assertRaises(ValueError):
                s.report("forbidden")
            mock.assert_called_once()
        data, model = synthetic()
        data["rows"].append(data["rows"][0])
        with self.assertRaises(ValueError):
            s._collect(data, model)
