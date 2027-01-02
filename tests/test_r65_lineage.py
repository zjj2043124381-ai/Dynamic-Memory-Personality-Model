"""Synthetic controls for write amplification, replacement and withdrawal."""
import json
from fractions import Fraction as F
from unittest import TestCase

from research.round65 import lineage as l


class LineageTests(TestCase):
    def test_echo_versus_removing_the_error(self):
        p = l.propagation()
        self.assertEqual(p["copies"], [1, 2, 4, 8, 16])
        self.assertAlmostEqual(p["summed_after_copies"], 17209/8100)
        self.assertAlmostEqual(p["deduplicated_after_copies"], 4/9)
        self.assertGreater(p["deduplicated_after_copies"], p["no_write"])
        self.assertEqual(l.propagation(0)["summed_after_copies"], 0.)
        for invalid in (-1, True, .25, 31):
            with self.assertRaises(ValueError):
                l.propagation(invalid)

    def test_posterior_scored_by_both_possible_bits(self):
        r = l.propagation()["five_copies"]
        f = F(1024, 1025)
        loss = (4*(1-f)**2+f**2)/5
        self.assertAlmostEqual(r["naive_posterior"], float(f))
        self.assertAlmostEqual(r["expected_brier"]+r["extra_brier"], float(loss))

    def test_version_floor_blocks_late_duplicate(self):
        v = l.versions()
        self.assertEqual(v["arrival"], [1, 0, 1, None, 0, 1])
        self.assertEqual(v["guarded"], [1, 0, 0, None, None, None])
        self.assertEqual(v["floor"], 4)
        for first in (None, 1):
            events = [(1, first), (1, None), (1, 0), (2, 1)]
            self.assertEqual(l.versions(events)["guarded"][-3:], [None, None, 1])
        for bad in ([(1, 0), (1, 1)], [(0, 0)], [(2, 3)], [(1, False)]):
            with self.assertRaises(ValueError):
                l.versions(bad)

    def test_all_distinct_arrival_orders(self):
        report = l.report()
        self.assertEqual(report["orderings"], 180)
        # A pure last-write-wins reader ends withdrawn exactly 1/6 of the time.
        self.assertEqual(report["resurrections"], {"arrival": 150, "guarded": 0})
        json.dumps(report, allow_nan=False)

    def test_diamond_avoids_double_counting_and_traverses_cycle_once(self):
        nodes, edges = l.closure("A")
        self.assertEqual(nodes, set("ASICD"))
        self.assertEqual(edges, 5)
        loop = dict(l.PARENTS, S=("A", "D"))
        self.assertEqual(l.closure("A", loop), (nodes, 6))
        self.assertEqual(l.closure("U"), ({"U"}, 0))

    def test_replay_without_persisted_floor_resurrects_the_old_source(self):
        r = l.withdrawal("purge_no_floor")
        self.assertEqual(r["at_revoke"]["retained"], 0)
        self.assertTrue(r["requested_A_readable"])
        self.assertEqual(r["after_replay"]["readable"], 5)
        safe = l.withdrawal("complete")
        self.assertFalse(safe["requested_A_readable"])
        self.assertEqual(safe["after_replay"]["retained"], 0)
        with self.assertRaises(ValueError):
            l.withdrawal("unknown")

    def test_content_and_source_have_different_failure_conditions(self):
        r = l.withdrawal("complete")
        self.assertTrue(r["independent_source_allowed"])
        self.assertTrue(r["independent_request"]["source_match"])
        fallback = r["equal_value_fallback"]
        self.assertTrue(fallback["value_match"])
        self.assertFalse(fallback["source_match"])
        self.assertFalse(fallback["reads_revoked_source"])
        # An old A-derived summary is different from a fresh U citation.
        denied = l._credit("A", 1, ("S", 1), l.closure("A")[0])
        self.assertTrue(denied["reads_revoked_source"])
        self.assertTrue(denied["value_match"])

    def test_read_guard_is_not_a_purge(self):
        for stage in ("at_revoke", "after_replay"):
            guard = l.withdrawal("read_guard")[stage]
            weak = l.withdrawal("root_only")[stage]
            self.assertEqual((guard["retained"], guard["readable"]), (4, 0))
            self.assertFalse(guard["reachable_via_agent"])
            self.assertTrue(weak["reachable_via_agent"])
            self.assertEqual(weak["readable"], 4)

    def test_noisy_check_threshold(self):
        a = l.ambiguity()
        self.assertAlmostEqual(a["verified_brier"], .8*.2**2+.2*.8**2)
        self.assertEqual(a["break_even_check_fee"], .09)
        self.assertGreater(a["verified_brier"]+.1, a["refusal_brier"])
