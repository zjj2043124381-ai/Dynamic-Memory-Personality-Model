"""R63 exploratory repair on development or independent toy fixtures only."""
from itertools import combinations, count
import json
import unittest
from unittest.mock import patch

from research.round63 import composite as c, index as m


class CompositeTests(unittest.TestCase):
    def test_cover_proof_for_all_masks_and_match_patterns(self):
        for size in (3, 4, 5):
            for observed in combinations(range(5), size):
                heads = c._heads(observed, True)
                for hits in range(3, size+1):
                    if 4*hits < 3*size:
                        continue
                    for agree in combinations(observed, hits):
                        self.assertTrue(any(set(t).issubset(agree) for t in heads))

    def test_not_a_top_candidate_guarantee_on_overflow(self):
        cache = c.Index("limited")
        tags = (1, 2, 3, 4, 5)
        cache.write(m.Event(1, 1, tags, 0))
        cache.write(m.Event(2, 1, tags, 1))
        result = cache.lookup(tags)
        self.assertTrue(result[2])
        self.assertEqual(result[1] + result[0][6], 8)
        self.assertIsNone(cache.decide(result))
        for i in range(3, 10):
            cache.write(m.Event(i, 1, tags[:3]+(8, 9), 1))
        crowded = cache.lookup(tags)
        self.assertNotIn(1, crowded[0][5])
        self.assertIsNone(cache.decide(crowded))

    def test_sparse_and_scan_are_unchanged(self):
        plan = c.fixture(63031, 64)
        for name in ("scan", "sparse"):
            _, choices, actions = m._execute(name, plan)
            _, found, bits, _ = c._run(plan, name)
            # Exhaustive scan counts all rows scored, no postings visited.
            for (row, _, _), original in zip(found, choices, strict=True):
                self.assertEqual(row[:6], original[:6])
                self.assertEqual(row[6], original[6] if name == "sparse" else 0)
            self.assertEqual(bits, actions[1])

    def test_reversing_internal_id_does_not_change_use(self):
        plan = c.fixture(63032, 32)
        def invert(items):
            return [e._replace(key=6999-e.key) for e in items]
        flipped = m.Plan(*map(invert, plan[:3]), plan.queries, [])
        for name in c.METHODS:
            _, initial, a, _ = c._run(plan, name)
            _, reverse, b, _ = c._run(flipped, name)
            self.assertEqual(a, b)
            for v, x, y in zip(a, initial, reverse, strict=True):
                if v is not None:
                    self.assertEqual(x[0][0], 6999-y[0][0])

    def test_known_failure_misbound_alias(self):
        for name in ("scan", "triples", "limited"):
            idx = c.Index(name)
            idx.write(m.Event(1, 1, (1, 2, 3, 4, 5), 0))
            idx.write(m.Event(2, 1, (1, 2, 3, 4, 6), 1))
            self.assertEqual(idx.decide(idx.lookup((1, 2, 3, 4, 38))), 1)

    def test_ttl_and_revocation_disallow_late_read(self):
        for name in c.METHODS:
            idx = c.Index(name)
            row = m.Event(9, 1, (2, 3, 4, 5, 6), 1)
            idx.write(row)
            original = idx.lookup(row.tags)
            idx.write(row._replace(revision=2, active=False))
            idx.write(row)
            self.assertIsNone(idx.decide(original))
            self.assertIsNone(idx.decide(idx.lookup(row.tags)))
            idx.write(row._replace(revision=3, bit=None))
            idx.write(row)
            self.assertNotIn(row.key, idx.lookup(row.tags)[0][5])
            self.assertNotIn(row.key, idx.bits)

    def test_finite_cost_and_full_denominator(self):
        x = c._report((63031,), (0, 32))
        self.assertEqual(json.loads(json.dumps(x)), x)
        for row in x["rows"]:
            self.assertEqual((row["questions"], row["needed"]), (208, 96))
            self.assertEqual(row["uses"], row["hits"]+row["misuse"])
            self.assertEqual(row["denied_payload"], 0)
            self.assertEqual(row["id_tie_accept"], 0)
            self.assertEqual(row["brier16"], 4*row["refused"]+row["uses"]+8*row["wrong_outcome"])
            if row["method"] == "limited":
                self.assertLessEqual(row["max_head_plus_entries"], 8)
                self.assertLessEqual(row["scored"], row["entries"])
                self.assertEqual(row["disagreement"], 0)

    def test_mock_billing(self):
        with patch("research.round63.index_cost.perf_counter_ns", count().__next__), \
             patch("research.round63.index_cost.process_time_ns", lambda: 0):
            bill = c._measure(63031, (0,))
        self.assertTrue(c._verify(json.loads(json.dumps(bill)), 63031, (0,)))
        bill["rows"][3]["ns"]["withdraw"] = [0, -1]
        bill["receipt"] = c._digest({k: v for k, v in bill.items() if k != "receipt"})
        with self.assertRaises(ValueError):
            c._verify(bill, 63031, (0,))
