"""R61 synthetic lookup equivalence and adversarial rank controls."""
import json
from random import Random
import unittest

from research.round61 import collision, noise


class CollisionTests(unittest.TestCase):
    def test_independent_index_matches_every_original_case(self):
        rng = Random(11)
        for trial in range(24):
            for rows in noise.fixture(rng, trial % 2, 9).values():
                rng.shuffle(rows)
                expected = noise.retrieve(rows, "exact")
                table, count = collision.build(iter(rows))
                self.assertEqual(count, len(rows))
                self.assertEqual(collision.lookup(table)[0], expected)

    def test_tied_scores_follow_first_seen_source(self):
        a = noise.Item("A", 0, 2, 1, 9)
        b = a._replace(source="B")
        rows = [b._replace(similarity=2), a, b]
        self.assertEqual(collision.lookup(collision.build(rows)[0]), ((b, a), 3))

    def test_truncating_can_hide_current_conflict(self):
        rows = [noise.Item("B", 0, 2, 1, 9), noise.Item("C", 0, 2, 0, 8),
                noise.Item("A", 0, 2, 0, 7), noise.Item("A", 0, 2, 1, 1)]
        result = collision.compare(rows)
        self.assertEqual(noise.vote(result["truncate_first"][0]), 0)
        self.assertIsNone(noise.vote(result["filter_first"][0]))
        self.assertEqual(result["filter_first"][0], result["indexed"][0])

    def test_high_similarity_blocks_useful_votes_at_fixed_slots(self):
        good = [noise.Item(k, 0, 2, int(k != "C"), 10) for k in noise.SOURCES]
        bad = [noise.Item("other", 2, 1, 0, 100)]*4096
        result = collision.compare(good+bad)
        self.assertEqual(noise.vote(result["similarity"][0]), 0)
        self.assertEqual(result["truncate_first"], ((), 0, 4102))
        self.assertEqual(result["filter_first"], (tuple(good), 0, 4099))
        self.assertEqual(result["indexed"], (tuple(good), 4099, 3))

    def test_aggregate_counts_and_replay(self):
        a = collision.report(12, (0, 32, 256))
        self.assertEqual(a, json.loads(json.dumps(collision.report(12, (0, 32, 256)),
                                                  allow_nan=False)))
        for case, panel in a["panels"].items():
            for scenes in panel.values():
                for k, rules in scenes.items():
                    for item in rules.values():
                        self.assertEqual(item["correct"]+item["wrong"]+item["abstained"], 12)
                        self.assertLessEqual(item["filled"], 36)
                    self.assertEqual(rules["indexed"]["different_from_exact"], 0)
                    self.assertEqual(rules["indexed"]["read_rows_per_query"],
                                     3 if case == "clean" else 4)
                    self.assertEqual(rules["indexed"]["build_rows_per_store"],
                                     int(k)+rules["indexed"]["read_rows_per_query"])
        clean = a["panels"]["clean"]
        self.assertEqual(clean["low"]["256"]["truncate_first"]["correct"], 12)
        self.assertLess(clean["overlap"]["256"]["truncate_first"]["coverage"], 1)
        for n, sizes in ((0, [1]), (2, []), (1, [1, 1]), (1, [-1])):
            with self.assertRaises(ValueError):
                collision.report(n, sizes)
