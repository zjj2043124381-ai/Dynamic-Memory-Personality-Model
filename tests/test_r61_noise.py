"""R61 synthetic memory probes. No private inputs."""
import unittest

from research.round61 import noise


class NoiseTests(unittest.TestCase):
    def test_balanced_denominators_and_irrelevant_control(self):
        a = noise.report(n=16, background=64)
        b = noise.report(n=16, background=4096)
        self.assertEqual(a["panels"], b["panels"])
        for case, results in b["panels"].items():
            for name, v in results.items():
                # Source-only ranking backfills its empty third seat with a
                # foreign record when no current source C is available.
                backfilled = case == "no_current" and name == "distinct"
                self.assertEqual(v["changed"], 16 if backfilled else 0)
                self.assertEqual(v["vote_changed"], 0)
                self.assertEqual(v["correct"]+v["wrong"]+v["abstained"], 16)
                self.assertLessEqual(v["invalid"], v["filled"])
                self.assertLessEqual(v["filled"], 48)
            self.assertIsNone(results["abstain"]["accuracy"])
            self.assertEqual(results["abstain"]["coverage"], 0)
        self.assertEqual((a["status"], a["release"]), ("PARTIAL", "BLOCKED"))

    def test_same_source_repetition_can_flip_a_fixed_vote(self):
        good = [noise.Item("A", 0, 2, 1, 8), noise.Item("B", 0, 2, 1, 7)]
        bad = noise.Item("C", 0, 2, 0, 9)
        stream = good + [bad]
        self.assertEqual(noise.vote(noise.retrieve(stream, "similarity")), 1)
        for copies in (2, 2000):
            pool = stream+[bad]*copies
            self.assertEqual(noise.vote(noise.retrieve(pool, "similarity")), 0)
            for rule in ("distinct", "exact", "verified"):
                self.assertEqual(noise.retrieve(pool, rule), noise.retrieve(stream, rule))

    def test_quarantine_not_last_writer_wins(self):
        a = noise.Item("A", 0, 2, 1, 100)
        conflict = a._replace(value=0)
        for items in ([a, conflict, a], [conflict, a, a]):
            for rule in ("exact", "verified"):
                self.assertEqual(noise.retrieve(items, rule), ())

    def test_impersonation_requires_independent_evidence(self):
        # Same claimed identity, context and revision. A forced binary guess
        # would be wrong in one of two observationally identical worlds.
        a = noise.Item("A", 0, 2, 1, 7)
        b = a._replace(value=0, verified=False)
        left = [a, b]
        right = [a._replace(verified=False), b._replace(verified=True)]
        self.assertEqual(noise.retrieve(left, "exact"), noise.retrieve(right, "exact"))
        self.assertNotEqual(noise.retrieve(left, "verified"), noise.retrieve(right, "verified"))
        results = noise.report(n=8, background=5)["panels"]
        self.assertEqual(results["impersonation"]["verified"]["correct"], 8)
        self.assertEqual(results["impersonation"]["exact"]["abstained"], 8)
        self.assertEqual(results["no_current"]["verified"]["filled"], 0)
        self.assertEqual(results["no_current"]["exact"]["wrong"], 8)
        self.assertEqual(results["conflict"]["verified"]["abstained"], 8)

    def test_high_similarity_foreign_source_changes_plain_rank(self):
        plain = [noise.Item(s, 0, 2, 1, i) for i, s in enumerate("ABC")]
        other = [noise.Item("other", 0, 2, 0, 9)]*2
        self.assertEqual(noise.vote(noise.retrieve(plain+other, "similarity")), 0)
        self.assertEqual(noise.vote(noise.retrieve(plain+other, "exact")), 1)
        with self.assertRaises(ValueError):
            noise.retrieve(plain, "unknown")
        with self.assertRaises(ValueError):
            noise.report(n=0)
