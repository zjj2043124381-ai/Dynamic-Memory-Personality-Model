import json
import unittest

from six_rounds import exp08


Event = exp08.Event
REPLAYS = (exp08.incremental, exp08.reconstruct)


class LedgerTests(unittest.TestCase):
    def test_digest_and_scope(self):
        report = json.loads(json.dumps(exp08.run(), allow_nan=False))
        self.assertEqual(report["status"], "PARTIAL")
        self.assertEqual(report["runtime"], "Python only")
        self.assertEqual(report["rust_compile"], "BLOCKED")
        expected = "ae92eaac1e48981d74a0dd160d3698c4fb2449eab3dedd66da82f8ceae624b98"
        self.assertEqual(report["incremental_sha256"], expected)
        self.assertEqual(report["reconstructed_sha256"], expected)
        self.assertTrue(all(report["checks"].values()))
        self.assertEqual((report["residue"], report["no_withdrawal_residue"]), (0, 4))

    def test_exact_units_and_cancellation(self):
        rows = [Event(0, 0, None, "9007199254740992.00000001"),
                Event(1, 1, None, "-9007199254740992.00000000")]
        for replay in REPLAYS:
            self.assertEqual(replay(rows)[-1][-1], 1)
            with self.assertRaises(ValueError):
                replay([Event(0, 0, None, "0.000000001")])

    def test_capacity_counts_all_records(self):
        facts = [Event(i, i, None, "1.00000000") for i in range(32)]
        for replay in REPLAYS:
            self.assertEqual(replay([]), [])
            self.assertEqual(len(replay(iter(facts))[-1][2]), 32)
            with self.assertRaises(OverflowError):
                replay(iter(facts + [Event(32, 32, 0, None)]))

    def test_late_parent_and_tied_arrivals(self):
        rows = [Event(0, 3, None, "0.10000000"), Event(1, 1, 0, "0.20000000"),
                Event(2, 2, 1, "0.30000000"), Event(3, 3, 1, None)]
        expected = [(1, 1, [], 0), (2, 2, [], 0), (3, 0, [0, 1, 2], 60000000),
                    (3, 3, [0], 10000000)]
        for replay in REPLAYS:
            self.assertEqual(replay(reversed(rows)), expected)

    def test_withdrawal_before_arrival(self):
        rows = [Event(0, 5, None, "1.00000000"), Event(1, 1, 0, "2.00000000"),
                Event(2, 2, 0, None), Event(3, 6, 1, "3.00000000")]
        for replay in REPLAYS:
            self.assertTrue(all(ids == [] for _, _, ids, _ in replay(rows)))
            self.assertEqual(replay(rows[:2] + rows[3:])[-1][2], [0, 1, 3])

    def test_rebuild_matches_incremental_on_500_arrival_patterns(self):
        from random import Random
        rng = Random(722)
        for _ in range(500):
            facts = [Event(i, i + rng.randrange(23),
                           (rng.randrange(i) if i and rng.random() < .8 else None),
                           f"{rng.uniform(-1, 1):.8f}") for i in range(28)]
            facts.extend(Event(i, i + rng.randrange(13), rng.randrange(28), None)
                         for i in range(28, 32))
            rng.shuffle(facts)
            self.assertEqual(exp08.incremental(facts), exp08.reconstruct(reversed(facts)))

    def test_invalid_ledger(self):
        fact = Event(0, 0, None, "1.00000000")
        for replay in REPLAYS:
            for rows in ([fact, fact], [fact._replace(link=0)], [Event(1, 1, 0, None)],
                         [fact, Event(1, 0, None, "0.00000000")]):
                with self.assertRaises(ValueError):
                    replay(rows)
