import json
import unittest

from six_rounds import exp04


class RevocationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = exp04.run()
        cls.stats = cls.result["reports"]

    def test_complete_order_space(self):
        orders = list(exp04.schedules())
        self.assertEqual(len(orders), 2520)
        self.assertEqual(len(set(orders)), 2520)
        for order in orders:
            self.assertCountEqual(order, exp04.EVENTS)
            self.assertLess(order.index("capture"), order.index("publish"))

    def test_old_revocation_does_not_drop_new_version(self):
        store = exp04.Store("versioned_cascade")
        for event in ("+A2", "-A1", "-A1", "+N1", "-C1"):
            store.step(event)
        self.assertEqual(store.read("derived_summary"), {"A2", "B1"})
        self.assertEqual(store.read("parameter_proxy"), {"A2", "B1", "D1", "N1"})
        self.assertEqual(store.generation["independent"], 0)

    def test_cascade_conserves_all_live_values(self):
        self.assertEqual(self.result["reads_per_policy"], 88200)
        self.assertEqual(self.result["new_write_reads"], 20160)
        self.assertEqual(self.result["stale_fills"], 6318)
        cascade = self.stats["versioned_cascade"]
        self.assertEqual(cascade["rejected_fills"], self.result["stale_fills"])
        self.assertEqual(cascade["recomputations"], 35280)
        self.assertIsNone(cascade["counterexample"])
        for metric in ("material_errors", "read_errors", "failed_orders", "revoked_reads",
                       "missing_live_reads", "independent_errors", "new_write_errors"):
            self.assertEqual(cascade[metric], 0, metric)

    def test_controls_and_witnesses(self):
        self.assertEqual(self.stats["direct_only"]["revoked_reads"], 23352)
        self.assertEqual(self.stats["blanket_drop"]["revoked_reads"], 0)
        self.assertEqual(self.stats["blanket_drop"]["missing_live_reads"], 34608)
        blind = self.stats["blind_fill"]
        self.assertEqual(blind["material_errors"], 0)
        self.assertEqual(blind["failed_orders"], 1740)
        self.assertEqual(blind["counterexample"]["events"], ["capture", "-A1", "publish"])
        for policy in exp04.POLICIES[:-1]:
            witness = self.stats[policy]["counterexample"]
            store = exp04.Store(policy)
            for event in witness["events"]:
                store.step(event)
            key = witness["key"]
            self.assertEqual(sorted(store.read(key)), witness["read"])
            truth = exp04.rebuild(witness["events"])
            self.assertEqual(sorted(truth[key]), witness["expected"])
            self.assertNotEqual(witness["read"], witness["expected"])

    def test_repeatable_json(self):
        self.assertEqual(json.loads(json.dumps(self.result, allow_nan=False)), exp04.run())


if __name__ == "__main__":
    unittest.main()
