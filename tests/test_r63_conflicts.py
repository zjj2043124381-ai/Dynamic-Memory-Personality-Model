"""Off-seed R63 stress checks."""
import json
import unittest

from research.round63 import composite as c, conflicts as f


class TestConflicts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = f._report((63031,))

    def test_balanced_stress_cells_and_risk(self):
        self.assertFalse(self.x["transfer"])
        self.assertEqual(json.loads(json.dumps(self.x)), self.x)
        for panel in self.x["settings"].values():
            for a in panel["arms"].values():
                self.assertEqual((a["questions"], a["eligible"]), (272, 128))
                self.assertEqual(a["uses"], a["correct"]+a["misuse"])
                self.assertEqual(a["unauthorized"], 0)
                self.assertEqual(a["brier16"], 4*(272-a["uses"])+a["uses"]+8*a["outcome_harm"])
                for v in a["cells"].values():
                    self.assertEqual(sum(v.values()), 16)
            probes = panel["common_probes"]
            self.assertLessEqual(probes["entries"]+probes["heads"], 272*8)

    def test_twin_impossibility(self):
        plan, pairs = f.fixture(63032, False)
        self.assertEqual(len(pairs), 16)
        for i, j in pairs:
            self.assertEqual(plan.queries[i], plan.queries[j])
            self.assertNotEqual(plan.truth[i].key, plan.truth[j].key)
            self.assertNotEqual(plan.truth[i].outcome, plan.truth[j].outcome)
        for panel in self.x["settings"].values():
            for name, a in panel["arms"].items():
                self.assertEqual(a["both_correct"], 0)
                if name != "shuffled":
                    self.assertEqual(a["unequal_actions"], 0)

    def test_format_is_optional_and_no_truth_in_policy(self):
        q = (32, 1, 4, 5, 6)
        self.assertTrue(f._strict("visible", q, False))
        self.assertFalse(f._strict("stripped", q, True))
        self.assertFalse(f._strict("shuffled", q, False))
        self.assertTrue(f._strict("shuffled", f._canonical(q), True))
        plan, _ = f.fixture(63031, False)
        state = c.Index("limited")
        for block in plan[:3]:
            for event in block:
                state.write(event)
        plan.truth.clear()
        out, work = f._evaluate(state, plan.queries, 63031)
        alt, work2 = f._evaluate(state, list(map(f._canonical, plan.queries)), 63031)
        self.assertEqual(out["stripped"], alt["visible"])
        self.assertEqual(out["base"], out["stripped"])
        self.assertEqual(work, work2)

    def test_cluster_changes_no_question_or_label(self):
        orig, pairs = f.fixture(63031, False)
        more, twins = f.fixture(63031, True)
        self.assertEqual(orig.queries, more.queries)
        self.assertEqual(orig.truth, more.truth)
        self.assertEqual(pairs, twins)
        self.assertEqual(len(more.update)-len(orig.update), 48)
        a, b = (self.x["settings"][k] for k in ("random", "clustered"))
        self.assertGreater(b["common_probes"]["overflow"], a["common_probes"]["overflow"])
        self.assertEqual(b["arms"]["base"]["cells"]["complete"]["refused"], 16)
