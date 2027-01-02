import unittest

from research.round78 import study


class IndependentCriteria(unittest.TestCase):
    def evaluate(self, n, donor):
        panel = dict(gates={a: dict(prediction=True) for a in study.DOSE},
                     conflicts=dict(n=10, paired=dict(memory=dict(
                         gap=-.01, paired_cvar05=.0, harm_rate=.2))))
        check = dict(counts=dict(open=n, cross_available=10),
                     route_gain_vs_modified={"matched_person": donor})
        return study.gates(panel, check)

    def test_all_allow_is_not_selective(self):
        donor = dict(people=10, mean_gain=.05, harmed=3, helped=7, tail_excess=.0)
        for n in (0, 10):
            out = self.evaluate(n, donor)
            self.assertTrue(out["personal"])
            self.assertTrue(out["direction_and_dose"])
            self.assertFalse(out["selective_admission"])
        self.assertTrue(all(self.evaluate(2, donor).values()))

    def test_matching_requires_common_support_and_tail(self):
        for x in ({}, dict(people=0), dict(people=10, mean_gain=.02,
                                           harmed=1, helped=9, tail_excess=.02)):
            self.assertFalse(self.evaluate(2, x)["personal"])

    def test_systems_and_checks(self):
        self.assertEqual(set(study.source.PINS), set(study.SEEDS))
        self.assertEqual(len(study.gate.ARMS), 13)
        self.assertTrue(set(study.ANCHORS) <= set(study.gate.ARMS[1:]))
        self.assertEqual(len(study.FIT), 64)
        with self.assertRaises(ValueError):
            study.aggregate({"FIN": {}})
