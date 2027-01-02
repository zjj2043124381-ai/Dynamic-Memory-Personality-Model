from unittest import TestCase
from research.round81 import study


class Criteria(TestCase):
    def setUp(self):
        self.matched = dict(counts=dict(unsupported=0),
                            local_minus_foreign=dict(gap=-.002, harm_rate=.2, paired_cvar05=.007))
        self.panel = dict(gates={a:dict(prediction=True) for a in study.CONTEXT})

    def test_foreign_and_other_systems_compete(self):
        self.assertTrue(all(study.specific(self.panel, self.matched).values()))
        for arm in study.CONTEXT:
            self.panel["gates"][arm]["prediction"] = False
            self.assertFalse(study.specific(self.panel, self.matched)["competitive"])
            self.panel["gates"][arm]["prediction"] = True
        self.matched["counts"]["unsupported"] = 1
        self.assertFalse(study.specific(self.panel, self.matched)["support"])

    def test_mean_without_personal_safety(self):
        self.matched["local_minus_foreign"].update(harm_rate=.51, paired_cvar05=.012)
        g = study.specific(self.panel, self.matched)
        self.assertTrue(g["mean"])
        self.assertFalse(g["harm"])
        self.assertFalse(g["paired"])

    def test_complete_roster_lock(self):
        self.assertEqual(set(study.SEEDS), set(study.source.PINS))
        self.assertEqual(len(study.FIT), 64)
        with self.assertRaises(ValueError):
            study.aggregate({"AUS": {"joint": True}})
