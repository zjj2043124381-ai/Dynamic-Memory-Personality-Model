import json
import unittest

from dmpm import recoverable as m
from research.round58 import attainable as a


def seq(s):
    return [[0, int(y)] for y in s]


def model(deny=False):
    vals = {name: [.001*(i+1), float(deny), .1] for i, name in enumerate(m.BRANCHES)}
    return dict(mu=.5, beta=[0.]*10, prior=dict(home=0.,
                weights=[int(v == .5) for v in m.GRID]),
                table={f"{d}/{j}/pool": vals for j in range(3) for d in (-1, 1)})


class HindsightTests(unittest.TestCase):
    def test_forced_cold_and_free_projection(self):
        out = a.report([[0, seq("101")]], model())
        self.assertEqual(out["all"], out["short"])
        self.assertEqual(out["all"]["cold_slots"], 2)
        self.assertEqual(out["all"]["loss"]["local_oracle"], .25)
        self.assertEqual(out["all"]["loss"]["free_except_cold"], .25)
        self.assertAlmostEqual(out["all"]["loss"]["free_all"], .497**2)
        self.assertEqual(out["all"]["paired"]["logit"]["free_all"]["better"], 1)

    def test_same_first_correction_and_later_exit(self):
        # Up after three successes. The second miss makes exit the best branch.
        out = a.report([[1, seq("11100")]], model())["all"]
        loss = out["loss"]
        self.assertAlmostEqual(loss["local_oracle"], .25+.003039/4)
        self.assertAlmostEqual(loss["adaptive"], .25+(.003039+.003034)/4)
        self.assertAlmostEqual(loss["free_except_cold"], (.25+.497**2)/2)
        self.assertEqual(out["paired"]["logit"]["local_oracle"]["worse"], 1)
        self.assertEqual(out["paired"]["logit"]["free_except_cold"]["worse"], 0)

    def test_denied_probe_still_charged(self):
        out = a.report([[0, seq("111111")]], model(True))["all"]["loss"]
        self.assertAlmostEqual(out["local_oracle"], .25+.000005/5)
        self.assertEqual(out["adaptive"], out["local_oracle"])

    def test_weights_lengths_and_fractional_tail(self):
        self.assertAlmostEqual(a._tail([.8, .5]+[0.]*28), .7)
        out = a.report([(1, seq("11")), (2, seq("1"*9)), (3, seq("1"*10))], model())
        self.assertEqual((out["all"]["people"], out["short"]["people"]), (3, 2))
        self.assertEqual(out["short"]["forecasts"], 9)
        self.assertEqual(out["short"]["cold_slots"], 3)
        self.assertAlmostEqual(out["short"]["loss"]["free_except_cold"],
                               (.25+(.5+6*.497**2)/8)/2)
        self.assertGreater(out["all"]["paired"]["window"]["free_all"]["worse"], 0)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)
        self.assertEqual((out["status"], out["release"]), ("PARTIAL", "BLOCKED"))
        self.assertEqual(a.report([(0, seq("0"*10))], model())["short"]["people"], 0)
        with self.assertRaises(ValueError):
            a.report([], model())
        with self.assertRaises(ValueError):
            a.report([(0, seq("1"))], model())
