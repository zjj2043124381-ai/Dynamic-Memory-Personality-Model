"""R62 repair controls on synthetic paths, with no external inputs."""
import json
from itertools import product
from statistics import fmean
import unittest

from dmpm import permission_memory as m
from research.round61.risk import _tail
from research.round62 import repair as r


def move(p, y, sign, first=False):
    q = p + (m.INITIAL if first else m.RESUME)*sign
    return p, m.Action(q, "first" if first else "recover"), y, m.FEE


OFF = (.5, m.Action(.5, "off"), 0, 0.)


def sample():
    return [
        [move(.25, 0, 1, True), OFF, move(.6, 1, 1), OFF, move(.6, 1, 1)],
        [move(.25, 0, 1, True), OFF, move(.8, 0, 1), OFF, move(.6, 1, 1)],
        [move(.25, 1, 1, True), OFF, move(.5, 1, 1)],
        [move(.9, 0, 1, True), OFF, move(.5, 1, 1)],
    ]


class RepairTest(unittest.TestCase):
    def test_exact_fractional_tail_against_full_enumeration(self):
        for n in (1, 2, 20, 21, 40, 41):
            supports = [[-.7, -.7, .23, .82], [-.4, .9], [-.1, .2]]
            supports = (supports + [[-.5]]*n)[:n]
            cases = list(product(*supports))
            tail, maximum = r._tails(supports)
            self.assertAlmostEqual(tail, fmean(map(_tail, cases)))
            self.assertAlmostEqual(maximum, fmean(map(max, cases)))
        self.assertGreater(r._tails([[0., 1.], [.5]])[0], _tail([.5, .5]))

    def test_selection_is_before_this_feedback(self):
        a, b = sample()[:2]
        changed = a[:2] + [move(.6, 0, 1)] + a[3:]
        self.assertEqual(r._mask(a)[2][0].time, r._mask(changed)[2][0].time)
        self.assertEqual([len(r._mask(x)[2]) for x in sample()], [2, 1, 0, 0])
        self.assertEqual([e.time for e in r._mask(b)[1]], [3, 5])

    def test_original_slots_and_fee_preserved(self):
        rep = r._audit(sample())
        self.assertEqual(rep, json.loads(json.dumps(r._audit(sample()))))
        self.assertEqual(rep["recoveries_by_person"], {"0": 2, "1": 1, "2": 1})
        self.assertEqual(rep["timing"]["movable_people"], 1)
        self.assertEqual(rep["arms"]["first_stop"]["recoveries"], 0)
        self.assertEqual(rep["arms"]["capped_repair"]["invalid_steps"], 0)
        self.assertEqual(rep["status"], "PARTIAL")
        self.assertEqual(rep["release"], "BLOCKED")
        for key, arm in rep["arms"].items():
            count = 0 if key == "first_stop" else 3
            self.assertEqual(arm["recoveries"], count)
            self.assertEqual(arm["recovery_fees"], count*m.FEE)
            self.assertEqual(arm["recovery_dose"], count*m.RESUME)
        self.assertEqual(rep["lower_bounds"]["initially_harmed_without_slot"], 1)
        self.assertLessEqual(rep["lower_bounds"]["oracle_valid_harmed"],
                             rep["arms"]["capped_repair"]["harmed"])

    def test_fair_risk_on_all_joint_draws(self):
        cases = []
        for path in sample():
            start, _, slots = r._mask(path)
            cases.append([r._evaluate(start, len(path), slots, signs)
                          for signs in product((-1, 1), repeat=len(slots))])
        draws = list(product(*cases))
        fair = r._audit(sample())["arms"]["fair_expectation"]
        self.assertEqual(len(draws), 8)
        self.assertAlmostEqual(fair["harmed"], fmean(
            sum(row["harmed"] for row in draw) for draw in draws))
        self.assertAlmostEqual(fair["tail"], fmean(
            _tail([row["gap"] for row in draw]) for draw in draws))
        self.assertAlmostEqual(fair["mean_gain"], -fmean(
            fmean(row["gap"] for row in draw) for draw in draws))

    def test_forced_alternative_reports_reserve_failure(self):
        event = r.Event(3, .9, 1, -1)
        invalid = r._evaluate(.001, 3, [event], [1])
        self.assertEqual(invalid["reserve_breaches"], 1)
        self.assertEqual(invalid["realized_breaches"], 0)
        self.assertEqual(invalid["invalid_people"], 1)
        self.assertEqual(r._evaluate(.001, 3, [event], [-1])["invalid_steps"], 0)
        # Invalid prefix is audited, not silently removed.
        self.assertLess(invalid["gap"], .001/3)

    def test_reject_malformed_inputs(self):
        for path in ([], [OFF], [(0., m.Action(.1, "first"), 0, 0.)],
                     [move(.5, 1, 1)], [move(.5, 0, 1, True), move(.5, 1, 1, True)]):
            with self.assertRaises(ValueError):
                r._mask(path)
        with self.assertRaises(ValueError):
            r._audit([])
        with self.assertRaises(ValueError):
            r._tails([[]])
        with self.assertRaises(ValueError):
            r.report([["M", 0, "id", "fit"]], {})
