"""R60 synthetic risk decompositions using integer arithmetic only."""
from itertools import product
import json
import unittest

from research.round60 import safety as s


class PrefixTests(unittest.TestCase):
    def test_two_outcome_reserve_matches_brute_force(self):
        for b,q,price in product((0,500000,s.SCALE), (0,1,500000,999999,s.SCALE), (0,30)):
            brute = max((q-t)**2-(b-t)**2 for t in (0,s.SCALE))
            self.assertEqual(s.worst(b,q,price),brute+price*s.SCALE)

    def test_exact_cap_includes_fee_and_no_fee_for_denial(self):
        events = [(500000,490000,502000,0)]
        exact = next(s.trace(events,2034))
        low = next(s.trace(events,2033))
        self.assertTrue(exact["moved"])
        self.assertEqual(exact["controllable"],2034*s.SCALE)
        self.assertTrue(low["denied"])
        self.assertEqual(low["controllable"],0)
        self.assertEqual(low["total"],9900*s.SCALE)
        self.assertGreater(low["total"],2033*s.SCALE)

    def test_credits_only_after_feedback(self):
        e = (500000,500000,504000)
        win = list(s.trace([(*e,1),(*e,0)]))
        loss = list(s.trace([(*e,0),(*e,1)]))
        self.assertEqual(win[0]["required"],loss[0]["required"])
        self.assertEqual(win[0]["controllable"],-3954*s.SCALE)
        self.assertEqual(loss[0]["controllable"],4046*s.SCALE)
        self.assertTrue(win[1]["moved"])
        self.assertTrue(loss[1]["denied"])

    def test_inherited_and_controllable_limits_are_not_joint_safety(self):
        facts = s.report()["examples"]
        self.assertEqual(facts["first"]["inherited"],9900)
        self.assertEqual(facts["first"]["total"],11934)
        self.assertEqual(facts["second"]["inherited"],-200)
        self.assertEqual(facts["second"]["total"],1834)
        self.assertEqual(facts["no_move"]["controllable"],0)
        self.assertEqual(facts["no_move"]["total"],9900)
        data = [[(500000,490000,502000,0),(500000,490000,500000,1)]]
        self.assertEqual(s.panel(data)["ever_over_absolute_reference_cap"],1)

    def test_changing_reference_does_not_change_decisions(self):
        one = [(200000,0,204000,0),(300000,0,304000,1),(600000,0,596000,0)]
        two = [(b,s.SCALE,q,y) for b,_,q,y in one]
        for a,b in zip(s.trace(one),s.trace(two),strict=True):
            self.assertEqual(a["moved"],b["moved"])
            self.assertEqual(a["controllable"],b["controllable"])
            self.assertEqual(a["total"]-b["total"],a["inherited"]-b["inherited"])
            self.assertLessEqual(max(0,b["total"]),b["allowance"])

    def test_same_coverage_opposite_effect(self):
        out = s.fixed_slots()
        self.assertEqual(out["aligned"],dict(coverage=.5,harmed=0,mean_gain=983))
        self.assertEqual(out["opposed"],dict(coverage=.5,harmed=2,mean_gain=-1017))
        self.assertEqual(out["random_two_mean_gain"],-17)

    def test_all_paths_and_release(self):
        out = json.loads(json.dumps(s.report(),allow_nan=False))
        self.assertEqual((out["status"],out["release"]),("PARTIAL","BLOCKED"))
        grid = out["grid"]
        self.assertEqual(grid["people"],3*4*3*32)
        self.assertEqual(grid["forecasts"],grid["people"]*5)
        self.assertEqual(grid["checked_outcome_branches"],2*grid["forecasts"])
        self.assertLessEqual(grid["peak_control"],out["cap"])
        self.assertGreater(grid["peak_vs_reference"],out["cap"])
        self.assertEqual(grid["attempted"],grid["rejected"]+grid["moves"])

    def test_invalid_input(self):
        for rows in ([], [[]], [[(10,20,-1,1)]], [[(0,0,0,7)]], [[(1,2,.5,0)]]):
            with self.assertRaises(ValueError):
                s.panel(rows)
