"""R82 finite-population audit checks. Development inputs only."""
import unittest
from fractions import Fraction
from itertools import product
from statistics import fmean

from research.round82 import engine as e, audit as a, replay as r


class DesignTests(unittest.TestCase):
    def setUp(self):
        self.stream = e.fixture(82001, 0, "stationary")
        self.path = e.play(self.stream, "adaptive")

    def test_probability_denominators(self):
        inside, overall, audited = e.access(.25, 1/3)
        self.assertAlmostEqual(inside, 19/27)
        self.assertAlmostEqual(overall, 19/108)
        self.assertAlmostEqual(audited, 203/648)
        self.assertAlmostEqual(e.access(0, 1)[-1], 1/6)
        self.assertEqual(e.access(1, 1), (1, 1, 1))
        for q in (-1., 1.001, float("nan"), float("inf"), False):
            with self.assertRaises(ValueError):
                e.access(.5, q)
            with self.assertRaises(ValueError):
                e.access(q, .5)

    def test_enumeration(self):
        table = r.exact()
        self.assertEqual(table["both_channels"], "203/648")
        self.assertEqual(table["expected"]["wrong_dedup"], "27/19")
        self.assertEqual(table["expected"]["count_as_probability"], "19/27")
        self.assertEqual(table["expected"]["omit_screen"], "1/4")
        self.assertEqual(table["expected"]["hh"], "1")
        self.assertEqual(table["expected"]["ht"], "1")

    def test_full_selection_integration(self):
        # Independent enumeration of one action in a two-item reduction.
        # Additional slots have no effect on this action's logged counts.
        b = self.stream.blocks[0]
        total = {}
        person, chance = Fraction(1, 4), Fraction(1, 3)
        for included in (False, True):
            for draws in product(range(2), repeat=3):
                mass = person if included else 1-person
                for d in draws:
                    mass *= chance if d == 0 else 1-chance
                b1 = b._replace(outcomes=(True,)*6, logged=draws if included else (),
                                nominal=(1/3, 2/3, 0, 0, 0, 0), actual=(1/3, 2/3, 0, 0, 0, 0))
                p = self.stream._replace(blocks=(b1,), enrolled=included, probability=.25)
                out = a.estimates(p, (e.Action(0, 0, .5, 0, 1),))
                for k in ("log_ht", "draw_hh", "wrong_population", "duplicate_count"):
                    total[k] = total.get(k, 0.)+float(mass)*out[k]
        self.assertAlmostEqual(total["log_ht"], 625)
        self.assertAlmostEqual(total["draw_hh"], 625)
        self.assertAlmostEqual(total["wrong_population"], 625/4)
        self.assertAlmostEqual(total["duplicate_count"], 625*27/19)

    def test_removed_screen_support(self):
        f = e.fixture(82003, 1, "excluded")
        acts = e.play(f, "adaptive")
        value = a.policy_value([(f.enrolled, a.estimates(f, acts))])
        self.assertEqual(value["zero_support"], 1)
        for k in a.LOG:
            self.assertIsNone(value["values"][k])
        self.assertIsNone(value["actual_conditional"])
        self.assertIsNotNone(value["values"]["residual_audit"])

    def test_blind_audit_over_fixed_hidden_log(self):
        for t in ("selective", "excluded"):
            p = e.fixture(82002, 1, t)
            paths = e.play(p, "forced")
            totals = []
            for key in range(6):
                blocks = tuple(b._replace(probe=(b.probe+key) % 6) for b in p.blocks)
                shifted = p._replace(blocks=blocks)
                self.assertEqual(paths, e.play(shifted, "forced"))
                totals.append(a.estimates(shifted, paths))
            for k in ("uniform_audit", "residual_audit", "zero_fill_audit", "audit_aug"):
                self.assertAlmostEqual(fmean(row[k] for row in totals), totals[0]["target"])

    def test_no_policy_sees_log_or_hidden_labels(self):
        blocks = tuple(b._replace(outcomes=tuple(not x for x in b.outcomes), probe=(b.probe+1) % 6,
                                  actual=(1/6,)*6, logged=()) for b in self.stream.blocks)
        new = self.stream._replace(blocks=blocks, probability=0, enrolled=False)
        for name in e.ARMS:
            before, after = e.play(self.stream, name), e.play(new, name)
            self.assertEqual(before, after)
            for end in (1, 7, 19):
                self.assertEqual(e.play(new._replace(blocks=blocks[:end]), name), before[:end])

    def test_pending_not_yet_visible(self):
        # A delay beyond the session and missing delivery look identical.
        paths = []
        for delay in (None, 500):
            b = tuple(row._replace(potential=((delay, True),)*6) for row in self.stream.blocks)
            p = self.stream._replace(blocks=b)
            path = e.play(p, "adaptive")
            paths.append(path)
            self.assertEqual(path[-1].pending, 24)
            z = e.loss(p, path)
            self.assertEqual((z["total"], z["reserved"], z["fee_only"]), (312, 312, 1))
        self.assertEqual(paths[0], paths[1])

    def test_heldout_and_bad_inputs(self):
        for bad in [[], [82001, 82001], [81001]]:
            with self.assertRaises(ValueError):
                a.report(bad)
        with self.assertRaises(ValueError):
            a.report([82002], profiles=1)
        with self.assertRaises(ValueError):
            e.play(self.stream, "oracle")
        for field in (dict(slot=-1), dict(target=7), dict(forecast=float("nan"))):
            with self.assertRaises(ValueError):
                e.loss(self.stream, (self.path[0]._replace(**field), *self.path[1:]))

    def test_no_winner_refund(self):
        for ok, total in ((True, -610*24), (False, e.RESERVE)):
            p = self.stream._replace(blocks=tuple(row._replace(outcomes=(ok,)*6)
                                                   for row in self.stream.blocks))
            z = e.loss(p, e.play(p, "forced"))
            self.assertEqual(z["reserved"], 15360)
            self.assertEqual(z["total"], total)

    def test_last_harm_no_remaining_opportunity(self):
        b = self.stream.blocks[0]._replace(outcomes=(False,)*6)
        p = self.stream._replace(blocks=(b,))
        z = e.loss(p, e.play(p, "forced"))
        self.assertEqual(z["distress"], 1)
        self.assertEqual(z["no_later_slots"], 1)
        self.assertEqual(z["fully_repayable"], 0)

    def test_maturity_qualified_upper_bound(self):
        # A 640-unit debt needs two later successes. Only the last block
        # offers a fresh certificate, even though favorable labels exist.
        source = self.stream.blocks[0]._replace(prompts=(e.Prompt(0, True),)*6, targets=(0,)*6)
        bs = tuple(source._replace(outcomes=(u,)*6, potential=((d, True),)*6)
                   for u, d in ((False, None), (True, 12), (True, 1)))
        p = self.stream._replace(blocks=bs)
        z = e.loss(p, e.play(p, "forced"))
        self.assertEqual((z["fully_repayable"], z["certificate_repayable"],
                          z["fresh_certificate_repayable"], z["recovered"]), (1, 0, 0, 1))
        self.assertLess(r.exact()["one_matures_net"], 650)
        self.assertGreater(r.exact()["two_good_net"], 650)

    def test_audit_delivery_cutoff(self):
        values = a.estimates(self.stream, self.path)
        self.assertEqual(values["pending_audits"], 3)
        self.assertEqual(values["settled_fees"], 21*13+sum(2 for row in self.path[:21]
                                                            if row.target is not None))
        self.assertEqual(values["fees"]-values["target"], e.loss(self.stream, self.path)["total"])

    def test_monitor_only_scenarios(self):
        for scene in ("excluded", "selective"):
            p = e.fixture(82001, 0, scene)
            self.assertEqual(self.path, e.play(p, "adaptive"))
            self.assertEqual(e.loss(self.stream, self.path), e.loss(p, self.path))

    def test_prefix_replay_and_tamper(self):
        z = e.loss(self.stream, self.path)
        self.assertEqual(r.check(self.stream, "adaptive", self.path, z), 24)
        with self.assertRaises(ArithmeticError):
            r.check(self.stream, "adaptive", self.path, dict(z, reserved=0))
        with self.assertRaises(ArithmeticError):
            r.check(self.stream, "adaptive", (*self.path[:-1], self.path[-1]._replace(arrived=50)), z)

    def test_summary_fractional_tail(self):
        units = [144]*2+[0]*30
        self.assertEqual(a.risk(units)["paired5"], 1.)
        self.assertEqual(a.risk(units[1:])["paired5"], 20/31)
        result = a.report([82006], profiles=2)
        self.assertFalse(result["all_gates"])
        for s in result["results"].values():
            z = s["estimates"]
            for key in ("harmed", "worst", "paired5"):
                b, d = z["identified_log"][key], z["identified_union"][key]
                self.assertLessEqual(b[0], d[0])
                self.assertLessEqual(d[0], s["arms"]["adaptive"]["risk"][key])
                self.assertLessEqual(s["arms"]["adaptive"]["risk"][key], d[1])
                self.assertLessEqual(d[1], b[1])
            self.assertEqual(s["replay_blocks"], 2*7*24)
            self.assertAlmostEqual(s["estimates"]["values"]["target"], -s["arms"]["adaptive"]["risk"]["mean"])
