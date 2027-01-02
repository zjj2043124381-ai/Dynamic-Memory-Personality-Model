import random
from unittest import TestCase

from dmpm import authority as a
from dmpm import virtual_memory as v
from research.round56 import dose


def model():
    z = [0.] * 17
    return dict(short=z, long=z, joint=z,
                table={"all": [[0., 1., .004], [.003, .1, .004]]})


def path(n):
    return [[i, 0, int(i != 1)] for i in range(n)]


class DoseTests(TestCase):
    def test_closed_form_dual_boundary(self):
        rng = random.Random(560762)
        for _ in range(500):
            lo = rng.uniform(.02, .965)
            hi = lo + rng.random()*.015
            c = v.minimax(lo, hi)[0]
            remaining = rng.uniform(0., .018)
            for s in (-1, 1):
                d = dose.ceiling(c, lo, hi, s, remaining)
                if not d:
                    continue
                p = c+s*d
                self.assertLessEqual(v.risk(p, lo, hi, .00003), .008+1e-14)
                self.assertLessEqual(v.risk(p, c, c, .00003), remaining+1e-14)
                if d < .004:
                    p += s*1e-8
                    self.assertTrue(v.risk(p, lo, hi, .00003) > .008 or
                                    v.risk(p, c, c, .00003) > remaining or not 0 <= p <= 1)

    def test_revalue_partial_ema_mass(self):
        for s in (-1, 1):
            for rate in (.55, .09):
                a1 = a2 = 0.
                for n, y in enumerate((0, 1, 0, 1, 1, 1), 1):
                    a1 += rate*(v.benefit(.27, y, s*.004)-a1)
                    a2 += rate*(v.benefit(.27, y, s*.0023)-a2)
                    self.assertAlmostEqual(dose.revalue(a1, .0023, 1-(1-rate)**n), a2)

    def test_single_adverse_move_locks_fixed_dose(self):
        xs = list(dose.replay(path(805), model(), "staged"))
        self.assertEqual(sum(x.reason == "reserved" for x in xs), 790)
        self.assertEqual(xs[791].reason, "empty")
        self.assertAlmostEqual(sum(x.excess for x in xs), .007996)
        ys = list(dose.replay(path(805), model(), "skip_reserved"))
        self.assertEqual(sum(bool(x.fee) for x in ys), 1)
        self.assertAlmostEqual(sum(x.excess for x in ys), .004046)

    def test_dose_can_help_or_spend_everything(self):
        xs = path(3)
        ys = list(dose.replay(xs, model(), "scaled"))
        self.assertAlmostEqual(ys[1].dose, .003908721893161937)
        self.assertAlmostEqual(sum(x.excess for x in ys), .0001825562136761464)
        xs[-1][2] = 0
        zs = list(dose.replay(xs, model(), "scaled"))
        self.assertEqual(ys[1].dose, zs[1].dose)
        self.assertAlmostEqual(sum(x.excess for x in zs), a.LIMIT)

    def test_summary_decomposes_fees(self):
        out = dose.report([(1, path(3)), (2, path(7))], model())
        for pair in out["contrasts"].values():
            for panel in pair.values():
                self.assertEqual(panel["people"], 2)
                self.assertAlmostEqual(panel["net"], panel["raw"]+panel["probe"]+panel["movement"])
        self.assertLess(out["contrasts"]["skip_reserved-staged"]["all"]["probe"], 0.)

    def test_no_feasible_anchors(self):
        self.assertEqual(dose.ceiling(.5, .2, .8, 1, .008), 0.)
        self.assertEqual(dose.ceiling(.5, .5, .5, -1, 0.), 0.)

    def test_same_time_dose_partition_and_equal_pupil_weights(self):
        def item(d, reason="direct", probe=True):
            f = a.PROBE*probe + a.FEE*bool(d)
            return dose.Trial(.25, (.5-d)**2, f, d, reason, 0., 0.)
        staged = [[item(0., "unsafe", False)],
                  [item(.004), item(.004), item(.004), item(0., "prior")]]
        scaled = [[item(.002)], [item(.003), item(-.004), item(0.), item(0., probe=False)]]
        target = dose._paired(scaled, staged)["all"]
        parts = dose._timing(scaled, staged, target)
        self.assertEqual(sum(v["events"] for v in parts.values()), 5)
        self.assertEqual(parts["removed"]["events"], 1)
        self.assertEqual(parts["shrunk"]["events"], 1)
        self.assertEqual(parts["reversed"]["events"], 1)
        self.assertEqual(parts["enlarged"]["events"], 0)
        self.assertAlmostEqual(parts["added"]["by_staged_reason"]["unsafe"]["net"],
                               ((.5-.002)**2-.25+a.PROBE+a.FEE)/2)
        self.assertAlmostEqual(parts["same"]["by_staged_reason"]["prior"]["fee"], -a.PROBE/8)
        self.assertAlmostEqual(sum(p["net"] for p in parts.values()), target["net"])
        with self.assertRaisesRegex(ValueError, "unreconciled"):
            dose._timing(scaled, staged, dict(target, net=target["net"]+.01))

    def test_timing_matches_action_and_billing_changes(self):
        out = dose.report([(1, path(3)), (2, path(7))], model())
        t = out["scaled_minus_staged"]
        p = out["policies"]
        self.assertEqual(t["added"]["events"]-t["removed"]["events"],
                         p["scaled"]["moves"]-p["staged"]["moves"])
        # Both first moves fail. The next one and five opportunities reopen.
        self.assertEqual(t["added"]["by_staged_reason"]["reserved"]["events"], 1+5)
        self.assertAlmostEqual(sum(row["net"] for row in t.values()),
                               p["scaled"]["mean_charged"]-p["staged"]["mean_charged"])
