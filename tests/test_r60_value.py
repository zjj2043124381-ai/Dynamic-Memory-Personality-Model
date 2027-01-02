"""Synthetic calibration folds and hand-checked R60 value/ledger paths."""
from hashlib import sha256
from itertools import product
from math import log
import unittest

from dmpm import roster_memory as m


def state(n, last=1.):
    return (n, last, .3, .1, .2, .5, (n-4)/4, 0.)


def fixed(p=.5, residual=.04):
    coef = [0.] * len(m.features(state(1), "base"))
    coef[0] = log(p/(1-p))
    return dict(base=coef, first={f"{int(6*p)}:0:0": [residual, 9]},
                later={f"{int(6*p)}:0:{i}": [residual, 9] for i in (0, 1)})


def replay(ys, model, mode="adaptive", admitted=True):
    return list(m.walk([state(i+1) for i in range(len(ys))], ys, model, admitted, mode))


class ValueTests(unittest.TestCase):
    def test_stages_use_separate_calibration_schools(self):
        seen = {}
        for i in range(1, 101):
            h = sha256(f"R60|{i:04d}".encode("ascii")).digest()
            stage = ("fit", "fit", "later" if h[1] % 2 else "first", "test", "test")[h[0] % 5]
            self.assertEqual(m.fold(i), stage)
            seen[stage] = i
        self.assertEqual(len(seen), 4)
        train = [(seen["fit"], str(k), [[i, 50+k] for i in range(1, 10)]) for k in (-1, 1)]
        # Singleton peers must not shift the wave scale or the binary targets.
        train.append((seen["fit"], "peer", [[2, 206]]))

        def fit(early, late):
            rows = train + [(seen["first"], "u", [[1, 50], [2, early], [3, 51], [4, 49]]),
                            (seen["later"], "v", [[1, 50], [2, 51], [3, 49], [4, late]])]
            return m.fit(rows, "adaptive")

        a, b, c = fit(49, 49), fit(51, 49), fit(49, 51)
        self.assertEqual(a["scale"], [[0., 1.]]+[[50., 1.]]*9)
        self.assertEqual(a["base"], b["base"])
        self.assertEqual(a["base"], c["base"])
        self.assertEqual(a["later"], b["later"])
        self.assertEqual(a["first"], c["first"])
        self.assertNotEqual(a["first"], b["first"])
        self.assertNotEqual(a["later"], c["later"])
        with self.assertRaises(ValueError):
            m.fit(train+[(seen["test"], "held", [[1, 50]])], "adaptive")

    def test_second_label_updates_context_but_does_not_train_either_table(self):
        model = dict(fixed(), scale=[[50., 1.]]*10)
        rows = [(1, "u", [[1, 51], [2, 50], [3, 51], [4, 49], [5, 49]])]
        # Constant p=.5. Target 2 is a success at threshold, 3 is forced off,
        # and waves 4 and 5 count as shadow post-pause opportunities.
        self.assertEqual(m.calibrate(rows, model, "first"), {"3:0:0": [.5/36, 1]})
        self.assertEqual(m.calibrate(rows, model, "later"), {"3:0:0": [-1./37, 2]})
        rows[0][2][2][1] = 49
        self.assertEqual(m.calibrate(rows, model, "later"), {"3:0:0": [-1./37, 2]})

    def test_hand_calculated_gains_and_conditional_severity(self):
        # At p=.5, d=.002, net outcomes are -2034 and +1966 micro-Brier.
        value, risk, harm = m.utility(.5, .8, 1, .002)
        self.assertAlmostEqual(value, .001166)
        self.assertAlmostEqual(risk, .2)
        self.assertAlmostEqual(harm, .002034)
        self.assertAlmostEqual(value+risk*harm, .8*.001966)
        self.assertEqual(m.utility(.5, 1., 1, .002)[1:], (0., 0.))
        for p, prob, sign, dose in product((.01, .37, .5, .99), (0., .1, .99, 1.),
                                           (-1, 1), (.001, .002)):
            d = sign*dose
            expected = 2*d*(prob-p)-d*d-.000030
            value, risk, harm = m.utility(p, prob, sign, dose)
            self.assertAlmostEqual(value, expected)
            losses = [2*d*(p-y)+d*d+.000030 for y in (0, 1)]
            weights = (1-prob, prob)
            self.assertAlmostEqual(risk, sum(w for w, x in zip(weights, losses) if x > 0))
            self.assertAlmostEqual(risk*harm, sum(w*max(0., x) for w, x in zip(weights, losses)))

    def test_even_correct_direction_can_be_unprofitable_after_fee(self):
        # .99 -> .991 saves just 19 micro on y=1, against 30 in fees.
        for p, prob, sign in ((.99, 1., 1), (.01, 0., -1)):
            net, risk, severity = m.utility(p, prob, sign, .001)
            self.assertAlmostEqual(net, -.000011)
            self.assertEqual(risk, 1.)
            self.assertAlmostEqual(severity, .000011)
            model = fixed(p, sign*.25)
            refused = m.decision(state(3), p, model, True, (0, sign*.05, 0., 0))
            self.assertEqual(refused.label, "refused")

    def test_forced_first_is_charged_even_if_value_negative(self):
        model = dict(fixed(), first={}, later={})
        path = replay([1, 1, 1], model)
        self.assertEqual([a.label for _, a, _, _ in path], ["first", "pause", "refused"])
        self.assertAlmostEqual(path[0][1].net, -.000034)
        self.assertEqual([fee for _, _, _, fee in path], [.000030, 0., 0.])
        self.assertEqual(path[0][1].p, .502)
        for p, a, _, fee in replay([1, 0, 1], model, admitted=False):
            self.assertEqual((a.label, a.p, fee), ("outside", p, 0.))

    def test_tied_values_ignore_roundoff_and_use_previous_score_then_negative(self):
        # With residual zero both expected values are -34 micro, although
        # direct subtraction of the two squared errors can differ by ~1e-17.
        for p, last in product((.07, .30, .50, .80, .99), (-1., 0., 1.)):
            a = m.decision(state(1, last), p, {"first": {}}, True, (0, 0., 0., 0))
            self.assertAlmostEqual(a.net, -.000034)
            self.assertAlmostEqual(a.p-p, .002 if last > 0 else -.002)

    def test_later_fee_threshold_in_both_directions(self):
        # E[net] = .002 * abs(residual) - .000031 at dose .001.
        for sign in (-1, 1):
            for residual, wanted in ((.015499, "refused"), (.015500, "refused"),
                                     (.015501, "recover")):
                a = m.decision(state(3), .5, fixed(.5, sign*residual), True,
                               (0, sign*.5, 0., 0))
                self.assertEqual(a.label, wanted)
                if wanted == "recover":
                    self.assertAlmostEqual(a.net, 2e-9, places=14)

    def test_after_first_return_continuation_is_not_another_return(self):
        labels = [1, 1, 1, 0, 1, 1]
        expected = ["first", "pause", "recover", "continue", "refused", "recover"]
        for mode, names in (("adaptive", expected),
                            ("single_return", expected[:-1]+["pause"]),
                            ("one_step", ["first"]+["pause"]*5)):
            path = replay(labels, fixed(), mode)
            self.assertEqual([a.label for _, a, _, _ in path], names)
            for (p, a, _, fee), tag in zip(path, names, strict=True):
                moved = tag in ("first", "recover", "continue")
                self.assertEqual(fee, .000030 if moved else 0.)
                self.assertAlmostEqual(a.p-p, .002 if tag == "first" else .001 if moved else 0.)

    def test_reversal_requires_paused_step_and_matured_residual(self):
        model = fixed(.5, -.04)
        for active, err, name in ((1, -.1, "refused"), (0, .01, "refused"),
                                  (0, -.1, "recover"), (-1, -.1, "continue")):
            a = m.decision(state(4), .5, model, True, (active, err, 0., 1))
            self.assertEqual(a.label, name)
            self.assertEqual(a.p, .499 if name != "refused" else .5)
        for j in range(6):
            a = replay([1]*6, fixed())
            b = replay([1]*j+[0]*(6-j), fixed())
            self.assertEqual([z[1] for z in a[:j+1]], [z[1] for z in b[:j+1]])

    def test_no_refund_blocks_when_signed_capacity_would_allow(self):
        # At p=.8, first adverse cost 3234, later adverse 1631, favorable
        # credit 369 micro. The last reservation would be 8127 vs 7758 signed.
        path = replay([0, 1, 0, 1, 1, 0, 1, 1], fixed(.8))
        self.assertEqual([a.label for _, a, _, _ in path],
                         ["first", "pause", "recover", "refused", "recover",
                          "continue", "refused", "capped"])
        gaps = [(a.p-y)**2+fee-(p-y)**2 for p, a, y, fee in path[:-1]]
        self.assertAlmostEqual(sum(max(x, 0.) for x in gaps)+.001631, .008127)
        self.assertAlmostEqual(sum(gaps)+.001631, .007758)
        self.assertEqual(path[-1][-1], 0.)
        alt = m.decision(state(8), .8, fixed(.8), True, (0, .2, sum(gaps), 2))
        self.assertEqual(alt.label, "recover")

    def test_all_eight_step_labels_both_directions_and_two_outcome_caps(self):
        for model in (fixed(.8), fixed(.2, -.04)):
            for ys in product((0, 1), repeat=8):
                spent = signed = 0.
                for p, a, y, fee in replay(ys, model):
                    self.assertEqual(fee, .000030 if p != a.p else 0.)
                    for alt in (0, 1):
                        delta = (a.p-alt)**2-(p-alt)**2+fee
                        self.assertLessEqual(signed+delta, .008+1e-12)
                        self.assertLessEqual(spent+max(0., delta), .008+1e-12)
                    observed = (a.p-y)**2-(p-y)**2+fee
                    spent += max(0., observed)
                    signed += observed
