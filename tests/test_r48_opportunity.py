"""R48 label-free opportunity and paired abstention, synthetic fixtures only."""
from itertools import product
import unittest

from dmpm.safe_strength import State, offer, predict
from research.round48.opportunity import audit


def history(labels, topics=(0,), observed=0):
    c = [[j, 0, y] for j, y in enumerate(labels)]
    return [[[], c], [[[k, observed] for k in topics], []]]


class OpportunityTests(unittest.TestCase):
    def test_equal_days_then_accounts_and_silent_abstention(self):
        fit = [.5, .7]
        # Nonzero shift .5/(11+6) below cutoff. Full signal still moves.
        quiet = history([1]*6 + [0]*5)
        helped = [quiet[0], [[[0, 1]], []]]
        moving = history([1, 1, 1], [0, 1, 1])
        moving.append([[[0, 1]], []])
        result = audit((iter(h) for h in [quiet, helped, moving]), fit)
        self.assertEqual((result["status"], result["release"]), ("PARTIAL", "BLOCKED"))
        self.assertEqual((result["accounts"], result["days"], result["targets"]), (3, 4, 6))
        self.assertEqual(result["activity"]["both"]["accounts"], 1)
        self.assertEqual(result["activity"]["silent"]["accounts"], 2)
        self.assertAlmostEqual(result["means"]["active_exit"], (1/3+1)/2/3)
        self.assertAlmostEqual(result["means"]["active_hold"], (2/3)/2/3)
        self.assertEqual(result["avoided_while_silent"], 1)
        self.assertEqual(result["fraction_of_avoided_while_silent"], 1)
        self.assertEqual(result["paired_harm_vs_prior"]["silent"]["full_signal_helped"], 1)
        gain = (predict(moving, "person48", fit)-predict(moving, "switch", fit))/3
        self.assertAlmostEqual(result["means"]["person48_gain"], gain)
        self.assertAlmostEqual(result["means"]["linear"]-result["means"]["quadratic"], gain)

    def test_one_end_and_zero_denominator(self):
        out = audit([history([1]*3, [0]), history([0]*3, [1])], [.5, .7])
        self.assertEqual(out["activity"]["one"]["fraction"], 1.)
        self.assertEqual(out["activity"]["hold_only"]["accounts"], 1)
        self.assertEqual(out["activity"]["exit_only"]["accounts"], 1)
        self.assertAlmostEqual(out["means"]["constant_mix_ceiling"], 0.)
        self.assertIsNone(out["fraction_of_avoided_while_silent"])

    def test_exhaust_both_labels_and_best_account_constant(self):
        fit = [.45, .71]
        for labels in ([0, 0, 0], [1, 1, 1], [1, 0, 0, 0]):
            h = history(labels, [0, 1])
            h[1][1] = [[3, 1, 1], [4, 0, 1], [5, 0, 1]]
            h.append([[[1, 0]], []])
            gains, ceilings = [], set()
            for outcomes in product((0, 1), repeat=3):
                h[1][0][0][1], h[1][0][1][1], h[2][0][0][1] = outcomes
                m = audit([h], fit)["means"]
                ceilings.add((m["person48_ceiling"], m["constant_mix_ceiling"]))
                state, rows = State(), []
                for t, c in h:
                    for k, y in t:
                        rows.append((offer("hold48", state, k, fit),
                                     offer("exit48", state, k, fit), y, .5/len(t)))
                    state.update(c, fit)
                def loss(alpha):
                    return sum(q*((1-alpha)*a+alpha*b-y)**2 for a, b, y, q in rows)
                # Recover a quadratic from three scalar loss evaluations.
                u, v, z = loss(0.), loss(.5), loss(1.)
                square = 2*(z+u-2*v)
                alpha = max(0., min(1., (u+square-z)/(2*square))) if square else 0.
                switch = predict(h, "switch", fit)
                x = predict(h, "person48", fit)-switch
                best = loss(alpha)-switch
                gains.append((x, best))
                self.assertAlmostEqual(m["person48_gain"], x)
                self.assertAlmostEqual(m["constant_mix_gain"], best)
            self.assertEqual(len(ceilings), 1)
            for bound, achieved in zip(ceilings.pop(), map(max, zip(*gains))):
                self.assertAlmostEqual(bound, achieved)

    def test_reordered_histories_collapse_after_exit(self):
        prefix = [[0, 0, 1], [1, 0, 1], [2, 0, 0]]
        right = [[j, 0, 1] for j in range(3, 38)]
        wrong = [[j, 0, 0] for j in range(38, 53)]
        paths, predictions = [], []
        for suffix, y in ((right+wrong, 0), (wrong+right, 1)):
            h = [[[], [row]] for row in prefix+suffix] + [[[[0, y]], []]]
            paths.append(h)
            predict(h, "switch", [.5], trace=predictions)
            self.assertAlmostEqual(predict(h, "window", [.5]), .01)
        self.assertEqual(predictions[0], predictions[1])
        self.assertAlmostEqual(predictions[0][0], .6543640651734247)
        result = audit(paths, [.5])
        self.assertEqual(result["activity"]["exit_only"]["accounts"], 2)
        self.assertAlmostEqual(result["means"]["constant_mix_ceiling"], 0.)
        self.assertLess(result["means"]["person48_gain"], 0.)

    def test_empty_input_fails_closed(self):
        for x in ([], [[]], [[[[[0, 0]], []]]]):
            with self.assertRaises(ValueError):
                audit(x, [.5])


if __name__ == "__main__":
    unittest.main()
