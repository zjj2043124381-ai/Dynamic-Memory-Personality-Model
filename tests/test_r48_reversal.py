"""Synthetic R48 reversal witness. No human packet, price model or NumPy.

Let W and S be identical through the release of the last context day.
Only the unseen target differs. Regret is relative to the better of two
registered comparators on the realized label. All numbers in the analytic
argument use exact fractions. Forecasts are checked on the original models.
"""
from fractions import Fraction as F
from math import sqrt
import unittest

from dmpm.safe_strength import State, offer, predict


LOW, HIGH = F(1, 10), F(2, 5)  # window and step90
LIMIT = F(1, 100)
CENTER = (1 + LOW**2 - (1-HIGH)**2)/2
FLOOR = CENTER**2-LOW**2


def excess(p):
    return p*p-LOW**2, (1-p)**2-(1-HIGH)**2


def context():
    return [[j, 0, int(j < 4)] for j in range(12)]


class ReversalTests(unittest.TestCase):
    def test_models_cannot_see_which_world(self):
        forecasts = {}
        for arm in ("window", "step90", "switch", "person48", "q", "adaptive"):
            values = []
            for y in (0, 1):
                h = [[[], context()], [[[0, y]], []]]
                trace = []
                loss = predict(h, arm, [.5], trace=trace)
                value = trace[0][0]
                p = value[0] if isinstance(value, tuple) else value
                self.assertAlmostEqual(loss, (p-y)**2)
                values.append(p)
            self.assertEqual(values[0], values[1])
            forecasts[arm] = values[0]
            self.assertGreater(max(excess(values[0])), LIMIT)
        self.assertAlmostEqual(forecasts["window"], float(LOW))
        self.assertAlmostEqual(forecasts["step90"], float(HIGH))

    def test_unrestricted_minimax_and_hindsight(self):
        self.assertEqual(CENTER, F(13, 40))
        self.assertEqual(FLOOR, F(153, 1600))
        self.assertEqual(excess(CENTER), (FLOOR, FLOOR))
        self.assertGreater(FLOOR, LIMIT)
        # To pass the two worlds p must satisfy incompatible cutoffs.
        self.assertLess(sqrt(LOW**2+LIMIT), 1-sqrt((1-HIGH)**2+LIMIT))
        # Hindsight may change the action after learning the target.
        self.assertEqual((excess(LOW)[0], excess(HIGH)[1]), (0, 0))
        # A convex blend reaches the minimax value. Extrapolation cannot help.
        self.assertEqual(LOW+(HIGH-LOW)*F(3, 4), CENTER)
        for j in range(-20, 61):
            p = LOW+(HIGH-LOW)*F(j, 30)
            self.assertGreaterEqual(max(excess(p)), FLOOR)
            if p < LOW or p > HIGH:
                self.assertGreater(max(excess(p)), FLOOR)

    def test_any_random_rule_has_same_obstruction(self):
        # Exact polynomial identity, valid pointwise and hence after integration
        # against ANY common predictive law independent of the hidden world:
        # (1-c) E[e0(P)] + c E[e1(P)] = floor + E[(P-c)^2].
        # Compare quadratic coefficients in increasing powers of P.
        left = (-LOW**2, 0, 1)
        right = (1-(1-HIGH)**2, -2, 1)
        self.assertEqual(tuple((1-CENTER)*a+CENTER*b for a, b in zip(left, right)),
                         (FLOOR+CENTER**2, -2*CENTER, 1))
        # Randomly choosing experts at the optimal mean pays extra variance.
        risk = [F(1, 4)*a+F(3, 4)*b for a, b in zip(excess(LOW), excess(HIGH))]
        variance = (CENTER-LOW)*(HIGH-CENTER)
        self.assertEqual(risk, [FLOOR+variance]*2)
        self.assertGreater(min(risk), FLOOR)

    def test_entire_locked_interval_is_strictly_worse_on_zero(self):
        s = State()
        s.update(context(), [.5])
        i, a, _, _ = s.components(0, [.5])
        self.assertEqual(s.w, .72)
        self.assertAlmostEqual(a, 7/18)
        # Every p in the safe region is at least lo, so its zero-label
        # excess is at least lo^2-.01 by monotonicity.
        lo = 1-sqrt((1-s.w)*(1-i)**2+s.w*(1-a)**2)
        hi = sqrt((1-s.w)*i*i+s.w*a*a)
        self.assertAlmostEqual(offer("exit48", s, 0, [.5]), lo)
        self.assertAlmostEqual(offer("hold48", s, 0, [.5]), hi)
        self.assertGreater(lo, CENTER)
        self.assertGreater(excess(lo)[0], FLOOR)
        for j in range(11):
            p = lo+(hi-lo)*j/10
            for y in (0, 1):
                self.assertLessEqual((p-y)**2, (1-s.w)*(i-y)**2+s.w*(a-y)**2+1e-14)
        # In-segment interpolation alone is insufficient for this fixed w.
        p = .5*(i+a)
        self.assertLessEqual(a, p)
        self.assertLessEqual(p, i)
        self.assertGreater(p, hi)

    def test_repeated_source_is_not_three_warmup_votes(self):
        # Three correct responses on one exercise cannot authorize the
        # account coefficient. Even target-day context arrives too late.
        h = [[[], [[7, 0, 1]]*3], [[[0, 0]], [[8, 0, 1], [9, 0, 1]]]]
        with self.assertRaises(ValueError):
            predict(h, "switch", [.5])

    def test_pointwise_protection_with_a_moving_weight_is_not_account_safety(self):
        # A change in w can concentrate the largest exposure on the worst day.
        forecasts = [(F(3, 5), F(9, 10), 0), (F(13, 20), F(1, 2), 1)]
        prior, actual, anchor = F(1, 2), F(0), F(0)
        for a, w, y in forecasts:
            p = prior+w*(a-prior)
            for b in (0, 1):
                self.assertLessEqual((p-b)**2, (1-w)*(prior-b)**2+w*(a-b)**2)
            actual += (p-y)**2/2
            anchor += (a-y)**2/2
        self.assertEqual(anchor, F("0.24125"))
        self.assertEqual(actual, F("0.2643625"))
        self.assertLess(anchor, F(1, 4))
        self.assertGreater(actual, F(1, 4))


if __name__ == "__main__":
    unittest.main()
