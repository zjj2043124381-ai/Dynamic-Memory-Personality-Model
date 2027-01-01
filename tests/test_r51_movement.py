from itertools import product
from unittest import TestCase

from research.round51.movement import CAP, DOSE, radius, solve


class MovementTests(TestCase):
    def test_integer_grid_and_water_filling(self):
        values = [.98,.95,.9,.8,.65,.45,.32,.22]
        gain, moved, seats = solve(values)
        self.assertAlmostEqual(moved, .01, places=12)
        self.assertEqual(seats, 1)
        self.assertAlmostEqual(gain, .01*(2*.98-.01))
        for v in (values, [.8,.799]+values[-6:], [.27]*8):
            gain, moved, seats = solve(v)
            self.assertLessEqual(moved, .01+1e-14)
            self.assertLessEqual(seats,2)
            for i,j in product(range(8),repeat=2):
                if i == j:
                    continue
                for s in range(11):
                    a, b = s/1000, (10-s)/1000
                    if a <= radius(v[i]) and b <= radius(v[j]):
                        self.assertGreaterEqual(gain+1e-14,a*(2*v[i]-a)+b*(2*v[j]-b))

    def test_exhaustion_caps_and_ties(self):
        self.assertEqual(solve([.8]*3),(0.,0.,0))
        gain, moved, seats = solve([.6]*8)
        self.assertEqual(seats,2)
        self.assertAlmostEqual(gain, 2*DOSE*(1.2-DOSE))
        for v in [i/1000 for i in range(1001)]:
            h = radius(v)
            self.assertLessEqual(h,v)
            self.assertLessEqual(h*(2*(1-v)+h),CAP+1e-14)
        for bad in [[],[-1.],[float('nan')]]:
            with self.assertRaises(ValueError):
                solve(bad)
