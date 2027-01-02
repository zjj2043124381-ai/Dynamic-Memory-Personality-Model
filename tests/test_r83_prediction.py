from unittest import TestCase
from copy import deepcopy

from research.round83 import model as m


def fixture(tag, start, size=8):
    return [[s, f"row-{s}-{i}", tag, float(i-3+s/8), int((s+i+int(i>3)) % 3 == 0)]
            for s in range(start, start+size) for i in range(1 if s % 4 == 0 else 9)]


class Boundary(TestCase):
    def test_interval(self):
        for i in range(1, 100):
            p = i/100
            self.assertEqual(m.interval(p, 0), (p, p))
            for x in m.interval(p):
                self.assertTrue(all((x-y)**2-(p-y)**2 <= .008+1e-12 for y in (0, 1)))
        for p in (0., 1., float("nan")):
            with self.assertRaises(ValueError):
                m.interval(p)

    def test_envelope(self):
        for p in (.01, .17, .4, .61, .74, .97):
            for q in (.02, .168, .4, .607, .86, .967):
                ideal, lo, hi = m.boundary(p, q)
                self.assertEqual(ideal <= .008, lo <= hi)
                for x in (m.decide("dual", p, q, (.02, .9)), m.decide("midpoint", p, q)):
                    self.assertLessEqual(max((x-y)**2-(p-y)**2 for y in (0,1)), .008+1e-12)
                    if hi < lo:
                        self.assertGreater(max((x-y)**2-(q-y)**2 for y in (0,1)), .008)
                    else:
                        self.assertTrue(lo <= x <= hi)
                self.assertEqual(m.boundary(p,q), m.boundary(q,p))

    def test_expensive_agreement(self):
        self.assertAlmostEqual(m.boundary(.8, .2)[0], .21)
        self.assertEqual(m.decide("learned", .8, .2, (0., 1.)), .8)
        self.assertLess(m.decide("dual", .8, .2, (0., 1.)), .8)
        self.assertEqual(m.decide("single", .8, .2, (0., 1.)), .8)

    def test_separate_calibration(self):
        self.assertEqual(m.calibration([]), [0., 0.])
        self.assertEqual(m.calibration([(.2,.9,1),(.6,.4,1)]), [0., 1.])
        self.assertAlmostEqual(m.calibration([(.5,.4,0)])[0], 5/6)
        self.assertRaises(ValueError, m.decide, "dual", .4, .6)


class Eligibility(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = fixture("fit", 1)+fixture("cal", 9, 3)
        cls.rows = fixture("test", 12, 5)
        cls.model = m.fit(cls.dev)

    def test_workers_independent(self):
        for k in m.ARMS:
            self.assertEqual(m.fit(self.dev, k), m.subset(self.model,k))
            self.assertEqual(len(m.losses(self.rows, self.model[k], k)), len(self.rows))

    def test_target_separation(self):
        for k, h in self.model.items():
            self.assertRaises(ValueError, m.forecast, self.rows, h, k)
            self.assertEqual(m.predict(self.rows,h,k), m.predict([r[:4] for r in self.rows],h,k))
            self.assertEqual(m.predict(self.rows,h,k),
                             m.predict([r[:4]+[1-r[-1]] for r in self.rows],h,k))

    def test_no_identity_features(self):
        for k, h in self.model.items():
            a = m.predict(self.rows,h,k)
            b = m.predict([[r[0],str(i)]+r[2:] for i,r in enumerate(self.rows)],h,k)
            self.assertEqual(a,b)
            self.assertEqual(a,m.predict(self.rows[::-1],h,k)[::-1])

    def test_early_clock_and_peers(self):
        changed = deepcopy(self.rows)
        changed[3][3] += 8
        for k in ("prior","logit","spline","peer"):
            a, b = [m.predict(rows,self.model[k],k) for rows in (self.rows,changed)]
            if k in ("peer", "prior"):
                self.assertEqual(a[3], b[3])
            if k == "peer":
                self.assertNotEqual(a[4], b[4])
            else:
                self.assertEqual(a[4], b[4])

    def test_no_fit_leak(self):
        x = deepcopy(self.dev)
        for r in x:
            if r[2] == "cal":
                r[4] ^= 1
        fitted = m.fit(x)
        for k in m.ARMS:
            self.assertEqual({a:v for a,v in fitted[k].items() if a != "weights"},
                             {a:v for a,v in self.model[k].items() if a != "weights"})
        self.assertNotEqual(fitted["dual"]["weights"], self.model["dual"]["weights"])

    def test_invalid(self):
        self.assertRaises(ValueError,m.fit,self.rows)
        self.assertRaises(ValueError,m.fit,self.dev+self.dev)
        self.assertRaises(ValueError,m.fit,self.dev,"typo")
        self.assertRaises(ValueError,m.predict,self.rows[:1],self.model["sham"],"sham")
        self.assertRaises(ValueError,m.losses,self.dev,self.model["logit"],"logit")
