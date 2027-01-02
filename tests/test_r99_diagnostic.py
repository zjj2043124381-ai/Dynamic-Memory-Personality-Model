"""Post-lock diagnostics use only previously scored development fixtures."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import unittest

from research.round99 import diagnostic as d


class Audit(unittest.TestCase):
    def test_polynomial_and_extreme_reliability(self):
        vals = (3., 5., 7., 9.)
        p = d.polynomial(vals)
        for z in (0., .25, .5, .9, 1.):
            exact = sum(v*z**sum(flags)*(1-z)**(2-sum(flags))
                        for v, flags in zip(vals, product((0, 1), repeat=2), strict=True))
            self.assertAlmostEqual(d.value(p, z), exact)
        with self.assertRaises(ValueError):
            d.value(p, 1.001)
        self.assertAlmostEqual(d.threshold((.25, -.5, 0)), .5)
        self.assertIsNone(d.threshold((1, -1, 0)))
        with self.assertRaises(ValueError):
            d.threshold((-.5, .5, 0))

    def test_late_only(self):
        for mode in ("repeat", "bad", "copy_cue"):
            with self.assertRaises(ValueError):
                d.integrate(mode, provisional=True)
        count, late = d.integrate("late")
        self.assertEqual(count, 1)
        _, merged = d.integrate("late", provisional=True)
        for name, vals in late.items():
            self.assertIsNone(vals["veto"]["threshold"])
            self.assertGreater(vals["veto"]["gap100"], 0)
            self.assertLess(merged[name]["veto"]["gap86"], 0)

    def test_two_exact_keys_no_interaction(self):
        count, views = d.integrate()
        self.assertEqual(count, 1)
        for name in ("dual", "sparse"):
            self.assertLess(abs(views[name]["veto"]["polynomial"][2]), 1e-12)
        self.assertGreater(abs(views["shared"]["veto"]["polynomial"][2]), 1e-6)

    def test_guard_nonidentification(self):
        r = d.uniform()
        z = r["counts"]
        self.assertEqual(z["pairs"], 24*66)
        self.assertEqual(z["targeted_slots"], z["same_gate"])
        self.assertEqual(z["suppressed"], 396)
        self.assertEqual(z["false_blocked"], 253)
        self.assertTrue(all(x < 0 for x in r["mean_guard_minus_trace"].values()))

    def test_locked_aggregates_without_running_new_seeds(self):
        payload = Path(d.__file__).with_name("results.json").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(sha256(payload).hexdigest(),
                         "246169bf43f7bdd040fa07cbc0e6b2d6bd6337cf55d0a9fb21cb28bc00d9eb67")
        r = json.loads(payload)
        self.assertEqual((r["status"], r["release"]), ("PARTIAL", "BLOCKED"))
        self.assertFalse(r["primary_pass"])
        self.assertEqual(r["checks"], 1710720)
        w = r["worlds"]["repeat"]
        self.assertTrue(all(w["gates"]["dual"].values()))
        for bank in ("sparse", "shared"):
            self.assertFalse(w["gates"][bank]["tail"])
            self.assertTrue(w["gates"][bank]["net"])
        for case in r["worlds"].values():
            for name in ("dual", "sparse", "shared"):
                self.assertEqual(case["counterfactual"][name]["read"]["focal"], 0)
                self.assertEqual(case["counterfactual"][name]["read"]["overall"], 0)
                self.assertFalse(case["loop"][name]["guard"]["net_gap"] is None)
