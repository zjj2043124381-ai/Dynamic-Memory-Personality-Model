from itertools import product
import unittest

from research.round57 import reanchor as r


class ReanchorTests(unittest.TestCase):
    # Constant .5 logit makes the reference and direction contrasts transparent.
    model = {"mu": .5, "weights": [0.] * 10, "table": {"unused": "window"}}
    cal = [(0, [(i, i, y) for i, y in enumerate(bits)])
           for bits in product((0, 1), repeat=5)]

    def test_calibration_uses_only_development_and_the_new_anchor(self):
        t = r.calibrate(self.cal, self.model)
        self.assertIn("dir-1", t)
        self.assertIn("dir1", t)
        self.assertNotIn("unused", t)
        # Symmetric answers at .5. Each action loses its fee plus its squared dose.
        for d in ("dir-1", "dir1"):
            pos, error, harm = t[d][0]
            self.assertAlmostEqual(pos-error*harm, -.004**2-.000025)
        with self.assertRaises(ValueError):
            r.calibrate(self.cal[:1], self.model)

    def test_first_two_free_and_only_three_distinct_keys_unlock(self):
        table = {d: [(.1, 0., 0.)]*2 for d in ("dir1", "dir-1")}
        xs = [(i, k, 0) for i, k in enumerate((0, 0, 1, 2, 3))]
        paths = r.paths(xs, self.model, table)
        self.assertTrue(all(e.p == .5 and not e.fee for e in paths["forward"][:3]))
        self.assertEqual(paths["forward"][-1].action, -1)
        self.assertEqual(paths["always_up"][-1].action, 1)
        self.assertEqual(paths["logit"][-1].p, .5)

    def test_veto_prefix_and_no_preview(self):
        table = {d: [(.1, 0., 0.), (0., 1., .1)] for d in ("dir1", "dir-1")}
        xs = [(i, i, 0) for i in range(20)]
        paths = r.paths(xs, self.model, table)
        self.assertEqual(paths["forward"][2].reason, "future")
        self.assertEqual(paths["immediate"][2].action, -1)
        self.assertEqual(paths["always_up"][3].reason, "budget")
        for n in range(2, 8):
            different = r.paths(xs[:n-1]+[(n-1, n-1, 1)], self.model, table)
            for arm in r.ARMS:
                before, after = paths[arm][n-2], different[arm][-1]
                for field in ("p", "fee", "action", "reserve"):
                    self.assertEqual(getattr(before, field), getattr(after, field))

    def test_equal_people_and_panel_lengths(self):
        rows = [(1, self.cal[0][1][:2]), (0, [(i, i, 0) for i in range(15)])]
        res = r.report(rows, self.model, {"cal": self.cal})
        self.assertEqual(res["release"], "BLOCKED")
        for name, n in (("all", 15), ("short", 9)):
            panel = res["panels"][name]
            self.assertEqual(panel["logit"]["gain"], 0.)
            up = panel["always_up"]
            self.assertEqual((up["people"], up["forecasts"], up["harmed"]), (2, n, 1))
            self.assertAlmostEqual(up["gain"], -.004046/(2*(n-1)))
            self.assertEqual(up["recipient_harmed"], 1)
            self.assertEqual(up["probe_only"], 0)
            self.assertEqual(panel["forward"]["probe_only"], 1)
            self.assertEqual(panel["forward"]["fee_flip"], 1)
            self.assertEqual(panel["forward"]["raw_harmed"], 0)
            self.assertLessEqual(up["max_reserved"], .008)
            self.assertAlmostEqual(up["raw_gain"]-up["fee"], up["gain"])
