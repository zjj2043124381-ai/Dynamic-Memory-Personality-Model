from unittest import TestCase

from dmpm import forward_memory as m
from research.round57 import shrink as s


def fixture(ys, groups=None):
    if groups is None:
        groups = range(len(ys))
    return [(i, k, y) for i, (k, y) in enumerate(zip(groups, ys, strict=True))]


def model():
    high = [[.001, 0., 0.], [.002, 0., 0.]]
    return {"mu": .5, "weights": [0.]*10, "table": {"dir1": high, "dir-1": high}}


class ShrinkageTests(TestCase):
    def test_prefix_and_ages(self):
        events = fixture([1, 0, 0, 0, 0, 0, 1], [0, 0, 1, 2, 3, 4, 5])
        xs = list(s.forecasts(events, .5))
        self.assertEqual(xs[0], (.5, .625, .625, .6, .6125))
        self.assertEqual(xs[1][3], .4)
        self.assertEqual(xs[-1][1:4], (1.5/8, 2.5/9, 2/9))
        self.assertEqual([x[1] for x in xs],
                         [x.p for x in m.run(events, model(), "prior_window", True)])

    def test_no_self_or_future_information(self):
        a = fixture([1, 0, 0, 1, 1, 0, 1])
        for i in range(1, len(a)):
            b = a[:i]+[(q, k+100, 1-y) for q, k, y in a[i:]]
            self.assertEqual(list(s.forecasts(a, .7))[:i], list(s.forecasts(b, .7))[:i])

    def test_fee_separation_and_equal_people(self):
        rows = [(0, fixture([0, 0])), (1, fixture([0, 1, 0, 0, 1, 0]))]
        out = s.report(rows, model())
        self.assertEqual(out["people"], 2)
        all_rows = out["panels"]["all"]["constant"]
        self.assertEqual(all_rows["raw"]["mean"], .25)
        w = m.losses(rows, {}, "window")
        self.assertAlmostEqual(all_rows["vs"]["window"]["gain"], sum(w)/2 - .25)
        self.assertEqual(all_rows["vs"]["logit"]["harmed"], 0)
        for name in s.RULES:
            first = out["panels"]["first_two"][name]["vs"]
            self.assertEqual(first["forward_charged"], first["window"])
            vs = out["panels"]["all"][name]["vs"]
            self.assertGreater(vs["forward_charged"]["gain"], vs["forward"]["gain"])

    def test_zero_fee_is_not_a_guarantee(self):
        rows = [(0, fixture([0, 0])), (1, fixture([0, 1]))]
        out = s.report(rows, model())
        account = out["prefix"]["constant"]
        self.assertEqual(account["unsafe_people"], 2)
        self.assertEqual(account["breached_people"], 1)
        self.assertEqual(account["max_pre_label"], .1875)
        self.assertEqual(account["max_realized"], .1875)
        gap = out["panels"]["all"]["constant"]["vs"]["window"]
        self.assertEqual((gap["harmed"],gap["improved"]),(1,1))
        self.assertEqual(gap["tail_excess"],.1875)

    def test_empty_panel(self):
        with self.assertRaises(ValueError):
            s.report([], model())
