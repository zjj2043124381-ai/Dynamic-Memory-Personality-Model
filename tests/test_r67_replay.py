"""Synthetic exact references. No production scorer or private packet."""
from copy import deepcopy
from math import sqrt
from unittest import TestCase

from research.round67 import replay as r


A, B, C = [0, 0, -1, 0], [0, 0, -1, 1], [0, 1, -1, 0]


def packet(*pairs):
    return dict(schema="r66-frozen-v1", stage="validation",
                rows=[[i, str(i), "recover", old, targets] for i, (old, targets) in enumerate(pairs)])


def heads():
    models = {}
    for arm in r.ARMS:
        name = arm if arm in ("logit", "pooled") else "memory"
        width = 1 if name == "pooled" else 5
        fine = dict(arm=name, frozen=True, keys=[A, B], offset=[0., 0.] if name == "logit" else [.5, .5],
                    prior=[.5, .5], beta=[0.]*width)
        models[arm] = dict(arm=arm, fine=fine)
        if arm in ("mix", "mix_cap"):
            models[arm]["coarse"] = dict(fine, keys=[A], prior=[.5], offset=[.8])
    return models


class ReplayTests(TestCase):
    def test_mixtures_collapse_before_scanning_and_short_freeze(self):
        model = heads()
        for arm in ("mix", "mix_cap"):
            model[arm]["coarse"]["beta"] = [0., 0., 0., 0., .1]
        old = [[A, 1], [B, 1], [C, 1], [C, 1]]
        scores, _ = r.report(packet((old, [[B, 0]]), (old+[[C, 1]], [[B, 0]])), model)
        for i in range(2):
            self.assertAlmostEqual(scores["mix"][i], ((.5+.8+.1/4)/2)**2)
        self.assertEqual(scores["mix_cap"], [.25, .504**2])
        self.assertEqual(scores["shift"], [.25, .496**2])

    def test_sparse_closure_when_conflicted_or_only_one_observation(self):
        model = heads()
        for arm in ("selective", "memory", "sparse", "off"):
            model[arm]["fine"]["beta"][-1] = .2
        pairs = [([[A, y] for y in values]+[[C, 1]]*(5-len(values)), [[A, 0]])
                 for values in ([1], [1, 1], [1, 1, 0], [0, 0, 1])]
        scores, _ = r.report(packet(*pairs), model)
        expected = [.5+.1/3-.004, .55, .5+.1/5-.004, .5-.1/5+.004]
        for i, p in enumerate(expected):
            self.assertAlmostEqual(scores["selective"][i], p**2)
        self.assertEqual(scores["selective"], scores["sparse"])
        self.assertEqual(scores["off"], [.25]*4)

    def test_intercept_is_capped_after_joint_change(self):
        model = heads()
        h = model["selective"]["fine"]
        h["offset"] = [.5, .54]
        h["beta"][-1] = .03
        # One exact event adds .005. Closing its channel removes .005.
        # The domain correction is +.005. Separately capping would differ.
        row = ([[A, 1]]+[[C, 0]]*4, [[A, 0]])
        scores, _ = r.report(packet(row), model)
        self.assertAlmostEqual(scores["selective"][0], .505**2)

    def test_mixture_and_clipping_unknown_key(self):
        model = heads()
        model["shift"]["fine"]["offset"][0] = .001
        scores, _ = r.report(packet(([[B, 0]]*5, [[A, 0]]), ([], [[C, 0]])), model)
        self.assertEqual(scores["shift"][0], .01**2)
        for arm in r.ARMS:
            self.assertAlmostEqual(scores[arm][1], .25)

    def test_workbook_prefix_persists_but_reordering_changes_veto(self):
        model = heads()
        model["selective"]["fine"]["offset"][1] = .58
        old = [[C, 0]]*5
        series = [[A, 0], [A, 0], [A, 1], [A, 1], [A, 1]]
        forward, h = r.report(packet((old, series)), model)
        reverse, clear = r.report(packet((old, series[::-1])), model)
        self.assertEqual(forward, reverse)
        self.assertEqual(h, dict(memory=1, logit=1, pooled=1, any=1))
        self.assertEqual(clear, dict(memory=0, logit=0, pooled=0, any=0))
        self.assertLess(forward["selective"][0], forward["memory"][0])

    def test_prefix_tolerance_and_union(self):
        for delta, count in ((0., 0), (4e-13, 0), (2e-12, 1)):
            model = heads()
            model["pooled"]["fine"]["offset"][0] = sqrt(.25-.008-delta)
            _, breach = r.report(packet(([], [[A, 0]])), model)
            self.assertEqual(breach, dict(memory=0, pooled=count, logit=0, any=count))

    def test_unordered_history_and_identity_independence(self):
        model = heads()
        for arm, spec in model.items():
            spec["fine"]["beta"] = [.2]*len(spec["fine"]["beta"])
            spec["fine"]["prior"][0] = .27
        old = [[A, 0], [B, 1], [A, 1], [C, 0], [C, 1]]
        data = packet((old, [[A, 1], [C, 0]]))
        original = r.report(data, model)
        old.reverse()
        data["rows"][0][:2] = [object(), object()]
        self.assertEqual(original, r.report(data, model))

    def test_schema_and_compare(self):
        model = heads()
        data = packet(([], [[A, 1]]), ([], [[A, 0]]))
        result = r.report(data, model)
        scores, breaches = deepcopy(result)
        self.assertEqual(max(r.compare(result, scores, breaches).values()), 0)
        for invalid in (dict(data, stage="test"), dict(data, counts={"scored": 1}),
                        packet(([], [])), packet(([], [[A, False]]))):
            with self.assertRaises(ValueError):
                r.report(invalid, model)
        with self.assertRaises(ValueError):
            r.compare(result, scores, dict(breaches, any=False))
        for delta in (.01, float("nan")):
            scores["mix_cap"][0] = delta
            with self.assertRaises(ValueError):
                r.compare(result, scores, breaches)
        model["mix"]["coarse"]["keys"] = [B]
        with self.assertRaises(ValueError):
            r.report(data, model)
