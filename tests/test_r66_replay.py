"""Independent hand cases for frozen R66 replay. Synthetic only."""
from copy import deepcopy
from math import log, sqrt
from unittest import TestCase

from research.round66 import replay as r


A = [0, 1, -1, 0]
B = [0, 1, -1, 1]
C = [0, 2, -1, 0]
D = [1, 3, -1, 0]


def heads(offset=.5):
    result = {}
    for k, size in zip(r.ARMS, (5, 5, 1, 2, 1, 1), strict=True):
        bias = log(offset/(1-offset)) if k == "logit" else offset
        result[k] = dict(arm=k, frozen=True, keys=[A], prior=[.5], offset=[bias], beta=[0.]*size)
    return result


def packet(people):
    return dict(schema="r66-frozen-v1", stage="test",
                rows=[[0, str(i), "test", old, target]
                      for i, (old, target) in enumerate(people)])


class ReplayTests(TestCase):
    def test_hand_reconstruction_cross_subject_and_cognition(self):
        models = heads()
        for name in r.ARMS:
            models[name]["beta"] = [.2]*len(models[name]["beta"])
            models[name]["prior"][0] = .25
        old = [[A, 1], [A, 0], [B, 1], [C, 0], [D, 1]]
        scored = packet([(old, [[A, 0]])])
        y, _ = r.report(scored, models)
        # Residual sums are +1 overall, +.5 in subject, +1 in domain,
        # +.5 in cognitive category across subjects, +.5 in the exact alias.
        x = [1/13, .5/8, 1/6, .5/7, .5/4]
        for name, inputs in (("memory", x), ("pooled", x[:1]), ("subject", x[:2]),
                             ("alias", x[-1:]), ("equal", [sum(x)/5])):
            self.assertAlmostEqual(y[name][0], (.5+.2*sum(inputs))**2)
        from math import exp
        self.assertAlmostEqual(y["logit"][0], (1+exp(-.2*sum(x)))**-2)

    def test_known_unseen_labels_and_clipped_logit(self):
        models = heads(.25)
        models["logit"]["offset"] = [1e3]
        models["memory"]["offset"] = [-10.]
        packet0 = packet([([], [[D, 0]]), ([], [[A, 1], [A, 0]]), ([], [[A, 1]])])
        scores, _ = r.report(packet0, models)
        for k in r.ARMS:
            self.assertEqual(scores[k][0], .25)
        self.assertEqual(scores["alias"][1:], [.3125, .5625])
        self.assertAlmostEqual(scores["memory"][2], .99**2)
        self.assertAlmostEqual(scores["logit"][2], .01**2)
        self.assertAlmostEqual(scores["logit"][1], scores["memory"][1])

    def test_breach_counts_each_pupil_once_and_survives_recovery(self):
        models = heads(.5)
        models["memory"]["offset"] = [.51]
        models["subject"]["offset"] = [.51]
        early = [[A,0], [A,0], [A,1], [A,1], [A,1]]
        late = early[::-1]
        first, hit = r.report(packet([([], early)]), models)
        last, clear = r.report(packet([([], late)]), models)
        self.assertEqual(first, last)
        self.assertEqual(hit, dict(logit=1, pooled=1, subject=0, any=1))
        self.assertEqual(clear, dict(logit=0, pooled=0, subject=0, any=0))
        self.assertLess(first["memory"][0], first["pooled"][0])
        _, combined = r.report(packet([([], early), ([], late), ([], early)]), models)
        self.assertEqual(combined, dict(logit=2, pooled=2, subject=0, any=2))

    def test_cumulative_limit_is_not_a_mean_or_resetting_balance(self):
        models = heads()
        models["memory"]["offset"] = [.503]
        _, hit = r.report(packet([([], [[A,0]]*3)]), models)
        self.assertEqual(hit["any"], 1)
        _, early_credit = r.report(packet([([], [[A,1]]+[[A,0]]*3)]), models)
        self.assertEqual(early_credit["any"], 0)

    def test_threshold_tolerance(self):
        for d, count in ((0., 0), (5e-13, 0), (3e-12, 1)):
            models = heads(.5)
            models["pooled"]["offset"] = [sqrt(.25-.008-d)]
            _, hits = r.report(packet([([], [[A, 0]])]), models)
            self.assertEqual(hits, dict(logit=0, pooled=count, subject=0, any=count))

    def test_input_validation_and_identity_independence(self):
        raw = packet([([], [[A,1]])])
        models = heads()
        expected = r.report(raw, models)
        raw["rows"][0][:2] = [object(), object()]
        self.assertEqual(expected, r.report(raw, models))
        for bad in (dict(raw, stage="dev"), dict(raw, counts={"scored": True}),
                    dict(raw, counts={"forecasts": 0}), packet([([], [])]),
                    packet([([], [[A,True]])]), packet([([[[0,1,2,3],1]], [[A,1]])])):
            with self.assertRaises(ValueError):
                r.report(bad, models)
        for change in (dict(beta=[0.]), dict(prior=[0.]), dict(offset=[float("nan")]),
                       dict(arm="pooled"), dict(frozen=False)):
            wrong = dict(models, memory=dict(models["memory"], **change))
            with self.assertRaises(ValueError):
                r.report(raw, wrong)

    def test_error_localization_without_disclosing_individual_values(self):
        replayed = r.report(packet([([], [[A, 1]]), ([], [[B, 1]])]), heads(.15))
        scores, counts = deepcopy(replayed)
        scores["pooled"][0] += 5e-13
        self.assertLessEqual(r.compare(replayed, scores, counts)["pooled"], 1e-12)
        with self.assertRaisesRegex(ValueError, "prefix count differs for any"):
            r.compare(replayed, scores, dict(counts, any=False))
        scores["alias"].reverse()
        with self.assertRaisesRegex(ValueError, "alias differs for 2"):
            r.compare(replayed, scores, counts)
        with self.assertRaisesRegex(ValueError, "invalid Brier for logit"):
            r.compare(replayed, dict(scores, logit=[float("nan"), .2]), counts)
