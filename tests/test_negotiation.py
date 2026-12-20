"""Synthetic negotiation tests. No original messages or surveys."""

import copy
import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    from dmpm import negotiation as n


def fixture():
    def msg(who, text, i):
        return {"speaker": who, "id": str(i), "reply-to": str(i-1),
                "text": text, "meta": {"speaker_internal_id": who}}
    logs = [msg("x", "What about water?", 0), msg("y", "I need all the wood", 1),
            msg("x", "Submit-Deal", 2), msg("y", "Accept-Deal", 3)]
    logs[2]["meta"].update(issue2youget={"Food": 0, "Water": 1, "Firewood": 3},
                           issue2theyget={"Food": 3, "Water": 2, "Firewood": 0})
    info = {"x": {"value2issue": {"High": "Food", "Medium": "Water", "Low": "Firewood"}},
            "y": {"value2issue": {"High": "Firewood", "Medium": "Food", "Low": "Water"}}}
    return logs, info, {"x": 3, "y": 7}


@unittest.skipIf(np is None, "optional NumPy dependency")
class NegotiationTests(unittest.TestCase):
    def test_first_reply_only(self):
        logs, info, ids = fixture()
        expected = n.example(logs, info, ids)
        logs[3]["text"] = "Reject-Deal"
        logs.extend(copy.deepcopy(logs))
        logs[-1]["text"] = "Accept-Deal"
        info["x"]["outcomes"] = {"points_scored": 200}
        got = n.example(logs, info, ids)
        self.assertEqual(got[2], 0)
        self.assertEqual(expected[2], 1)
        self.assertEqual(expected[:2]+expected[3:], got[:2]+got[3:])
        self.assertEqual(expected[:2], (3, 7))
        self.assertEqual(len(got[7]), 2)
        self.assertEqual(got[4], [3, 2, 0])
        logs[3]["text"] = "Walk-Away"
        self.assertEqual(n.example(logs, info, ids)[2], 0)

    def test_bad_link_and_allocation(self):
        logs, info, ids = fixture()
        self.assertIsNone(n.example(logs[:2], info, ids))
        logs[3]["reply-to"] = "0"
        with self.assertRaises(ValueError):
            n.example(logs, info, ids)
        logs[3]["reply-to"] = "2"
        logs[2]["meta"]["issue2theyget"]["Water"] = 1
        with self.assertRaises(ValueError):
            n.example(logs, info, ids)
        with self.assertRaises(ValueError):
            n.read_release(b"not the published edition")

    def test_own_clock_ignores_other_speaker(self):
        history = [(1, *n.encode("yes")), (0, *n.encode("water")), (1, *n.encode("no"))]
        x = n.aggregate(history, 1, "recent")
        self.assertAlmostEqual(x[1], 1/(1+2**.5))
        self.assertAlmostEqual(x[2], 1-x[1])
        self.assertEqual(x[5], 0)
        np.testing.assert_allclose(x, n.aggregate(history[::-1], 1, "reverse"))
        np.testing.assert_allclose(x, n.aggregate(history[::2], 1, "recent"))
        self.assertEqual(n.aggregate([], 0, "mean").sum(), 0)

    def test_fixed_tags_are_presence_not_repetition(self):
        size, tags = n.encode("OK, two meals? OK")
        self.assertEqual(size, 4)
        self.assertEqual(tags, 1+2+16+128)
        self.assertEqual(n.encode("15")[1], 128)
        self.assertEqual(n.encode("I'd prefer firewood")[1], 64+256)

    def test_visible_views_ignore_assigned_priorities(self):
        base = n.example(*fixture())
        altered = list(base)
        altered[5:7] = ([3, 4, 5], [3, 4, 5])
        views = n.matrix([base, altered])
        for mode, x in views.items():
            if mode.startswith("priority"):
                self.assertFalse(np.array_equal(x[0], x[1]))
            else:
                np.testing.assert_array_equal(x[0], x[1])

    def test_last_feature_fixed_between_earlier_history_views(self):
        row = n.example(*fixture())
        row[-1].extend([(1, *n.encode("maybe")), (1, *n.encode("yes"))])
        x = n.matrix([row])
        length = x["last"].shape[1]
        for mode in ("recent", "mean"):
            np.testing.assert_array_equal(x["last"], x["last_and_older_"+mode][:, :length])
        self.assertFalse(np.array_equal(x["last_and_older_mean"], x["last_and_older_recent"]))
        self.assertEqual(x["mean"].shape[1]-x["masked_mean"].shape[1], 4)

    def test_fold_disjointness_with_role_swap(self):
        people = np.asarray([(i, (i+1) % 67) for i in range(67)]+[(1, 0), (0, 1)])
        count = np.zeros(len(people))
        for tr, te in n.folds(people):
            count += te
            self.assertFalse(set(people[tr].ravel()) & set(people[te].ravel()))
            self.assertEqual(te[0], te[-2])
            self.assertEqual(te[0], te[-1])
        np.testing.assert_array_equal(count, np.ones(len(people)))

    def test_constant_predicts_training_rate_and_not_test_labels(self):
        x = np.ones((8, 1))
        y = np.array([1., 1., 1., 0., 0., 0., 0., 0.])
        train = np.arange(8) < 4
        z = n.predict(x, y, train, ~train, 20)
        np.testing.assert_allclose(z, np.log(3.))
        y[~train] = 1
        np.testing.assert_allclose(z, n.predict(x, y, train, ~train, 20))
        np.testing.assert_allclose(z, n.predict(x, y, train, ~train, 20, np.full(8, .5)))
        with self.assertRaises(ValueError):
            n.predict(x, y, train, ~train, 0)
        with self.assertRaises(ValueError):
            n.predict(x, y, train, ~train, 20, np.zeros(8))

    def test_variance_counts_each_overlapping_pair_only_once(self):
        people = np.array([(0, 1), (1, 0), (1, 2), (2, 3), (4, 5)])
        v = np.array([2., 1., 0., 2., 1.])
        centered = v - v.mean()
        total = sum(x*y for i, x in enumerate(centered) for j, y in enumerate(centered)
                    if set(people[i]) & set(people[j]))
        self.assertAlmostEqual(n.contrast(v, people)["variance"], total / len(v)**2)

    def test_weighted_analysis_reproducible(self):
        rows = []
        base = n.example(*fixture())
        for j in range(80):
            rows.append((j, (j+1) % 80, int(j%3 != 0), *base[3:]))
        a = n.reweight_people(rows, 2)
        self.assertEqual(a, n.reweight_people(rows, 2))
        self.assertAlmostEqual(a["quantiles"][1], 0)
        with self.assertRaises(ValueError):
            n.reweight_people(rows, 1)
