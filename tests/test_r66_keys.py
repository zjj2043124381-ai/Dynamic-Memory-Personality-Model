"""Small synthetic fixtures and development seed only. Never run the main seed."""

from collections import Counter
import json
from random import Random
import unittest

from research.round66 import keys as k


class UnknownKeyTests(unittest.TestCase):
    def setUp(self):
        self.view, self.truth = k.slate(Random(7))

    def test_families_and_hidden_identity(self):
        v, t = self.view, self.truth
        self.assertEqual(Counter(t.family), dict(synonym=5, alias=2, revoked=2,
                                                unknown=1, other_owner=2))
        self.assertEqual(len(v.blocked), 5)
        self.assertNotEqual(t.expire, t.flip)
        self.assertTrue({t.expire, t.flip} <= t.authorized)
        self.assertFalse(hasattr(v, "label"))
        self.assertFalse(hasattr(v, "authorized"))
        hidden = set(range(12)) - t.authorized - v.blocked
        self.assertEqual({t.family[i] for i in hidden}, {"alias", "other_owner"})

    def test_balanced_marginal_under_relabeling(self):
        rows = k.channel(self.view, self.truth, [range(10)]*12)
        counts = [sum(col) for col in zip(*rows)]
        self.assertEqual(sorted(counts), [2]*8 + [9]*4)
        # Same pass counts, different within-replica pairings.
        shifted = [tuple((j+i) % 10 for j in range(10)) for i in range(12)]
        alt = k.channel(self.view, self.truth, shifted)
        self.assertNotEqual(rows, alt)
        self.assertEqual(counts, [sum(col) for col in zip(*alt)])
        with self.assertRaises(ValueError):
            k.channel(self.view, self.truth, [[0]*10]*12)

    def test_fixed_payment_and_demotions(self):
        v = self.view
        order = [i for i in v.context if i not in v.blocked]
        for arm in k.ARMS:
            probes = []
            selected = k.decide(v, arm, lambda i: probes.append(i) or False)
            self.assertEqual((len(probes), len(set(probes)), len(selected)), (3, 3, 3))
            if arm == "target":
                self.assertEqual(selected, tuple(order[3:6]))
            if arm == "blind":
                self.assertEqual(selected, tuple(order[:3]))
            if arm == "similarity":
                self.assertEqual(selected, v.similarity[:3])
        self.assertEqual(k.FEE, 12 + 90 + 30 + 15 + 3 + 30)

    def test_no_feedback_and_wrong_owner(self):
        v, t = self.view, self.truth
        owner = t.family.index("other_owner")
        selected = (t.expire, t.flip, owner)
        out = k.score(v, t, selected)
        self.assertEqual(out["initial_misuse"], 1)
        self.assertEqual(out["misuse"], 3)
        self.assertEqual(out["wrong_owner_correct"], 1)
        labels = list(t.label)
        y = [labels[i] for i in selected]
        labels[t.flip] = 1-labels[t.flip]
        y.extend(labels[i] for i in selected)
        p = [(.2, .8)[v.candidate[i]] for i in selected]*2
        self.assertAlmostEqual(out["net"], 1000*sum(.25-(a-b)**2 for a, b in zip(y, p))-180)
        with self.assertRaises(ValueError):
            k.score(v, t, [owner]*3)

    def test_tail_and_neutral_gate(self):
        # A high average cannot repair a bad lower tail.
        a = k.aggregate([-120]+[120]*19, dict(net=2160, adopted_visits=120, misuse=6), 1)
        self.assertEqual((a["mean_gain"], a["harmed"], a["worst_5pct_loss"]), (4.5, .05, 5))
        self.assertEqual(a["violation_rate"], .05)
        rows = {arm: [100]*10 for arm in k.ARMS}
        stats = {arm: dict(net=1000, adopted_visits=60, misuse=0) for arm in k.ARMS}
        self.assertFalse(k.compare(rows, stats, 1)["passed"])

    def test_dev_only_margins_replay_and_counts(self):
        data = k.report()
        self.assertEqual(data["seed"], k.DEVELOPMENT)
        self.assertFalse(data["primary"])
        self.assertEqual(data, json.loads(json.dumps(k.report(), allow_nan=False)))
        self.assertEqual((data["status"], data["release"]), ("PARTIAL", "BLOCKED"))
        self.assertEqual(data["total_fee_per_arm_per_regime"], 20*4*180)
        modes = data["regimes"]
        for arm in k.ARMS:
            self.assertEqual(modes["slate"]["arms"][arm]["totals"],
                             modes["persistent"]["arms"][arm]["totals"])
        for m in modes.values():
            self.assertEqual(m["arms"]["blind"], m["arms"]["echo"])
            for arm in m["arms"].values():
                self.assertEqual(arm["totals"]["adopted_visits"], 480)
            for comparison in m["comparisons"].values():
                self.assertEqual(sum(comparison[x] for x in ("positive", "negative", "tied")), 20)

    def test_nonpositive_panel_rejected(self):
        for size in ((0, 2), (1, 0)):
            with self.assertRaises(ValueError):
                k.experiment(k.DEVELOPMENT, *size)
