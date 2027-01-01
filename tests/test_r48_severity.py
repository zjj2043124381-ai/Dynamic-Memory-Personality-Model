"""R48 exploratory severity diagnostics. Synthetic inputs only."""
from copy import deepcopy
from importlib.util import find_spec
import unittest

if find_spec("numpy") is None:
    raise unittest.SkipTest("R48 severity checks require NumPy")
if find_spec("psutil") is None:
    raise unittest.SkipTest("R48 severity checks require psutil")

from research.round48.correction import COST, trial
from research.round48.severity import MASS, allocate, describe, estimate, key, learn, table_id


def sample(index, score=.002, gain=.1):
    return dict(ticket=index, bank="A", day=3, score=score, fee=COST, support=4,
                genuine=index % 2 == 0, changed=False, fixed_w=[.25+gain],
                losses=[[.25, .25, .25, .25-gain]])


class SeverityTest(unittest.TestCase):
    def test_joint_burden_shrinks_without_multiplying_marginals(self):
        data = [sample(0, .002, .1), sample(1, -.002, -.2)]
        model = learn(data)
        self.assertEqual(table_id(model), table_id(learn(reversed(data))))
        gain, bad, burden = estimate(model, -.002, 4, False)
        self.assertAlmostEqual(bad, (1+.5*MASS)/(1+MASS))
        self.assertAlmostEqual(burden, (.2+.1*MASS)/(1+MASS))
        self.assertAlmostEqual(gain, (-.2-.05*MASS)/(1+MASS)-COST)
        # No pilot evidence in the cell falls back to the whole pilot.
        gain, bad, burden = estimate(model, -.002, 15, True)
        self.assertAlmostEqual(burden, .1)
        self.assertAlmostEqual(gain, -.05-COST)
        self.assertAlmostEqual(bad, .5)
        with self.assertRaises(ValueError):
            learn([])

    def test_no_truth_or_future_in_prediction(self):
        rows = [sample(i) for i in range(5)]
        rows[2]["score"] = .2
        model = learn(rows)
        visible = [{k: r[k] for k in ("bank", "day", "ticket", "score", "support", "changed")}
                   for r in rows]
        original = deepcopy(rows)
        masks, _, _ = allocate(visible, model)
        self.assertEqual(masks["ranked"], {2: 1})
        self.assertEqual(masks["calibrated"], {0: 1})
        self.assertEqual(allocate(rows, model)[0], masks)
        self.assertEqual(original, rows)
        for r in rows:
            r["genuine"] = not r["genuine"]
            r["losses"] *= 4
        self.assertEqual(allocate(rows, model)[0], masks)

    def test_abstention_preserves_reduced_quotas_by_cell(self):
        rows = [sample(i, .002 if i < 5 else -.002) for i in range(14)]
        for r in rows[5:]:
            r["day"] += 1
        model = ((0., 0., 0., 0., 0.), {key(.002, 4, False): (0., .1, 0., 0., 0.)})
        masks, _, cap = allocate(rows, model)
        self.assertEqual(cap, 3)
        self.assertEqual(masks["abstain"], {0: 1})
        self.assertEqual(len(masks["calibrated"]), 3)
        self.assertEqual(masks["matched_uniform"], {j: .2 if j < 5 else 0. for j in range(14)})
        self.assertAlmostEqual(sum(masks["uniform"].values()), cap)
        empty = describe(rows, {}, {})
        self.assertEqual(empty["accepted"], 0.)
        self.assertIsNone(empty["severity"])
        self.assertIsNone(empty["gain_per_accept"])
        self.assertIsNone(empty["hurt_per_accept"])

    def test_denominators_and_recomputing_w(self):
        rows = [sample(0, gain=.1), sample(1, gain=-.2), sample(2)]
        result = describe(rows, {0: .5, 1: 1}, {i: (0., .5, .1) for i in range(2)})
        self.assertEqual(result["coverage"], .5)
        self.assertEqual((result["added_hurt"], result["avoided_hurt"]), (1, .5))
        self.assertAlmostEqual(result["severity"], .2+COST)
        self.assertAlmostEqual(result["corrupt_gross_burden"], .2/3)
        self.assertAlmostEqual(result["gain_per_accept"], -.1-COST)
        self.assertAlmostEqual(result["positive"]-result["burden"], result["gain"])
        self.assertAlmostEqual(result["genuine_gain"]+result["corrupt_gain"], result["gain"])

    def test_same_day_and_unavailable_label_blindness(self):
        prefix = [[], [[0, 0, 0], [1, 0, 1], [2, 1, 1]]]
        a = [prefix, [[[0, 1]], []]]
        b = [prefix, [[[0, 0]], [[3, 0, 0]]], [[[1, 0]], []]]
        first, later = [trial(h, [.4, .7], "A", 1, 0, True) for h in (a, b)]
        self.assertNotEqual(first["losses"], later["losses"])
        self.assertEqual(allocate([first], learn([first])), allocate([later], learn([first])))

    def test_support_and_score_edges(self):
        self.assertEqual(key(-COST, 5, False), (0, 0, 0))
        self.assertEqual(key(.001-COST, 6, True), (1, 1, 1))
        self.assertEqual(key(-.002-COST, 15, False), (-2, 2, 0))
