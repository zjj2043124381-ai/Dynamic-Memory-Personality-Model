"""R49 no-label certificates checked by direct enumeration."""
from itertools import product
import json
from math import fsum, inf, nan
from statistics import fmean
import unittest

from research.round49.certificate import certify


def _tail(values):
    # Discrete threshold representation, independent of the implementation.
    return min(t+20*fmean(max(0., x-t) for x in values) for t in values)


def _max_diff(p, b):
    return max((p-y)**2-(b-y)**2 for y in (0, 1))


def _single(a, b, p):
    return {"selective": [[[p]]], "global": [[[a]]], "equal": [[[b]]], "step90": [[[a]]]}


class CertificateTests(unittest.TestCase):
    def test_no_conflict_and_labels_not_required(self):
        data = _single(.33, .33, .33)
        data["other"] = None
        r = certify(data)
        self.assertEqual(json.loads(json.dumps(r, allow_nan=False)), r)
        self.assertEqual((r["status"], r["release"]), ("PARTIAL", "BLOCKED"))
        self.assertFalse(r["labels_used"])
        self.assertEqual(r["selective_vs_global"]["paired_cvar95"], 0.)
        self.assertEqual(r["global_vs"]["equal"]["max_lower_bound"], 0.)
        self.assertFalse(r["global_vs"]["step90"]["universal_guarantee_excluded"])

    def test_reversal_grid_and_empty_intersection(self):
        r = certify(_single(.1, .4, .325))
        q = r["global_vs"]["equal"]
        self.assertEqual((q["empty_targets"], q["accounts_with_empty"]), (1, 1))
        self.assertAlmostEqual(q["max_item_minimax"], .095625)
        self.assertEqual(len(r["alpha_global_grid"]), 21)
        # .675 is off-grid. .65 and .70 each leave a gap of .025 squared.
        self.assertIn(q["alpha"], (.65, .70))
        self.assertAlmostEqual(q["max_lower_bound"], .095)
        self.assertTrue(q["universal_guarantee_excluded"])
        self.assertEqual(r["selective_vs_global"]["targets_over_limit"], 1)

    def test_one_alpha_across_items_and_not_a_claim_of_realized_harm(self):
        data = dict(selective=[[[.325, .325]]], step90=[[[.1, .4]]],
                    **{"global": [[[.1, .4]]], "equal": [[[.4, .1]]]})
        r = certify(data)["global_vs"]["equal"]
        # Every alpha on [.4,.6] gives the same maximum; both vertices
        # clip to .4 on this plateau.
        self.assertTrue(.4 <= r["alpha"] <= .6)
        self.assertAlmostEqual(r["max_lower_bound"], (.4**2-.1**2)/2)
        self.assertEqual((r["empty_targets"], r["accounts_with_empty"]), (2, 1))
        self.assertEqual(certify(data)["global_vs"]["step90"]["empty_targets"], 0)
        # Observed outcomes 0,0 would let p=0 beat both baselines.
        for key in ("global", "equal"):
            self.assertGreater(min(data[key][0][0]), 0.)

    def test_shared_grid_across_accounts_before_fractional_tail(self):
        # The 5% tail is 2.15 accounts. Per-account maximization would be wrong.
        pairs = [(.1, .4), (.4, .1), (.2, .6)]+[(.5, .5)]*40
        tr = {k: [_single(a, b, .5)[k][0] for a, b in pairs]
              for k in _single(0., 0., 0.)}
        r = certify(tr)
        bounds = []
        for j in range(21):
            alpha = j/20
            # All possible minimizers here lie on this 0.05 probability grid.
            outcomes = [min(alpha*_max_diff(p/20, a)+(1-alpha)*_max_diff(p/20, b)
                            for p in range(21)) for a, b in pairs]
            bounds.append(_tail(outcomes))
        self.assertAlmostEqual(r["global_vs"]["equal"]["max_lower_bound"], max(bounds))
        self.assertEqual(r["accounts"], 43)
        self.assertEqual(r["global_vs"]["equal"]["accounts_with_empty"], 3)

    def test_exhaustive_labels_day_weights_repeated_topics_and_violation(self):
        ps, bs = [.4, .4, .6, .65], [.4, .4, .55, .66]
        data = {key: [[v[:3], v[3:]]] for key, v in
                (("global", bs), ("selective", ps), ("equal", ps), ("step90", bs))}
        r = certify(data)
        self.assertEqual((r["accounts"], r["days"], r["targets"]), (1, 2, 4))
        expected = []
        for labels in product((0, 1), repeat=4):
            diffs = [(p-y)**2-(b-y)**2 for p, b, y in zip(ps, bs, labels)]
            expected.append((fsum(diffs[:3])/3+diffs[3])/2)
        s = r["selective_vs_global"]
        self.assertAlmostEqual(s["max_account"], max(expected))
        self.assertAlmostEqual(s["paired_cvar95"], max(expected))
        self.assertAlmostEqual(s["max_target"], .0575)
        self.assertEqual((s["targets_over_limit"], s["accounts_over_limit"]), (1, 1))

    def test_empty_account_day_unaligned_traces_and_invalid_probabilities(self):
        with self.assertRaises(ValueError):
            certify({})
        for v in ([], [[]], [[[]]]):
            with self.assertRaises(ValueError):
                certify({key: v for key in _single(0., 0., 0.)})
        for name in _single(0., 0., 0.):
            for bad in ([[[.1]], [[.2]]], [[[.1], [.2]]], [[[.1, .2]]],
                        [[[nan]]], [[[inf]]], [[[-.2]]], [[[1.1]]], [[[".2"]]]):
                with self.subTest(name=name, value=bad), self.assertRaises(ValueError):
                    certify({**_single(.2, .3, .4), name: bad})


if __name__ == "__main__":
    unittest.main()
