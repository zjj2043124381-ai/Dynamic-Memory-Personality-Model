"""Synthetic tests of the R61 post-hoc lookup contrasts, not new human data."""
import math
import unittest

from dmpm import permission_memory as m
from research.round61 import retrieval


def model(related=0., peer=0.):
    # M has ten target intercepts, then four history terms, peer and related.
    beta = [0.]*14 + [peer, related] + [0.]*7
    return dict(scale={"M": [[.5, .5]]*11}, base={"M": beta},
                first={}, recover={"M|2|1": [.10, 8]})


def row(values, groups, key="0"):
    return ["M", 7, key, "fixture", list(values), list(groups)]


def contexts(r, mdl):
    return list(m.contexts(r, mdl, m.index([r], mdl["scale"])))


class RetrievalTests(unittest.TestCase):
    def test_interleaved_history_has_both_a_gain_and_a_sign_reversal(self):
        # A=1, B=0, predict A: keyed p=.75; one recent p=.25; remove p=.5.
        mdl = model(related=math.log(3))
        rows = [row([1, 0, y], "ABA", str(y)) for y in (1, 0)]
        self.assertEqual(contexts(rows[0], mdl), contexts(rows[1], mdl))
        for r, recent, remove in ((rows[0], .5, .1875), (rows[1], -.5, -.3125)):
            d = retrieval.report([r], mdl)["comparisons"]["PISA"]
            self.assertEqual(d["recent"]["events"], 1)
            self.assertAlmostEqual(d["recent"]["extra_loss"], recent)
            self.assertAlmostEqual(d["wrong"]["extra_loss"], recent)
            self.assertAlmostEqual(d["remove"]["extra_loss"], remove)
        both = retrieval.report(rows, mdl)["comparisons"]["M"]["recent"]
        self.assertAlmostEqual(both["extra_loss"], 0.)
        self.assertEqual((both["worse"], both["better"]), (1, 1))
        self.assertAlmostEqual(both["tail"], .5)

    def test_contiguous_keys_make_the_recent_comparison_uninformative(self):
        mdl = model(related=math.log(3))
        # Within B the entire B history is always the most recent prefix suffix.
        r = row([0, 0, 1, 1, 1], "AABBB")
        z = retrieval.report([r], mdl)["comparisons"]["M"]
        self.assertEqual({w["events"] for w in z.values()}, {2})
        self.assertAlmostEqual(z["recent"]["extra_loss"], 0.)
        self.assertAlmostEqual(z["wrong"]["extra_loss"], .5)
        self.assertAlmostEqual(z["remove"]["extra_loss"], .1875)

    def test_no_key_and_incomplete_comparators_never_backfill(self):
        mdl = model()
        r = row([1, 0, 1, 1], "ABAA")
        a, _, last = contexts(r, mdl)
        for alt in ("wrong", "recent", "remove"):
            self.assertEqual(retrieval.retrieve(a, [1.], "A", "B", alt), a)
        self.assertEqual(last.same, 2)
        self.assertIsNone(retrieval.retrieve(last, [1., -1., 1.], "ABA", "A", "wrong"))
        # At the last target only one off-key response is available. Drop this
        # position from every contrast, even those which could have been scored.
        parts = retrieval.report([r], mdl)["comparisons"]["M"]
        self.assertEqual([parts[k]["events"] for k in ("wrong", "remove", "recent")], [1]*3)
        for keys in ("AAA", "ABC"):
            self.assertEqual(retrieval.report([row([1, 1, 0], keys)], mdl)["comparisons"], {})
        with self.assertRaises(ValueError):
            retrieval.retrieve(last, [1., -1., 1., 1.], "ABAA", "A", "recent")
        with self.assertRaises(ValueError):
            retrieval.retrieve(last, [1., -1., 1.], "AB", "A", "wrong")

    def test_wrong_selector_uses_last_k_unrelated_and_preserves_other_channels(self):
        r = row([1, 1, 0, 1, 0, 1], "ABACDA")
        c = contexts(r, model())[-1]
        history = [1., 1., -1., 1., -1.]
        self.assertEqual(c.same, 2)
        # Last two non-A values are +1,-1; first two would be +1,+1.
        for mode in ("wrong", "recent"):
            d = retrieval.retrieve(c, history, "ABACD", "A", mode)
            self.assertEqual(d, c._replace(related=0.))
        self.assertEqual(retrieval.retrieve(c, history, "ABACD", "A", "remove"),
                         c._replace(related=0., same=0))

    def test_foreign_cache_invariance_is_not_same_namespace_integrity(self):
        mdl = model(peer=2.)
        r = row([1, 0], "AB")
        summary = retrieval.report([r], mdl)
        self.assertEqual((summary["forecasts"], summary["identical"], summary["foreign_keys"]),
                         (1, 1, 4096))
        cache = m.index([r], mdl["scale"])
        baseline = next(m.contexts(r, mdl, cache))
        cache.update({("R", 7, 0): [4., 4], ("M", 8, 0): [4., 4], ("M", 7, 1): [4., 4]})
        self.assertEqual(next(m.contexts(r, mdl, cache)), baseline)
        # A matching cell can still move the forecast in the wrong direction.
        cache["M", 7, 0] = [4., 4]
        changed = next(m.contexts(r, mdl, cache))
        self.assertTrue(changed.permitted)
        self.assertAlmostEqual(changed.peer, 3/13)
        self.assertGreater(m.predict(changed, mdl)**2, m.predict(baseline, mdl)**2)
        with self.assertRaises(ValueError):
            m.index([r, r], mdl["scale"])

    def test_repair_and_new_damage_are_person_level_net_transitions(self):
        # Three successful returns save 3*419.7975 micro, enough to offset a
        # first loss of 1231.44. Two successes and one failure are insufficient.
        seqs = [[1, 0, 1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 1, 0, 1, 0],
                [1, 0, 1, 1, 1, 0, 1, 1], [1]*8] + [[1]*8]*12
        rows = [row(values, "ABCDEFGH", f"{i:02d}") for i, values in enumerate(seqs)]
        self.assertEqual(len(m.roster(rows)), 4)
        report = retrieval.report(rows, model())
        self.assertEqual(report["first_to_dynamic"],
                         dict(loss_to_ok=1, loss_to_loss=1, ok_to_loss=1, ok_to_ok=1))
        # There is no keyed repetition. Net repair cannot be credited to retrieval.
        self.assertEqual(report["comparisons"], {})
        self.assertEqual(report["identical"], 16*7)

    def test_person_weighting_does_not_pool_events(self):
        s = retrieval.summarize([[.3], [-.2, -.2, -.2]])
        self.assertEqual((s["people"], s["events"]), (2, 4))
        self.assertAlmostEqual(s["extra_loss"], .05)
        self.assertAlmostEqual(s["tail"], .3)
        self.assertEqual(retrieval.summarize([]), {"people": 0})
