"""Role-only events. All test fixtures are synthetic."""

import json
import math
import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None
else:
    from dmpm import contacts as c


def game(partners, actor=0):
    return [(i, actor, j, 1904, 0) for i, j in enumerate(partners)]


def mail():
    return [(0, i, i) for i in range(1, 7)] + [
        (0, 1, 7), (0, 8, 7), (0, 6, 8), (0, 5, 120*86400), (7, 7, 121*86400)]


@unittest.skipIf(np is None, "optional NumPy dependency")
class ContactsTests(unittest.TestCase):
    def test_game_file_order_does_not_control_message_order(self):
        row = {"game_id": 2, "absolute_message_index": [1, 0], "speakers": ["france", "austria"],
               "receivers": ["austria", "turkey"], "seasons": ["Fall", "Spring"],
               "years": ["1901", "1901"], "messages": ["unused"], "receiver_labels": [True]}
        self.assertEqual(c.decode(json.dumps(row).encode()), {2: [(0, 0, 6, 1901, 0), (1, 2, 0, 1901, 1)]})
        for changes in ({"seasons": ["Spring", "Fall"]}, {"absolute_message_index": [1, 1]},
                        {"absolute_message_index": [0]}, {"receivers": ["france", "turkey"]}):
            with self.assertRaises(ValueError):
                c.decode(json.dumps({**row, **changes}).encode())
        with self.assertRaises(ValueError):
            c.read_college(b"2 3 4\n")

    def test_only_prior_seconds_and_only_past_candidates(self):
        x, y, actors, days, summary = c.college_inputs(mail())
        xr, yr, _, _, _ = c.college_inputs(mail(), reverse_ties=True)
        np.testing.assert_array_equal(x[0], x[1])
        np.testing.assert_array_equal(x[:2], xr[:2])
        self.assertFalse(np.array_equal(x[2], xr[2]))
        np.testing.assert_array_equal(y[:2], [5, 6])
        np.testing.assert_array_equal(yr[:2], [5, 6])
        np.testing.assert_array_equal(days, [0, 0, 0, 120])
        self.assertEqual(set(actors), {0})
        self.assertEqual(summary["self_excluded"], 1)
        self.assertEqual(summary["tied_rows"], 2)
        self.assertEqual(x[0, 6, :].sum(), 1)
        with self.assertRaises(ValueError):
            c.college_inputs(mail()[:6])

    def test_outgoing_target_is_not_a_feature(self):
        one = c.encode(game([2, 4, 4, 2, 5]))
        two = c.encode(game([2, 4, 4, 6, 1]))
        np.testing.assert_array_equal(one[0][:4], two[0][:4])
        self.assertNotEqual(one[1][3], two[1][3])
        self.assertEqual(one[3][0], -1)
        np.testing.assert_array_equal(one[3][1:], one[1][:-1])
        self.assertFalse(np.array_equal(one[0][-1], two[0][-1]))

    def test_unseen_third_party_messages_never_change_the_clock(self):
        seq = game([1, 2, 1, 1, 4])
        ref = c.encode(seq)
        seq.insert(1, (1, 2, 3, 1904, 0))
        alt = c.encode(seq)
        for k in range(4):
            np.testing.assert_array_equal(np.delete(alt[k], 1, axis=0), ref[k])

    def test_matched_last_contact_and_counts_do_not_fix_older_history(self):
        a = c.encode(game([1, 2, 1, 2, 4]), 1)[0]
        b = c.encode(game([2, 1, 1, 2, 4]), 1)[0]
        np.testing.assert_array_equal(c.view(a, "packed")[-1], c.view(b, "packed")[-1])
        self.assertFalse(np.array_equal(c.view(a, "actual")[-1], c.view(b, "actual")[-1]))
        self.assertAlmostEqual(math.expm1(a[-1, 0, -3]), .125)
        self.assertAlmostEqual(math.expm1(b[-1, 0, -3]), .25)
        self.assertAlmostEqual(math.expm1(a[-1, 0, -4]), .25)

    def test_older_mass_matches_direct_sum(self):
        for life in (1., 8., 32., 1e20):
            actor = c.History(life)
            steps = [(0, 2), (1, 2), (0, 2), (0, 5), (0, 2), (1, 2), (1, 3)]
            for j, (side, k) in enumerate(steps):
                actor.observe(side, k, (j, 0))
            for side in (0, 1):
                ages = [j for j, step in enumerate(steps[::-1]) if step == (side, 2)]
                row = actor.features(side, 2, (8, 0))
                self.assertAlmostEqual(math.expm1(row[6]), sum(2**(-h/life) for h in ages[1:]))
                self.assertLessEqual(row[6], row[5]+1e-13)
        with self.assertRaises(ValueError):
            c.History(float("nan"))

    def test_conditioning_and_no_test_leakage(self):
        data = {1: c.encode(game([1, 3, 2, 2, 4, 5])), 2: c.encode(game([6, 2, 3]))}
        aside = {**data, 2: (data[2][0], (data[2][1]+1)%6, *data[2][2:])}
        one = c.compare(data, [1], [2])
        for key, scores in c.compare(aside, [1], [2])[2].items():
            np.testing.assert_array_equal(one[2][key], scores)
            np.testing.assert_allclose(np.exp(scores).sum(axis=1), 1.)
        for bad in ([1], [2, 2]):
            with self.assertRaises(ValueError):
                c.compare(data, [1], bad)
        with self.assertRaises(ValueError):
            c.fit(*data[1][:2], penalty=0.)

    def test_normalization_and_permutation_of_candidates(self):
        x, y, _, _ = c.encode(game([1, 2, 1, 4, 6, 3, 2, 2, 6, 4]))
        shifted = x+np.arange(len(y)).reshape(-1, 1, 1)
        b = c.fit(x, y)
        np.testing.assert_allclose(c.fit(shifted, y), b, atol=1e-9)
        np.testing.assert_allclose(c.fit(x[:, ::-1], 5-y), b, atol=1e-9)
        r = c.log_prob(np.array([[1e4, 1e4-5000, -1e4], [2., 2., 2.]]))
        self.assertTrue(np.isfinite(r).all())
        np.testing.assert_allclose(np.exp(r).sum(axis=1), 1.)

    def test_loss_chain_rule_covers_first_switch_stay(self):
        p = np.array([[.2, .5, .3]]*3)
        y = np.array([0, 1, 2])
        prev = np.array([-1, 0, 2])
        d = c.split_loss(np.log(p), y, prev)
        np.testing.assert_allclose(d.sum(axis=1), -np.log([.2, .5, .3]))
        np.testing.assert_allclose(d[0], [-math.log(.2), 0., 0.])
        np.testing.assert_allclose(d[1], [0., -math.log(.8), -math.log(.5/.8)])
        np.testing.assert_allclose(d[2], [0., -math.log(.3), 0.])
        with self.assertRaises(ValueError):
            c.split_loss(np.array([[0., -np.inf]]), np.array([0]), np.array([-1]))

    def test_matches_unconditional_forecast(self):
        x, y, late, prev = c.encode(game([3, 3, 5, 1, 2, 2, 4]))
        rng = np.random.default_rng(17)
        p = rng.dirichlet(np.ones(6), size=len(y))
        q = rng.dirichlet(np.ones(6), size=len(y))
        hybrid = p.copy()
        for i, k in enumerate(prev):
            if k < 0:
                continue
            mask = np.arange(6) != k
            hybrid[i, mask] = q[i, mask]/q[i, mask].sum()*(1-p[i, k])
        s = c.summarize({"packed": np.log(p), "both": np.log(q)}, (x, y, late, prev))
        indices = np.arange(len(y))
        expected = np.log(hybrid[indices, y]/p[indices, y]).mean()
        self.assertAlmostEqual(s["parts"]["destination"], expected)
        self.assertAlmostEqual(sum(s["parts"].values()), s["late"]["gain"])
        self.assertEqual(s["switch"]["n"]+s["first"]["n"]+s["repeat"]["n"], len(y))

    def test_college_split_and_person_weighting(self):
        data = c.college_study(mail())
        self.assertEqual((data["train"], data["test"], data["test_senders"]), (3, 1, 1))
        self.assertAlmostEqual(data["gains"]["destination"], data["loss"]["packed"]-data["combined"])
        self.assertEqual(data["gains"], data["per_sender"])
        self.assertIn("reverse_ties", data)
        with self.assertRaises(ValueError):
            c.college_study(mail()[:-2])
        with self.assertRaises(ValueError):
            c.college_study([])

    def test_ties_and_hard_cases_are_retained(self):
        x, y, late, prev = c.encode(game([1, 2, 3]))
        logs = c.log_prob(np.zeros((3, 6)))
        results = c.summarize({"packed": logs, "both": logs}, (x, y, late, prev))
        self.assertAlmostEqual(results["late"]["top"]["packed"], 1/6)
        self.assertAlmostEqual(results["late"]["brier"]["packed"], 5/6)
        self.assertEqual(results["repeat"], {"n": 0})
        self.assertEqual(results["late"]["gain"], 0.)
