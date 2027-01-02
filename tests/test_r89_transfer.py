"""R89 synthetic challenge tests. No public-use response files needed."""
import unittest

import numpy as np

from research.round89 import data, model, replay, audit


def make():
    names = np.arange(40)
    people = np.repeat(names, 4)
    family = np.tile(np.arange(4), 40)
    h_person = np.repeat(names, 6)
    h_family = np.tile([4, 4, 5, 6, 7, 7], 40)
    y = ((people+family*3) % 5 < 3).astype(int)
    history = ((h_person+2*h_family) % 7 > 2).astype(int)
    d = data.Data(names//4, np.array(["XX"]*40), (names//4) % 5,
                  people, family, family % 2, family % 2, family % 2, y,
                  h_person, h_family, h_family % 2, history, family < 2)
    graph = {k: {k, (k+2) % 4, k+4} for k in range(4)}
    return d, graph


class R89Tests(unittest.TestCase):
    def setUp(self):
        self.d, self.graph = make()

    def test_alias_is_not_a_family(self):
        entries = [
            ("12345", 0, "a", 0, 2, {"one"}),
            ("12345", 1, "a", 1, 2, {"two"}),
            ("88888", 0, "b", 2, 1, {"three"}),
            ("99999", 2, "c", 3, 1, {"four"}),
            ("99990", 3, "d", 4, 5, {"five"})]
        links, out = data.relations(entries)
        self.assertEqual(out["components"], [4])
        self.assertEqual(out["ambiguous_numeric"], 1)
        self.assertEqual(out["family_numeric_changes"], 1)
        self.assertEqual(links["12345"], {"12345", "88888"})
        self.assertEqual(links["99990"], {"99990", "99999"})
        for a in links:
            self.assertTrue(all(a in links[b] for b in links[a]))

    def test_approximate_label(self):
        words = set("abcde")
        relation, info = data.relations([("12345", 0, 0, 0, 0, words),
                                         ("54321", 1, 1, 1, 1, set("abcdf"))])
        self.assertIn("12345", relation["54321"])
        self.assertEqual(info["edges"]["label"], 1)

    def test_fractional_repeats(self):
        n, hits = model.history(self.d, {6})
        self.assertTrue(np.all(n[:, 0] == 1))
        self.assertTrue(np.all(n[:, 1] == 2))
        self.assertEqual(hits[0, 0], np.mean(self.d.h_labels[:2]))
        self.assertFalse(model.history(self.d, {4, 5, 6, 7}).any())

    def test_target_and_held_school_cannot_fit(self):
        d = self.d
        fit, held, removed = model.partition(d, 0, 0, self.graph, True)
        self.assertEqual(removed, {0, 2, 4})
        self.assertFalse(set(d.family[fit]) & removed)
        self.assertFalse(set(d.schools[d.people[held]]) & set(d.schools[d.people[fit]]))
        y = d.labels.copy()
        y[~fit] = 1-y[~fit]
        hist = d.h_labels.copy()
        hist[d.h_family == 4] = 1-hist[d.h_family == 4]
        changed = d._replace(labels=y, h_labels=hist)
        p = model.score(d, self.graph, True)[0]
        new = model.score(changed, self.graph, True)[0]
        for a in p:
            np.testing.assert_array_equal(p[a][held], new[a][held])

    def test_exclusion_is_required(self):
        with self.assertRaises(ValueError):
            model.score(self.d, {k: {k} for k in range(4)}, True)
        with self.assertRaises(ValueError):
            model.partition(self.d, 1, 0, {0: {1}}, True)
        with self.assertRaises(ValueError):
            model.partition(self.d, 1, 0, {0: set(range(4))}, True)
        with self.assertRaises(ValueError):
            model.score(self.d._replace(schools=np.zeros(40)), self.graph, False)

    def test_replay_and_perturbation(self):
        for strict in (False, True):
            output, seen, _, stats = model.score(self.d, self.graph, strict)
            self.assertEqual(stats["fits"], 20)
            self.assertEqual(seen["numeric"].any(), not strict)
            self.assertLess(replay.replay(self.d, self.graph, output, strict)["max_error"], 1.e-10)
            output["direct"][0] += .01
            with self.assertRaises(ArithmeticError):
                replay.replay(self.d, self.graph, output, strict)

    def test_first_slot_fixed_cost(self):
        d = self.d
        ctx = np.ones((len(d.people), 2))
        support = {k: np.ones(len(ctx), bool) for k in ("numeric", "semantic")}
        p = {"neutral": np.full(len(ctx), .4), "direct": np.full(len(ctx), .6)}
        costs, row = model.contrasts(d, p, (ctx, support))
        self.assertEqual(row["actions"], 20)
        self.assertAlmostEqual(row["fees"], .0006)
        self.assertAlmostEqual(row["dose"], .04)
        self.assertTrue(np.all(abs(costs["value"]) <= .004034))
        self.assertEqual(np.count_nonzero(costs["uniform"]), 40)
        self.assertEqual(np.count_nonzero(costs["hash"]), 20)
        other = d._replace(labels=1-d.labels)
        alt, ref = model.contrasts(other, p, (ctx, support))
        self.assertEqual(row, ref)
        for name in costs:
            np.testing.assert_equal(costs[name] != 0., alt[name] != 0.)

    def test_equal_pupil_tail_and_deletion(self):
        delta = np.arange(30)
        self.assertAlmostEqual(audit._tail(delta), (29*20+28*10)/30)
        q = audit.paired(delta, np.zeros(30))
        self.assertEqual(q["hurt"], 29)
        self.assertEqual(audit.deletion(delta, delta//15)["smallest"], 7.)
        self.assertFalse(audit._family_instability(self.d, self.d.family == 0,
                                                   self.d.labels)["supported"])
        with self.assertRaises(ValueError):
            audit.deletion(delta, np.zeros(30))

    def test_donor_needs_matching_support(self):
        d = self.d._replace(schools=np.arange(40))
        p, seen, _, _ = model.score(d, self.graph, True)
        self.assertFalse(seen["donor"].any())
        np.testing.assert_allclose(p["direct"], p["donor"], atol=1.e-13)


if __name__ == "__main__":
    unittest.main()
