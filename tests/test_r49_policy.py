"""Synthetic R49 release, offer, endpoint and selection tests. No user logs."""
from copy import deepcopy
from hashlib import sha256
from math import fsum, nextafter, sqrt
from random import Random
from statistics import fmean
from unittest.mock import MagicMock, patch
import unittest

from dmpm import matched_memory as m
from dmpm.day_guard import predict as guard
from research.round49 import develop, source


def _policy():
    return dict(constant=.673, cells=[dict(gain=.002*(j % 2), harm=0.) for j in range(8)])


def _person(labels, target=True):
    h = [[[], [[str(j), "en/es", y] for j, y in enumerate(labels)]]]
    if target:
        h.append([[["en/es", 1]], []])
    return h


class ReleaseTests(unittest.TestCase):
    def test_family_hash_and_cutoffs(self):
        seen = set()
        for j in range(256):
            stem = "fr/word"+str(j)
            byte = sha256(("r49|family|"+stem).encode()).digest()[0]
            expected = "A" if byte < 64 else "B" if byte < 128 else "P" if byte < 160 else "C"
            seen.add(expected)
            self.assertEqual(source.family("fr", f"surface/WORD{j}<n>"), (expected, stem))
            self.assertEqual(source.family("fr", f"other/word{j}<v>"), (expected, stem))
        self.assertEqual(seen, set("ABPC"))
        for text in ("x/*<x>", "noslash", "y/<z>"):
            self.assertEqual(source.family("fr", text), (None, None))

    def test_dev_final_separation_before_label_decoding(self):
        # Invalid labels would raise on access. Patch all packet IO in memory.
        def row(day, user, family, label="sealed", seen="1"):
            return ["", str(day*86400), "", user, "en", "es", "", family,
                    "", "", seen, label]

        for stage, cut in (("dev", 15766), ("final", 15770)):
            bank = "P" if stage == "dev" else (
                "A" if sha256(b"r49|account|active").digest()[0] < 128 else "B")
            events = [row(cut-1, "fit", "Cx", "1"), row(cut-1, "fit", bank),
                      row(cut, "fit", "Cy"), row(cut-1, "past", "Cz", seen="2"),
                      row(cut, "past", "Cz"), row(cut+1, "active", bank, "0"),
                      row(cut, "active", bank, "1"),
                      row(cut, "active", "A" if bank != "A" else "B"),
                      row(cut+1, "active", bank, seen="3"),
                      row(15770 if stage == "dev" else 15777, "active", bank)]
            events += [row(cut, "active", "C"+str(i), "1") for i in range(3)]
            with (patch.object(source, "rows", return_value=events),
                  patch.object(source, "family", side_effect=lambda lang, s: (s[0], s)),
                  patch.object(source, "Path", return_value=MagicMock()),
                  patch.object(source, "digest", return_value=source.ARCHIVE)):
                meta = source.build("synthetic", "ignored", stage)
            self.assertEqual((meta["entrants"], meta["training"], meta["eligible"]), (1, 1, 1))
            self.assertEqual((meta["targets"], meta["target_days"]), (1, 1))

    def test_full_qualification_day_and_future_independent_group(self):
        day = 86400
        events = [(1, "f1", "b", 1), (2, "f1", "a", 0),
                  (day, "f2", "b", 1), (day, "f3", "a", 1),
                  (day+1, None, "a", 0), (2*day-1, None, "b", 1)]
        extra = [(2*day, None, "a", 0), (2*day, "f4", "zz", 1)]
        group, h = source.prepare(events, "A")
        self.assertEqual(group, ("A", 1, "a", 1, 2))
        self.assertEqual(h[1][1][0][0], "f2")
        self.assertFalse(any(t for t, _ in h))
        new, longer = source.prepare(extra+events, "A")
        self.assertEqual(group, new)
        self.assertEqual(longer[-1][0], [("a", 0)])
        self.assertEqual(m.warm(h), m.warm(longer))
        self.assertAlmostEqual(m.warm(h), .85-.13*.5)
        self.assertAlmostEqual(m.warm(h, rate=True), .85-.13*(2.5/3)**3)

    def test_matching_order_odd_cycles_and_nonreturning_donor(self):
        ids = ["z", "a", "e", "f", "b", "g", "c"]
        sort = sorted(ids, key=lambda s: sha256(("r49|match|"+s).encode()).digest())
        self.assertEqual(list(source.split_group(ids)), [sort[:2], sort[2:4], sort[4:]])
        a, b, c = _person([1]*3), _person([0]*3, False), _person([1, 1, 1, 0])
        self.assertEqual(list(m.members([a], "swap")), [(a, m.warm(a))])
        self.assertEqual(list(m.members([a, b], "swap")), [(a, m.warm(b))])
        self.assertEqual(list(m.members([a, b, c], "swap")), [(a, m.warm(b)), (c, m.warm(a))])
        self.assertEqual(list(m.members([a, c], "swap")), [(a, m.warm(c)), (c, m.warm(a))])
        self.assertEqual(list(m.members([a, b], "own")), [(a, None)])
        self.assertEqual(list(m.members([b], "swap")), [])
        with self.assertRaises(ValueError):
            m.warm(_person([1, 0]))
        with self.assertRaises(ValueError):
            m.warm([[[], [["x", "k", 1]]*5]])
        with self.assertRaises(ValueError):
            m.run(a, "swap", {"en/es": .4}, _policy())


class PolicyTests(unittest.TestCase):
    def test_all_forecasts_ignore_targets_and_same_day_feedback(self):
        rng = Random(49016)
        fit = m.lookup(m.priors({"en/es": [4, 7], "ru/de": [7, 7]}))
        self.assertAlmostEqual(fit["new"], 12/16)
        self.assertEqual(len(set(m.ARMS)), 14)
        for _ in range(12):
            h = _person([1, 0, 1, 0], False)
            for day in range(8):
                ts = [[rng.choice(("en/es", "new")), rng.randrange(2)] for _ in range(day+1)]
                cs = [[str(rng.randrange(8)), rng.choice(("en/es", "ru/de")), rng.randrange(2)]
                      for _ in range(2*day+1)]
                h.append([ts, cs])
            changed, flipped = deepcopy(h), deepcopy(h)
            for row in changed[3][1]:
                row[2] ^= 1
            for t, _ in flipped:
                for row in t:
                    row[1] ^= 1
            paths = {}
            for arm in m.ARMS:
                before, after, other = [], [], []
                score = m.run(h, arm, fit, _policy(), .76, before)
                self.assertEqual(score, m.run(h, arm, fit, _policy(), .76))
                m.run(changed, arm, fit, _policy(), .76, after)
                m.run(flipped, arm, fit, _policy(), .76, other)
                self.assertEqual(before[:3], after[:3], arm)
                self.assertEqual(before, other, arm)
                losses = [fmean((p-y)**2 for p, (_, y) in zip(ps, t, strict=True))
                          for ps, (t, _) in zip(before, h[1:], strict=True)]
                self.assertAlmostEqual(score, fmean(losses), delta=1e-14)
                paths[arm] = before
                if arm == "own":
                    reference = []
                    self.assertEqual(score, guard(h, "guard10", fit, trace=reference))
                    self.assertEqual(before, reference)
            for s, b, u in zip(paths["selective"], paths["global"], paths["projected"], strict=True):
                for p, base, q in zip(s, b, u, strict=True):
                    self.assertIn(p, (base, q))
                    for y in (0, 1):
                        self.assertLessEqual((p-y)**2-(base-y)**2, .01+1e-14)

    def test_stratification_price_and_mass(self):
        table = [dict(gain=0., harm=0.) for _ in range(8)]
        self.assertEqual(m.stratum(.005, 0., 50), 4)
        self.assertEqual(m.stratum(.5, .7, 49), 3)
        k = m.stratum(.9, .5, 50)
        self.assertEqual(k, 5)
        for v in (nextafter(.000025, 0.), .000025):
            table[k]["gain"] = v
            self.assertEqual(m.intervene(.9, .5, 50, table), .5)
        table[k]["gain"] = nextafter(.000025, 1.)
        self.assertAlmostEqual(m.intervene(.9, .5, 50, table), sqrt(.26))
        table[k]["harm"] = .000024
        self.assertEqual(m.intervene(.9, .5, 50, table), .5)
        # The global optimum is 1. Own is lower, so the projected action harms.
        learned = develop.learn([(.5, .8, True, 20, 1, .72, .25)])
        self.assertEqual(learned["constant"], 1.)
        cell = learned["cells"][3]
        self.assertEqual((cell["mass"], cell["gain"]), (.25, 0.))
        self.assertAlmostEqual(cell["harm"], .25*.01/20.25)

    def test_constant_optimum_against_independent_grid(self):
        def error(z):
            terms = []
            for i, a, gate, _, y, _, mass in rows:
                lo = 1-sqrt((1-z)*(1-i)**2+z*(1-a)**2)
                hi = sqrt((1-z)*i*i+z*a*a)
                p = min((lo, hi), key=lambda v: abs(v-(a if gate else i)))
                terms.append(mass*(p-y)**2)
            return fsum(terms)

        rng = Random(49112)
        self.assertEqual(develop.optimum([(.4, .4, True, 8, 1, .85, 1.)]), 0.)
        for _ in range(12):
            rows = [(rng.uniform(.01, .99), rng.uniform(.01, .99), rng.choice([True, False]),
                     7, rng.randrange(2), .8, rng.random()) for _ in range(13)]
            w = develop.optimum(rows)
            self.assertTrue(0 <= w <= 1)
            self.assertLessEqual(error(w), min(error(j/500) for j in range(501))+1e-13)


if __name__ == "__main__":
    unittest.main()
