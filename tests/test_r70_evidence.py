"""R70 hand tests and paired developer-seed checks only."""
from itertools import product
from unittest import TestCase

from research.round70 import evidence as e


def request(bits, roots=(0, 1, 2, 3, 4), scope=(1, 1, 1, 1, 1)):
    return e.Request(1, tuple(e.Source(j, 1, r, s, v) for j, (r, s, v) in
                              enumerate(zip(roots, scope, bits, strict=True))), -1)


class EvidenceTests(TestCase):
    def test_same_public_votes_invert_with_or_without_lineage(self):
        claims = request((1, 1, 1, -1, -1), roots=(0, 0, 0, 1, 2))
        self.assertEqual(e._opinion(claims, "votes"), 1)
        self.assertEqual(e._opinion(claims, "roots"), -1)
        hidden = request((1, 1, 1, -1, -1))
        self.assertEqual(e._opinion(hidden, "roots"), 1)

    def test_other_recipient_independent_of_root_vote(self):
        query = request((1, 1, 1, -1, -1), scope=(0, 0, 0, 1, 1))
        self.assertEqual(e._opinion(query, "roots"), 1)
        self.assertEqual(e._opinion(query, "joint"), -2)

    def test_duplicate_late_and_newer_version_do_not_receive_extra_votes(self):
        task = request((1, 1, 1, -1, -1))
        old = task.arrivals[0]
        issue = task._replace(arrivals=(*task.arrivals, old._replace(version=2, vote=-1), old, old))
        self.assertEqual(e._opinion(issue, "verified"), -1)
        self.assertEqual(e._opinion(issue, "arrival"), 1)
        with self.assertRaises(ValueError):
            e._opinion(task._replace(arrivals=task.arrivals[:-1]), "joint")

    def test_echo_can_outlive_correction(self):
        early = request((1, 1, 1, 1, 1))
        late = request((1, 1, -1, -1, -1))
        waves = [e.Wave((early,)*4, (0, 1, 2, 3), 1), e.Wave((late,)*4, (0, 1, 2, 3), -1)]
        self.assertEqual(e.play(waves, "verified")[-1][1], -1)
        self.assertEqual(e.play(waves, "echo")[-1][1], 1)
        self.assertEqual(e.play(waves[:1], "echo"), e.play(waves, "echo")[:1])

    def test_noise_and_inversion_paired_except_for_signal(self):
        x, gx = e.fixture(70001, "weak_copy", 0)
        for case in ("noise", "inverted"):
            y, gy = e.fixture(70001, case, 0)
            self.assertEqual(gx.truth, gy.truth)
            self.assertEqual(gx.outcomes, gy.outcomes)
            self.assertEqual([(v.topics, v.priority) for v in x], [(v.topics, v.priority) for v in y])
            self.assertEqual(e.play(x, "joint"), e.play(y, "joint"))

    def test_matched_exposure_and_budget(self):
        for case in e.CASES:
            stream, gold = e.fixture(70002, case, 1)
            for name in e.ARMS:
                series = e.play(stream, name)
                self.assertEqual(sum(abs(v) for wave in series for v in wave), 12)
                for wave, moves in zip(stream, series, strict=True):
                    self.assertEqual(sum(bool(v) for v in moves), 2)
                    if name != "rank":
                        self.assertEqual({j for j, v in enumerate(moves) if v}, set(wave.priority[:2]))
                self.assertLessEqual(e._loss(series, gold.outcomes)/e.SCALE**2, .008)

    def test_exact_brier_tail_and_abstention(self):
        rows = [(1, -1, 0, 0)]*6
        self.assertEqual(e._loss(rows, [(-1, 1, 1, 1)]*6), 12*(e.SCALE+1))
        self.assertEqual(e._loss(rows, [(1, -1, -1, -1)]*6), 12*(1-e.SCALE))
        self.assertAlmostEqual(e._effect([3, 2]+[0]*28)["tail5"], (3+1)/(1.5*24*e.SCALE**2))
        with self.assertRaises(ValueError):
            e._loss(rows[:5], [(-1, 1, 1, 1)]*6)

    def test_bayes_threshold_in_both_worlds(self):
        # Directly enumerate latent +/- and three conditionally independent
        # reporters. Copies of the first vote carry no independent likelihood.
        cases = e.witnesses()
        for name, strength in (("weak", .55), ("strong", .94)):
            mass = {y: 0. for y in (-1, 1)}
            for y, x, b, c in product((-1, 1), repeat=4):
                if (x, b, c) != (1, -1, -1):
                    continue
                prob = .5
                for v, q in ((x, strength), (b, .72), (c, .72)):
                    prob *= q if v == y else 1-q
                mass[y] += prob
            p = mass[1]/sum(mass.values())
            self.assertAlmostEqual(p, cases[name]["probability_for_bloc"])
            d = 1/e.SCALE
            def expected(acc):
                return (.5-d)**2*acc + (.5+d)**2*(1-acc)
            self.assertAlmostEqual(expected(p)-expected(1-p), cases[name]["raw_minus_discounted"])
            self.assertAlmostEqual(max(0, expected(max(p, 1-p))-expected(.8)), cases[name]["check80_max_fee"])

    def test_noisy_switch_ledger_matches_observed_pair_difference(self):
        result = e.report((70003,), 16)
        flips = result["check_switches"]
        inferred = 2*(flips.get("damaged", 0)-flips.get("corrected", 0))/(16*24*e.SCALE)
        self.assertAlmostEqual(inferred, result["paired"]["all"]["verified-joint"]["mean"])
        self.assertFalse(result["paired"]["independent"]["roots-votes"]["harmed"])
        self.assertEqual(result["paired"]["hidden_copy"]["roots-votes"]["mean"], 0.)

    def test_reject_duplicate_or_unbalanced_design(self):
        for seeds, n in (((), 8), ((70001, 70001), 16), ((70001,), 7)):
            with self.assertRaises(ValueError):
                e.report(seeds, n)
        with self.assertRaises(ValueError):
            e.play([], "unknown")
        with self.assertRaises(ValueError):
            e.fixture(70001, "unknown", 0)
