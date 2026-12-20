"""Independent checks of the synthetic clock and exact rejection region."""

import json
import math
import unittest
from collections import Counter
from fractions import Fraction
from itertools import product

from dmpm import dissociation as d


class ClockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = d.study()

    def test_known_curve_and_unidentified_diagonal(self):
        self.assertEqual(self.report, json.loads(json.dumps(self.report, allow_nan=False)))
        grid = self.report["grid"]
        self.assertEqual([row["rho"] for row in grid], [0., .25, .5, .75, 1.])
        for row in grid:
            rho = row["rho"]
            self.assertEqual(row["diagonal"], grid[0]["diagonal"])
            for p, t in zip([*row["diagonal"], row["a"], row["b"]],
                            [2, 9, 9-7*rho, 2+7*rho]):
                self.assertAlmostEqual(math.log(p/(1-p)) * (1+2**(t/6.5)), 3.25)
            self.assertAlmostEqual(row["age_sum"], 11.)
            self.assertAlmostEqual(row["age_a"], 9-7*rho)
            self.assertTrue(row["compatible"])
        contrasts = [row["contrast"] for row in grid]
        self.assertTrue(all(x < y for x, y in zip(contrasts, contrasts[1:])))
        self.assertAlmostEqual(contrasts[4], .09940846798592551)
        self.assertEqual(contrasts[2], 0.)

    def test_zero_difference_and_sum_alone_can_each_fail(self):
        bad = self.report["zero_contrast_counterexample"]
        self.assertEqual(bad["contrast"], 0.)
        self.assertAlmostEqual(bad["age_sum"], 8.)
        self.assertFalse(bad["compatible"])
        outside = d._constraint(d._p(1), d._p(10))
        self.assertAlmostEqual(outside["age_sum"], 11.)
        self.assertFalse(outside["compatible"])
        for p in (0., .5, 1., math.nan, math.inf):
            with self.assertRaises(ValueError):
                d._age(p)
        for count, rho in ((5, .5), (4, -.1), (8, 1.1)):
            with self.assertRaises(ValueError):
                d._clock(2, count, rho)

    def test_monotone_equivalence_and_equal_index_probe(self):
        latent = self.report["latent"]
        for column in zip(*latent["knots"]):
            self.assertTrue(all(i < j for i, j in zip(column, column[1:])))
        self.assertLess(latent["max_abs_error"], 1e-14)
        probe = latent["equal_index_probe"]
        self.assertEqual([sum(cell) for cell in probe["cells"]], [10, 10])
        self.assertEqual(probe["index_gap"], 0.)
        self.assertAlmostEqual(probe["mixture_gap"], .017727782598671915)
        for days in (1, 2, 6, 9, 14):
            for count in (4, 8):
                age = (7*(days+count)-20)/11
                self.assertAlmostEqual(d._clock(days, count, latent["affine_rho"]), d._p(age))

    def test_expected_losses_by_enumerating_both_binary_outcomes(self):
        scores = self.report["pure_models"]
        for endpoint, truth in ((-1, "calendar"), (0, "count")):
            row = self.report["grid"][endpoint]
            for j, (p, q) in enumerate(((row["a"], row["b"]), (row["b"], row["a"]))):
                excess_log, excess_brier = 0., 0.
                for y, w in ((0, 1-p), (1, p)):
                    excess_log += w * (math.log(w) - math.log(q if y else 1-q))
                    excess_brier += w * ((q-y)**2 - (p-y)**2)
                self.assertAlmostEqual(scores[truth + "_truth_kl_nats"][j], excess_log)
                self.assertAlmostEqual(scores["excess_brier"], excess_brier)
        self.assertAlmostEqual(scores["mean_kl_nats"], .027453896165066487)

    def test_content_only_interference_cost(self):
        result = self.report["content_overlap"]
        days = result["intervening_days"]
        self.assertEqual(days, list(range(1, result["test_day"])))
        first, second = result["conditions"]
        self.assertEqual(first["clock_only"], second["clock_only"])
        self.assertEqual(first["overlap_days"], [])
        self.assertTrue(set(second["overlap_days"]).issubset(days))
        self.assertEqual(len(set(second["overlap_days"])), 4)
        p, q = first["content_model"], second["content_model"]
        self.assertAlmostEqual(math.log(p*(1-q)/(q*(1-p))), .40)
        self.assertAlmostEqual(result["content_gap"], .08848952641332897)

    def test_forced_history_census_and_balance(self):
        report = self.report["forced_history"]
        self.assertEqual(report["admissible"], 5502)
        self.assertEqual(report["identical_payoffs"],
                         dict(positive=473, negative=473, zero=1212, crossing=8))
        self.assertEqual((report["best_abs_at_point_four"], report["best_count"]),
                         (.3136, 4))
        examples = report["examples"]
        for key, rec in examples.items():
            a, b = rec["a"], rec["b"]
            self.assertNotEqual(a, b)
            self.assertEqual(a[-2:], b[-2:])
            self.assertEqual(sorted(zip(a, rec["points_a"])), sorted(zip(b, rec["points_b"])))
            for name in ("a", "b"):
                actions, points = rec[name], rec["points_" + name]
                self.assertEqual(Counter(actions), {"1": 4, "2": 4})
                self.assertEqual([(int(arm)*2-3)*(p-50)//49 for arm, p in zip(actions, points)],
                                 rec["z"])
            if key in ("S", "H"):
                self.assertEqual(rec["points_a"], rec["points_b"])
        for t in range(8):
            self.assertEqual(sum(examples[k]["points_a"][t] - examples[k]["points_b"][t]
                                 for k in ("P1", "P2")), 0)

    def test_rival_agreement_and_refutation(self):
        for key, row in self.report["forced_history"]["examples"].items():
            for alpha in (0., .1, .2, .29, .4, .51, .8, 1.):
                a, b = row["a"], row["b"]
                q, w = d._values(a, row["z"], alpha)
                v, u = d._values(b, row["z"], alpha)
                r = 1-alpha
                self.assertAlmostEqual(q-v, alpha**2 *
                                       sum(z*r**i for i, z in enumerate(row["quadratic"])))
                if key in ("P1", "P2", "S"):
                    self.assertAlmostEqual(q, w)
                    self.assertAlmostEqual(v, u)
                if key == "H":
                    self.assertAlmostEqual(q-v, alpha**2 * (1+r))
                    self.assertAlmostEqual(w-u, -alpha**2 * (1+r+3*r*r))
                if key == "sign_change":
                    self.assertAlmostEqual(q-v, alpha**2 * (1-r-r*r))
        self.assertEqual(d._classify([1, -4, 4]), "touching")
        self.assertEqual(d._classify([1, -5, 5]), "crossing")

    def test_short_window_certificates(self):
        result = self.report["forced_history"]["windows"]
        counts = [(1054, 473, 101774, 55145), (60, 0, 7732, 372), (8, 0, 552, 0)]
        for k, (row, expected) in enumerate(zip(result["designs"], counts), 1):
            census = row["census"]
            self.assertEqual(tuple(census[key] for key in
                                   ("single_cancel", "single_strict", "two_cancel", "two_strict")),
                             expected)
            if k > 1:
                self.assertEqual(census["single_nonzero"], 0)
            if k == 3:
                self.assertEqual(census["two_nonzero"], 0)
            self.assertEqual(row["imbalance"], 0)
            self.assertGreater(row["longer_imbalance"], 0)
            for j, num in enumerate((1, 2, 4)):
                alpha = Fraction(num, 5)
                contrast = Fraction()
                windows = Counter()
                for i in row["pair_numbers"]:
                    pair = result["stimuli"][i-1]
                    for key, side in (("a", 1), ("b", -1)):
                        for polarity in (1, -1):
                            path, q = [], [0, 0, 0]
                            for t, (action, z) in enumerate(zip(pair[key], pair["z"])):
                                arm = int(action)
                                u = polarity * (2*arm-3) * {"-": -1, "0": 0, "+": 1}[z]
                                path.append((arm, 50+49*u))
                                windows[t, tuple(path[-k:])] += side*polarity
                                q[arm] += alpha * (u - q[arm])
                            contrast += side*polarity*(q[2]-q[1])
                self.assertFalse(any(windows.values()))
                value = contrast / len(row["pair_numbers"])
                self.assertEqual(value, 2*alpha**(2 if k == 1 else 3)*(1-alpha)/k)
                self.assertAlmostEqual(float(value), row["interaction"][j])

    def test_two_disjoint_windows_recover_the_balanced_q(self):
        # Check each reward impulse separately. Both maps are linear in rewards.
        for seq in product("12", repeat=8):
            if seq.count("1") != 4:
                continue
            for i, arm in enumerate(seq):
                prefix_or_suffix = (4 - seq[:i+1].count(arm) if i < 4
                                    else seq[i+1:].count(arm))
                self.assertEqual(prefix_or_suffix, seq[i+1:].count(arm))
                z = tuple(int(i == j) for j in range(8))
                value, _ = d._values(seq, z, .4)
                self.assertAlmostEqual(value, .4 * .6 ** prefix_or_suffix, places=14)

    def test_three_step_certificates_against_independent_q_updates(self):
        cases = self.report["longer_histories"]
        self.assertEqual(cases["limits"]["10"]["single_nonzero"], 0)
        self.assertEqual(cases["limits"]["10"]["single_cancel"], 639)
        self.assertEqual(cases["limits"]["12"]["single_cancel"], 26919)
        self.assertEqual(cases["limits"]["12"]["single_nonzero"], 322)
        for key, exact in (("twelve_one", "328/3125"), ("ten_two", "36/625"),
                           ("twelve_two", "468/3125"), ("ten_twelve", "1117/18750")):
            case = cases["designs"][key]
            self.assertEqual(case["minimum"], exact)
            self.assertEqual(min(map(Fraction, case["bernstein"])), Fraction(exact))
            self.assertGreater(case["four_step_imbalance"], 0)
            for i in range(2, 9):
                alpha = Fraction(i, 10)
                total = 0
                for a, b, code in case["rows"]:
                    for s, role in ((a, 1), (b, -1)):
                        q = {"1": 0, "2": 0}
                        for action, char in zip(s, code):
                            u = ("-0+".index(char)-1)*(1 if action == "2" else -1)
                            q[action] += alpha*(u-q[action])
                        total += 2*role*(q["2"]-q["1"])
                effect = total/len(case["rows"])
                polynomial = sum(Fraction(c)*(1-alpha)**j
                                 for j, c in enumerate(case["coefficients"]))
                self.assertEqual(effect, polynomial)
                self.assertGreaterEqual(effect, Fraction(exact))
                if i == 2:
                    self.assertEqual(effect, Fraction(exact))

    def test_two_pair_upper_bound_does_not_extend_to_more_pairs(self):
        cases = self.report["longer_histories"]
        design = cases["designs"]["ten_twelve"]
        self.assertEqual(len(design["rows"]), 12)
        self.assertGreater(Fraction(design["minimum"]), Fraction(cases["limits"]["10"]["two_upper"]))

    def test_free_digit_optimizer_matches_exhaustion(self):
        from dmpm.windows import _bound
        for w in [[], [2], [-3, 7], [-1, -1, 0, 4], [3, 8, 5, -6, 2]]:
            for total in range(-len(w), len(w)+1):
                brute = max(sum(a*b for a, b in zip(w, z))
                            for z in product((-1, 0, 1), repeat=len(w)) if sum(z) == total)
                self.assertEqual(_bound(w, total), brute)

    def test_unbalanced_history_and_unmatched_payoffs_rejected(self):
        from dmpm.windows import verify, DESIGNS
        pairs = DESIGNS["twelve_two"]
        for rows, weights in ((pairs, [1, 2]), (pairs[:1], None), ([], None),
                              (pairs, [1, False]), (pairs, [2]), (pairs, [-1, 1]),
                              ([("111211221222", "112211221122", "00+-00000000")], None),
                              ([("111211221222", "112211221122", "000000000000")], None),
                              ([("111211221222", "212211221122", "00000+-00000")], None)):
            with self.assertRaises(ValueError):
                verify(rows, weights)

    def test_local_strategies_can_match_all_four_marginals(self):
        item = self.report["longer_histories"]["repeated"]
        self.assertEqual(item["logits"], [.37632, .1152, -.37632, -.1152])
        for a, b, c, d in item["local_logits"]:
            self.assertAlmostEqual(a-b-c+d, 0.)
        for u, v in zip(item["mixture"], item["target"]):
            self.assertAlmostEqual(u, v, places=13)

    def test_exact_binomial_selection_and_tails(self):
        from dmpm.windows import _mass, _power
        from math import comb
        for p in (0., .18, .5, 1.):
            for k, q in enumerate(_mass(25, p)):
                self.assertAlmostEqual(q, comb(25, k)*p**k*(1-p)**(25-k))
        for bad in ((-1, .5), (1.5, .5), (5, -1.), (5, float("nan"))):
            with self.assertRaises(ValueError):
                _mass(*bad)
        self.assertEqual(_power(3, .5, .6)["threshold"], 4)
        self.assertEqual(_power(3, .5, .3, lower=True)["threshold"], -1)
        r = self.report["longer_histories"]["repeated"]
        for key, cutoff, power in (("repeat", 347, .8004219572),
                                   ("opposite", 182998, .8008027105),
                                   ("three", 3191, .8036333324)):
            row = r[key]
            self.assertEqual(row["threshold"], cutoff)
            self.assertLessEqual(row["size"], .05)
            self.assertAlmostEqual(row["power"], power, places=8)

    def test_partial_measurement_uses_the_same_pattern_contrast(self):
        from itertools import product
        from math import prod
        item = self.report["longer_histories"]["repeated"]
        target = (1, 0, 0, 1)
        triple = duplicate = 0.
        for row in product((0, 1), repeat=4):
            prob = prod(p if b else 1-p for b, p in zip(row, item["target"]))
            signs = [1 if bit == h else -1 for bit, h in zip(row, target)]
            for j in range(4):
                left = signs[:j] + signs[j+1:]
                triple += prob*(sum(left)+3*prod(left))/24
                if row[j] != target[j]:
                    p = item["target"][j]
                    duplicate += prob*(p if row[j] else 1-p)/4
        self.assertAlmostEqual((1+triple)/2, item["three"]["rate"])
        self.assertAlmostEqual(duplicate, item["repeat"]["rate"])

    def test_fixed_recruitment_and_informative_count_differ(self):
        r = self.report["longer_histories"]["repeated"]["four"]
        self.assertEqual(r["test"]["threshold"], 59)
        self.assertAlmostEqual(r["expected"], 803.85071265)
        self.assertEqual(r["cap"], 977)
        self.assertLess(r["previous_power"], .8)
        self.assertGreaterEqual(r["capped_power"], .8)
        self.assertEqual(r["fixed_first"], 814)
        self.assertAlmostEqual(r["fixed_power"]["814"], .800279211)
        self.assertAlmostEqual(r["fixed_power"]["750"], .768099916)
        self.assertEqual([s["threshold"] for s in r["sensitivity"]], [60, 62, 64])
        self.assertLess(r["sensitivity"][1]["power"], .61)
        from dmpm.windows import _four_cells
        for x, q in ((.2, .5), (0., .7)):
            with self.assertRaises(ValueError):
                _four_cells(x, q)

    def test_dependent_errors_recover_all_patterns(self):
        r = self.report["longer_histories"]["repeated"]["dependent"]
        self.assertAlmostEqual(sum(r["weights"]), 1.)
        self.assertTrue(all(0 < w < 1 for w in r["weights"] + r["roots"]))
        self.assertLess(r["local_error"], 1e-12)
        self.assertLess(r["max_error"], 1e-12)
        for lo, mid, hi in zip(r["repeat_lower"], r["repeat_target"], r["repeat_upper"]):
            self.assertLess(lo, mid)
            self.assertLess(mid, hi)

    def test_marginalization_does_not_preserve_logit_cancellation(self):
        item = self.report["longer_histories"]["mixture"]
        self.assertEqual(item["conditional"], [0., 0.])
        self.assertAlmostEqual(item["marginal"], -.241021940127101, places=12)


class FisherTests(unittest.TestCase):
    def test_exhaustive_binary_sequences(self):
        # Enumerate all assignments of 2n binary outcomes without hypergeometric
        # or binomial formulas. Compare exact rational tail and rejection masses.
        for n in (1, 3, 4, 5, 6):
            counts = Counter((sum(u[:n]), sum(u[n:])) for u in product((0, 1), repeat=2*n))
            reject = set()
            cuts, sizes = d._cutoffs(n)
            for s in range(2*n+1):
                by_a = {x: w for (x, y), w in counts.items() if x+y == s}
                total = sum(by_a.values())
                rejected = 0
                for x, weight in by_a.items():
                    tail = Fraction(sum(w for k, w in by_a.items() if k >= x), total)
                    self.assertEqual(d._fisher(n, x, s-x), float(tail))
                    self.assertEqual(x >= cuts[s], tail <= Fraction(1, 40))
                    if tail <= Fraction(1, 40):
                        rejected += weight
                        reject.add((x, s-x))
                self.assertEqual(sizes[s], rejected/total)
            for p, q in ((Fraction(3, 4), Fraction(1, 5)), (Fraction(1, 2),)*2):
                exact = sum(counts[x, y] * p**x * (1-p)**(n-x) * q**y * (1-q)**(n-y)
                            for x, y in reject)
                self.assertAlmostEqual(d._power(n, float(p), float(q)), float(exact), places=14)

    def test_illustration_direction_and_unconditional_power(self):
        f = d.study()["fisher"]
        self.assertEqual(f["illustrative_counts"], [259, 228])
        self.assertEqual((f["total"], f["critical_a"]), (487, 255))
        self.assertGreater(d._fisher(320, 254, 233), .025)
        self.assertLessEqual(d._fisher(320, 255, 232), .025)
        # Reference values from adjacent-weight recurrences using exact rational
        # conditional weights and 57-digit decimal binomial probabilities.
        self.assertAlmostEqual(f["conditional_p"], .0026638642381091715, places=15)
        self.assertAlmostEqual(f["reversed_counts_p"], .99852713426581536, places=15)
        self.assertLessEqual(f["max_conditional_size"], .025)
        self.assertAlmostEqual(f["type_i"], .020262977575054372, places=14)
        self.assertAlmostEqual(f["type_i_at_half"], .021860399347403515, places=14)
        self.assertAlmostEqual(f["calendar_truth_power"], .819079122501579, places=13)
        self.assertAlmostEqual(f["count_truth_rejection"], 2.727396873663697e-7, places=17)

    def test_discrete_boundaries_and_input_guards(self):
        self.assertEqual(d._power(3, 1, 0), 0.)
        self.assertEqual(d._power(4, 1, 0), 1.)
        for p, q in ((0, 0), (1, 1), (0, 1)):
            self.assertEqual(d._power(4, p, q), 0.)
        for args in ((0, 0, 0), (True, 1, 1), (4, 5, 0), (4, 1, -1), (4, 2.5, 1)):
            with self.assertRaises(ValueError):
                d._fisher(*args)
        for p in (-.1, 1.1, True, math.nan, math.inf):
            with self.assertRaises(ValueError):
                d._power(5, p, .5)
