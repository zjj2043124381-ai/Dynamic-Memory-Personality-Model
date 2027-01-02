"""Independent finite enumeration for known synthetic counterexamples."""
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, permutations, product
import unittest

from research.round94 import examples as x


class Tests(unittest.TestCase):
    def test_entity_isolation_and_constant_denominator(self):
        rows = x.aliases()
        self.assertEqual(len(rows), 9)
        for flags, row in rows.items():
            self.assertEqual(row["total"], (75-24*flags.count("S")+56*flags.count("F"))*F(1, 100))
            self.assertEqual(row["strict_n"], 1+flags.count("U"))
            self.assertEqual(row["strict_mean"], F(1, 4))
        self.assertEqual(rows["SS"]["mean"], F(9, 100))
        self.assertEqual(rows["FF"]["total"], F(187, 100))

    def test_all_deletions_permutations_and_tied_ranks(self):
        # Independent flat event representation: label, school, own.
        events = [(int(label), school, j == 0)
                  for school, labels in zip("ABC", ("0110", "1001", "11000"))
                  for j, label in enumerate(labels)]
        targets = {"A": 0, "B": 1, "C": 0}
        panels = x.schools()
        self.assertEqual(len(panels), 7)
        checked = 0
        for panel in panels.values():
            pool, scored = panel["pool"], panel["scored"]
            self.assertEqual(set(panel["permutations"]),
                             {"".join(p) for p in permutations(pool)})
            for order, models in panel["permutations"].items():
                for subject in scored:
                    donor = order[pool.index(subject)]
                    global_rows = [y for y, s, own in events if s in pool
                                   and not (s == subject and own)]
                    peers = [y for y, s, own in events if s == donor and not own]
                    a, b = F(sum(peers), len(peers)), F(sum(global_rows), len(global_rows))
                    for method, p in zip(("local", "pooled", "half"), (a, b, (a+b)/2)):
                        row = models[method]
                        self.assertEqual(row["loss"][subject], (p-targets[subject])**2)
                        loss = row["loss"]
                        ranks = {s: j for j, group in enumerate(row["order"]) for s in group}
                        for other in scored:
                            self.assertEqual(loss[subject] <= loss[other],
                                             ranks[subject] <= ranks[other])
                checked += 1
            for derange, key in ((False, "random"), (True, "derangements")):
                # A donor is uniform over all blocks, or every other block.
                for subject in scored:
                    sq = [(p-targets[subject])**2
                          for s, p in zip("ABC", (F(2, 3), F(1, 3), F(1, 4)))
                          if s in pool and (not derange or subject != s)]
                    self.assertEqual(panel[key]["local"]["loss"][subject], sum(sq)/len(sq))
        self.assertEqual(checked, 30)

    def test_withdrawal_clock(self):
        panels = x.schools()
        row = panels["full"]["permutations"]["ABC"]
        self.assertEqual(row["pooled"]["order"], ["C", "A", "B"])
        self.assertEqual(row["local"]["order"], ["C", "AB"])
        self.assertEqual(row["local"]["mean"]-row["pooled"]["mean"], F(1, 16))
        a, b = panels["omit_score_A"], panels["refit_without_A"]
        self.assertEqual(a["permutations"]["ABC"]["pooled"]["mean"], F(37, 144))
        self.assertEqual(b["permutations"]["BC"]["pooled"]["mean"], F(17, 64))
        self.assertEqual(b["permutations"]["BC"]["half"]["mean"], F(593, 2304))
        self.assertEqual(a["random"]["local"]["mean"], F(125, 432))
        self.assertEqual(b["random"]["local"]["mean"], F(85, 288))

    def test_quota_algorithm_exhaustive_grid(self):
        # For quarter-grid anchors a,b, the two quadratic branches intersect
        # on the 1/32 grid. Optimize directly over actions, labels and subsets.
        options = list(combinations_with_replacement(range(0, 33, 8), 2))
        scores = {pair: [max((u-y)**2-(v-y)**2 for v in pair for y in (0, 32))
                         for u in range(33)] for pair in options}
        count = 0
        for sample in combinations_with_replacement(options, 3):
            pairs = [(F(a, 32), F(b, 32)) for a, b in sample]
            for k in range(1, 4):
                expected = min(max(scores[p][u] for p in chosen)
                               for chosen in combinations(sample, k) for u in range(33))
                got = x.necessary_risk(pairs, k, F(1, 10))
                self.assertEqual(got["accepted"], F(expected, 1024))
                self.assertEqual(len(set(got["selected"])), k)
                realized = max((got["p"]-y)**2-(a-y)**2
                               for i in got["selected"] for a in pairs[i] for y in (0, 1))
                self.assertEqual(realized, got["accepted"])
                self.assertEqual(got["overall"], max(realized, F(1, 10)) if k < 3 else realized)
                count += 1
        self.assertEqual(count, 2040)

    def test_unknown_labels_vs_post_selection(self):
        r = x.rejection()
        self.assertIsNone(r["quota"][0]["accepted"])
        self.assertEqual(r["quota"][0]["overall"], F(".1"))
        self.assertEqual(r["mean_price_limit"], F(".17"))
        self.assertEqual(r["minimax"]["with_refusal"], F(".1825"))
        self.assertEqual(r["hindsight"], dict(mean=F(41, 225), worst=F(91, 225),
                                             with_refusal=F(97, 600)))
        for k in range(1, 5):
            self.assertEqual(r["quota"][k]["overall"], F(".21"))

    def test_vote_exact_enumeration(self):
        votes = list(product(range(5), repeat=3))
        accuracy = F(sum(sum(i < 4 for i in ballot) >= 2 for ballot in votes), 125)
        r = x.intent()
        self.assertEqual(r["independent"], accuracy)
        self.assertEqual(r["independent_net"], [F(".18"), F(".38")])
        self.assertEqual(r["shared_net"], [F("-.30"), F("-.10")])
        # Multiplicities for 0 to 3 wrong answers under exchangeable errors.
        choices = [F(a+b, 10) for a,b,c,d in product(range(11), repeat=4)
                   if a+b+c+d == 10 and b+2*c+3*d == 6]
        self.assertEqual(r["sharp"], [min(choices), max(choices)])

    def test_interval_tail_against_exhaustive_loss_vectors(self):
        intervals = [(-1, 1), (-1, 0), (1, 3), (0, 4)]
        # Tail fraction 3/8 of four people = 1.5 observations.
        rows = []
        for vec in product(*(range(a, b+1) for a, b in intervals)):
            d = [max(z, 0) for z in vec]
            t = max(F(2*first+second, 3) for first, second in permutations(d, 2))
            rows.append([sum(vec), F(sum(d), 4), F(sum(z>0 for z in vec), 4), t])
        got = x.risk_bounds(intervals, F(3, 8))
        for key, vals in zip(("signed_sum", "mean", "harmed", "tail"), zip(*rows)):
            self.assertEqual(got[key], [min(vals), max(vals)])
        self.assertEqual(x.tail([1, 2, 6], 1), 3)

    def test_hidden_sign(self):
        r = x.counterfactual()
        self.assertEqual(r["unknown"]["tail"], [8, 12])
        self.assertEqual(r["unknown"]["mean"], [F("2.7"), F("3.3")])
        self.assertEqual(r["unknown"]["harmed"], [F(3, 4), F(4, 5)])
        self.assertEqual(r["clipped_zero"]["signed_sum"], [49, 54])
        self.assertEqual(r["known_zero"]["signed_sum"], [50, 54])

    def test_invalid(self):
        for fun, args in ((x.necessary_risk, ([(1, 0)], 1, 0)),
                          (x.necessary_risk, ([(0, 1)], 2, 0)),
                          (x.risk_bounds, ([(2, 1)],)), (x.tail, ([], 1)),
                          (x.tail, ([1], 0)), (x.forecasts, ("ABC", "AAC")),
                          (x.school_panel, ("AB", "AC"))):
            with self.assertRaises(ValueError):
                fun(*args)
