"""No participant data. Check the published design with artificial paths."""
from itertools import combinations, product
import unittest

from dmpm import restudy as r


def example(group, slots):
    x = {"RubricGroup": group}
    for k in range(19):
        x["StudyChoice" + str(k + 1)] = slots[k] if k < len(slots) else "."
    for topic, code in zip(r.TOPICS, r.CODES):
        x["Choice_" + code] = slots.count(topic)
        x["StudyTimeMin_" + code] = slots.count(topic) / 4
        x["PropSA_" + code] = .25
    return x


class RestudyTest(unittest.TestCase):
    def test_fisher_tail_matches_brute_force_even_with_ties(self):
        for values in product((-1, 0, 1), repeat=5):
            for m in (1, 2, 3, 4):
                def statistic(s):
                    return abs(5 * s - m * sum(values))

                observed = statistic(sum(values[:m]))
                stats = [statistic(sum(subset)) for subset in combinations(values, m)]
                result = r.randomization(values[:m], values[m:])
                self.assertEqual(result["extreme"], sum(k >= observed for k in stats))
                self.assertEqual(result["assignments"], len(stats))

    def test_empty_slots_do_not_end_a_sequence(self):
        gp, _, cs, _, other = r.TOPICS
        x = r._read(example("VariedPts", [gp, ".", cs, None, gp, other, gp]))
        self.assertEqual(x["first"], [1, 0, 0, 0, 0])
        self.assertEqual(x["ever"], [1, 0, 1, 0, 1])
        self.assertEqual(x["repeat"], [2, 0, 0, 0, 0])

    def test_counterbalancing_and_exclusion_of_medium(self):
        gp, ins, cs, el, mid = r.TOPICS
        rows = [example("VariedPts", [ins, cs, ins, mid]),
                example("RevVariedPts", [el, gp, gp]),
                example("NoPts", [gp, gp, gp, gp]),
                example("ConstantPts", [cs])]
        summary = r.summarize(rows)
        self.assertEqual(summary["overall"],
                         dict(visits=12, ever=7, repeat=5, people=4, unvisited=13))
        self.assertEqual(summary["varied_people"], 2)
        cases = summary["outcomes"]
        self.assertEqual(cases["visits"]["denominator"], 4)
        self.assertEqual(cases["visits"]["high_sum"], 6)
        self.assertEqual(cases["first"]["denominator"], 2)
        self.assertEqual(cases["ever"]["balanced_gap"], 1.)
        self.assertEqual(cases["repeat"]["balanced_gap"], .5)
        self.assertEqual(cases["score"]["balanced_gap"], 0.)

    def test_unbalanced_assignment_and_identical_menus(self):
        gp, _, _, _, mid = r.TOPICS
        rows = [example("VariedPts", [gp, gp]), example("VariedPts", [gp, gp]),
                example("RevVariedPts", [gp, gp])]
        cases = r.summarize(rows)["outcomes"]
        self.assertNotEqual(cases["first"]["observed_gap"], 0)
        for name in ("first", "ever", "repeat"):
            self.assertEqual(cases[name]["balanced_gap"], 0.)
            self.assertEqual(cases[name]["randomization"]["p"], 1.)
        only_mid = r.summarize([example(g, [mid]) for g in r.HIGH])["outcomes"]
        self.assertEqual(only_mid["first"]["high_sum"], 0)
        self.assertEqual(only_mid["first"]["denominator"], 2)

    def test_holm_targets_only_three_choices(self):
        gp, ins, cs, _, _ = r.TOPICS
        data = [example("VariedPts", [ins, ins, cs]) for _ in range(6)]
        data += [example("RevVariedPts", [gp, ins, gp]) for _ in range(5)]
        result = r.summarize(data)["outcomes"]
        self.assertFalse("randomization" in result["minutes"])
        pairs = sorted((x["randomization"]["p"], x["randomization"]["holm"])
                       for x in result.values() if "randomization" in x)
        self.assertEqual(len(pairs), 3)
        running = 0
        for i, (p, adjusted) in enumerate(pairs):
            running = max(running, (3 - i) * p)
            self.assertAlmostEqual(adjusted, min(1., running))

    def test_reject_invalid_counts_or_groups(self):
        gp = r.TOPICS[0]
        bad = example("VariedPts", [gp])
        bad["Choice_GP"] = 0
        with self.assertRaises(ValueError):
            r._read(bad)
        with self.assertRaises(ValueError):
            r._read(example("VariedPts", ["not a concept"]))
        with self.assertRaises(ValueError):
            r.summarize([example("VariedPts", [gp])])
        for a, b in (([0], []), ([], [1]), ([True], [0]), ([.1], [1])):
            with self.assertRaises(ValueError):
                r.randomization(a, b)


if __name__ == "__main__":
    unittest.main()
