"""Independent references use Newton intercepts, count-based losses,
a joint integer table for short counts and recursive bootstrap compositions.
"""

import json
import math
import unittest
from statistics import fmean
from unittest.mock import patch

from dmpm import panel


class PanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = panel.study()

    def test_frozen_fits(self):
        fit = self.result["fit"]
        self.assertEqual(fit["G_h"], 6)
        self.assertEqual(fit["P_h"], [1.5] * 4 + [12] * 4)
        self.assertEqual(fit["probabilities"]["B"], [[27 / 32, 22 / 32]] * 8)
        for i, b in enumerate(fit["I_offsets"]):
            self.assertAlmostEqual(b, -0.70106388641643 if i < 4 else 1.11180554574101, places=12)
            self.assertAlmostEqual(16 * sum(fit["probabilities"]["I"][i]), sum(panel.H[i]))
        with patch.object(panel, "W1", tuple(reversed(panel.W1))):
            changed = panel.study()
        self.assertEqual(changed["fit"], fit)
        self.assertNotEqual(changed["losses"]["W1"], self.result["losses"]["W1"])
        self.assertEqual(changed["person_losses"]["W2"], self.result["person_losses"]["W2"])
        self.assertEqual(changed["deployment"], self.result["deployment"])

    def test_scores_and_person_pairing(self):
        result = self.result
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        expected = {
            "W1": (0.52715517467024, 0.51714754366215, 0.47394931055459, 0.47148336431091),
            "W2": (0.52523634653309, 0.51671987087761, 0.50619071306056, 0.49802746493473),
            "mean": (0.52619576060167, 0.51693370726988, 0.49007001180758, 0.48475541462282),
        }
        for w, values in expected.items():
            for model, reference in zip("GBIP", values):
                self.assertAlmostEqual(result["losses"][w][model], reference, places=12)
                if model != "P":
                    self.assertAlmostEqual(result["gains"][w][model], reference - values[-1], places=12)
        self.assertEqual(result["columns"], ["W1_G", "W1_B", "W1_I", "W2_G", "W2_B", "W2_I"])
        self.assertEqual(len(result["person_gains"]), 8)
        for i, row in enumerate(result["person_gains"]):
            self.assertEqual(len(row), 6)
            for label, gain in zip(result["columns"], row):
                w, x = label.split("_")
                losses = result["person_losses"][w]
                self.assertAlmostEqual(gain, losses[x][i] - losses["P"][i])

    def test_identity_permutation_includes_ties(self):
        test = self.result["permutation"]
        self.assertEqual((test["assignments"], test["ties"], test["at_least"]), (70, 1, 1))
        self.assertAlmostEqual(test["observed"], 0.03217829264706437)
        self.assertEqual(test["p"], 1 / 70)
        same = ((12, 8),) * 8
        tied = panel._permutation((same, same), self.result["fit"]["probabilities"])
        self.assertEqual((tied["ties"], tied["p"]), (70, 1))

    def test_weight_endpoints_and_record_flip_certificates(self):
        probs = self.result["fit"]["probabilities"]
        references = {"G": (0.01744438603769, 0.2, 3), "B": (0.00756509815793, 0.2, 2),
                      "I": (0.00688274181688, 0.8, 5)}
        for x, (worst, weight, minimum) in references.items():
            audit = self.result["deployment"][x]
            self.assertAlmostEqual(audit["worst_gain"], worst, places=12)
            self.assertEqual((audit["worst_weight"], audit["min_flips"]), (weight, minimum))
            for end in audit["endpoints"]:
                w = end["long_weight"]
                rows = [list(row) for row in panel.W2]
                terms, reductions = [], []
                # Enumerate every record, using log probability ratios directly.
                for i, row in enumerate(rows):
                    for j, k in enumerate(row):
                        p, q = probs["P"][i][j], probs[x][i][j]
                        scale = (w if j else 1 - w) / 128
                        a, b = scale * math.log(p / q), scale * math.log((1 - p) / (1 - q))
                        terms.extend([a] * k + [b] * (16 - k))
                        reductions.extend([a - b] * k + [b - a] * (16 - k))
                gain = math.fsum(terms)
                self.assertAlmostEqual(gain, end["gain"])
                k = end["flips"]
                self.assertGreater(gain - math.fsum(sorted(reductions, reverse=True)[:k - 1]), 0.001)
                self.assertEqual(sum(abs(e["change"]) for e in end["witness"]), k)
                for edit in end["witness"]:
                    row = rows[edit["person"] - 1]
                    j = (2, 10).index(edit["lag"])
                    row[j] += edit["change"]
                    self.assertIn(row[j], range(17))
                value = fmean(
                    sum(weight * (panel._cell_loss(n, q) - panel._cell_loss(n, p))
                        for n, q, p, weight in zip(row, baseline, personal, (1 - w, w)))
                    for row, baseline, personal in zip(rows, probs[x], probs["P"])
                )
                self.assertAlmostEqual(value, end["after"], places=12)
                self.assertLessEqual(value, 0.001)

    def test_conditional_tail_and_fixed_margins(self):
        test = self.result["conditional"]
        self.assertEqual(test["group"], [1, 2, 3, 4])
        self.assertEqual(test["observed"], 103)
        self.assertAlmostEqual(test["expected"], 101.47155853606371, places=11)
        self.assertAlmostEqual(test["p"], 0.29924009499896775, places=13)
        self.assertEqual(test["p"], test["tail_mass"] / test["total_mass"])
        # With one positive per person, four short positives among eight
        # equiprobable people land in the chosen four with probability 1/70.
        rows = ((1, 0),) * 4 + ((0, 1),) * 4
        check = panel._conditional((rows, rows), self.result["fit"]["probabilities"]["P"])
        self.assertEqual((check["observed"], check["expected"], check["p"]), (8, 4, 1 / 4900))

    def test_joint_bootstrap_first_crossing(self):
        boot = self.result["bootstrap"]
        self.assertEqual((boot["frequency_vectors"], boot["ordered_samples"]), (6435, 8**8))
        self.assertAlmostEqual(boot["c"], 0.027463789206690813, places=12)
        expected = (0.02820802115264, 0.01820039014455, -0.02499784296301,
                    -0.00025490760833, -0.00877138326381, -0.01930054108086)
        self.assertEqual(len(boot["lower"]), 6)
        for x, y in zip(boot["lower"], expected):
            self.assertAlmostEqual(x, y, places=12)

    def test_fixed_margin_power_and_different_nulls(self):
        q = self.result["conditional"]["fixed_margin_sensitivity"]
        self.assertEqual(q["critical_count"], 106)
        self.assertAlmostEqual(q["size"], .02328984078636)
        self.assertAlmostEqual(q["log_odds_contrast"], .17201830741228)
        self.assertAlmostEqual(q["power"], .05130818090457)
        # No short-long contrast within either type. History type can
        # nevertheless carry person-level information about overall response.
        rows = ((10, 10),)*4 + ((15, 15),)*4
        probs = self.result["fit"]["probabilities"]
        self.assertEqual(panel._permutation((rows, rows), probs)["p"], 1/70)
        check = panel._conditional((rows, rows), probs["P"])
        self.assertAlmostEqual(check["p"], .61114964, places=7)
        # One supported count only. No nonrandomized tail can reject.
        zeros = ((0, 0),)*8
        flat = panel._conditional((zeros,), probs["P"])["fixed_margin_sensitivity"]
        self.assertEqual((flat["critical_count"], flat["size"], flat["power"]), (None, 0, 0))

    def test_finite_history_risks_and_rank_reversals(self):
        # Independent binomial recurrence with posterior log odds.
        finite = self.result["finite_history"]
        self.assertAlmostEqual(finite["Q"][0], 0.85111785491652, places=12)
        self.assertAlmostEqual(finite["Q"][1], 0.67538737461502, places=12)
        expected = {
            "two_type": [(0.55467056563033, 0.51759760106723, "SQP"),
                         (0.51788668285852, 0.50243991681593, "SPQ"),
                         (0.49222672086767, 0.48261287832060, "SPQ")],
            "homogeneous": [(0.59901298336234, 0.53311921666042, "QSP"),
                            (0.56854250033758, 0.54376734925762, "QSP"),
                            (0.55364778423585, 0.55572763579110, "QPS")],
        }
        for world, refs in expected.items():
            self.assertEqual([row["n"] for row in finite[world]], [1, 4, 16])
            for row, (p, s, order) in zip(finite[world], refs):
                risks = row["risks"]
                self.assertLess(row["mass_error"], 1e-14)
                oracle = 0.47738934253218 if world == "two_type" else risks["Q"]
                for x, ref in zip(("Q", "P", "S", "oracle"), (0.52553135203335, p, s, oracle)):
                    self.assertAlmostEqual(risks[x], ref, places=12)
                    self.assertAlmostEqual(row["gains"][x], risks["Q"] - ref, places=12)
                self.assertEqual(sorted("QPS", key=risks.get), list(order))
                self.assertLessEqual(risks["oracle"], risks[order[0]])

    def test_missing_answers_are_shared(self):
        report = self.result["recontact"]
        record = "".join(report["recorded"])
        self.assertEqual(record, "10101010100TT0T0101TDDDDDDDDDDDD")
        for unknown_as, endpoint in zip((False, True), report["bounds"]):
            ratios = []
            for i, x in enumerate(record):
                p = report["personal"][i % 4]
                answer = (x == "1" if x.isdigit()
                          else (i % 2 == 0) == unknown_as)
                ratios.append(p / .6 if answer else (1 - p) / .4)
            self.assertAlmostEqual(endpoint, math.log(math.prod(ratios)) / 32)
        self.assertLess(report["bounds"][0], 0.)
        self.assertGreater(report["bounds"][1], 0.)

    def test_two_stage_information_constraint(self):
        # Exact reference counts independently grouped by first-segment outcomes.
        cases = {
            "fair": (89, 89, 256),
            "timeout_vs_dropout": (10260, 15120, 6**8),
            "correlated": (179, 194, 512),
        }
        for case, (fixed, adaptive, den) in cases.items():
            s = self.result["recontact"]["scenarios"][case]
            self.assertEqual(len(s["fixed_mass"]), 15)
            self.assertEqual(len(s["adaptive_mass_by_first"]), 6)
            for num, name, key in ((fixed, "fixed", "fixed_mass"),
                                   (adaptive, "adaptive", "adaptive_mass_by_first")):
                self.assertEqual(num * s["denominator"], den * max(s[key].values()))
                self.assertEqual(s[name], num / den)
        # At most two fully missing blocks. With equal masses count favorable
        # odd/even answers; neither four favorable odd and one even nor any
        # pattern with fewer than five favorable answers determines the sign.
        favorable = sum(math.comb(4, i) * math.comb(4, j)
                        for i in range(5) for j in range(5)
                        if 8**(7+i) * 7**(8+j) > 2**(40+j) * 3**(7+i))
        self.assertEqual(favorable, 89)

    def test_unknown_recontact_scenario(self):
        from fractions import Fraction

        r = self.result["recontact"]["robust"]
        self.assertEqual(r["scenario_order"], ["fair", "timeout_vs_dropout", "correlated"])
        self.assertEqual(r["joint_actions"], 280)
        expected = {(89, 7241, 194), (82, 10886, 180), (86, 7830, 187),
                    (75, 14531, 163), (79, 11475, 173), (72, 15120, 156)}
        self.assertEqual({tuple(Fraction(x) * den for x, den in zip(row, (256, 6**8, 512)))
                          for row in r["frontier"]}, expected)
        self.assertEqual(Fraction(r["fixed_regret"]), Fraction(15, 512))
        self.assertEqual(Fraction(r["deterministic_regret"]), Fraction(7879, 6**8))
        p = Fraction(r["probability_D1"])
        self.assertEqual(p, Fraction(7879, 49572))
        value = Fraction(55153, 12690432)
        self.assertEqual(Fraction(r["randomized_regret"]), value)
        self.assertEqual(Fraction(r["lower_bound"]), value)
        self.assertEqual(7 * p / 256, value)
        self.assertEqual((7879 - 3645 * p) / 6**8, value)

    def test_limited_messages_are_not_equivalent(self):
        from fractions import Fraction as F
        item = self.result["recontact"]["robust"]["messages"]
        risks = {k: F(v) for k, v in item["regrets"].items()}
        self.assertEqual(risks, dict(none=F(15, 512), first=F(39395, 8484864),
                                     count=F(11, 512), parity=F(7, 256),
                                     binary=F(338797, 75955968)))
        self.assertLess(F(item["three_messages"]), risks["binary"])
        self.assertLess(risks["binary"], risks["first"])
        self.assertLess(risks["first"], risks["count"])
        self.assertEqual(F(item["fixed_start_post_coin"]), risks["first"])
        self.assertEqual(item["partitions_checked"], 2+8+2+3*2**15)

    def test_summary_signatures_independent_integer_audit(self):
        from itertools import product
        report = self.result["recontact"]
        audit = report["shared_summary"]
        record = "".join(report["recorded"])
        seg = {f"{name}{k+1}": [i for i in range(8*j+4*k, 8*j+4*k+4)
                                if record[i] in "TD"]
               for j, name in enumerate("ABCD") for k in (0, 1) if j}
        decisions = {}
        count = 0
        for first, indices in seg.items():
            seen = set()
            for s in product("01", repeat=len(indices)):
                sig = []
                for second, extra in seg.items():
                    if second == first:
                        continue
                    accepts = []
                    for t in product("01", repeat=len(extra)):
                        x = sum(y == "1" for i, y in zip(indices+extra, s+t) if i%2 == 0)
                        y = sum(y == "0" for i, y in zip(indices+extra, s+t) if i%2 == 1)
                        yes = 8**(7+x)*7**(8+y) > 2**(40+y)*3**(7+x)
                        row = list(record)
                        for i, v in zip(indices+extra, s+t):
                            row[i] = v
                        lo, hi = panel._bounds(row)
                        self.assertEqual(yes, lo > 0)
                        self.assertGreater(hi, 0.)
                        accepts.append(yes)
                        count += 1
                    if first == "D1" and second == "D2":
                        self.assertEqual(audit["d"]["".join(s)], sum(accepts))
                        decisions["".join(s)] = accepts[0]
                    sig.extend(accepts)
                seen.add(tuple(sig))
            self.assertEqual(len(seen), audit["verdict_states"][first])
        self.assertEqual(count, audit["paths"])
        self.assertEqual(count, 2344)
        self.assertTrue(decisions["1000"])
        self.assertFalse(decisions["1100"])

    def test_verdict_and_choice_require_different_information(self):
        from fractions import Fraction as F
        report = self.result["recontact"]
        s = report["shared_summary"]
        self.assertEqual(list(s["verdict_states"].values()), [2, 3, 2, 7, 7, 7])
        self.assertEqual(s["faithful_seven_c"], 184)
        self.assertEqual(s["c_bounds"]["D1"], [0, 106, 156, 166, 175, 181, 186, 190])
        self.assertEqual(s["c_bounds"]["D2"], s["c_bounds"]["D1"])
        self.assertEqual(s["plans"][6][2], 186)
        self.assertEqual(list(map(F, s["risks"][1:3])), [F(88,512), F(38,512)])
        self.assertEqual(s["pair_loss"], {"D1": 3645, "D2": 3645})
        self.assertEqual(max(s["supports"].values()), 808504)
        nine, ten = s["mixed"]
        for plan in (nine, ten):
            p = F(plan["coin"])
            rows = plan["endpoints"]
            losses = [F(a-((1-p)*u+p*v), d) for a, d, u, v in zip(
                s["oracle"], s["denominators"], *rows)]
            self.assertEqual(losses[1], losses[2])
            self.assertEqual(max(losses), F(plan["risk"]))
        self.assertEqual(F(nine["risk"]), F(6703,1492992))
        self.assertGreater(F(nine["risk"]), F(ten["risk"]))
        self.assertEqual(ten["risk"], report["robust"]["messages"]["three_messages"])
        self.assertEqual(ten["singles"], 6)

    def test_no_singleton_code_is_attainable(self):
        from fractions import Fraction as F
        item = self.result["recontact"]["shared_summary"]["no_singleton"]
        groups = [g.split() for gs in item["code"].values() for g in gs]
        self.assertEqual(len(groups), 7)
        self.assertGreaterEqual(min(map(len, groups)), 2)
        self.assertEqual(sorted(int(s, 2) for g in groups for s in g), list(range(16)))
        self.assertEqual(item["row"], [82, 6366, 179])
        self.assertEqual(item["bound"], 179)
        self.assertEqual(F(item["risk"]), F(15,512))

    def test_small_code_coins_equalize_binding_constraints(self):
        from fractions import Fraction as F
        item = self.result["recontact"]["robust"]["messages"]
        p, q = F(item["first_bit_coin"]), F(item["binary_start_D1"])
        risk = F(item["regrets"]["binary"])
        self.assertEqual(p*25/256, (1-p)*F(7879, 6**8) + p*F(773, 209952))
        self.assertEqual(p*25/256, F(item["regrets"]["first"]))
        self.assertEqual(q*43/512, risk)
        self.assertEqual((1-q)*F(7879, 6**8) + q*F(589, 6**8), risk)
        self.assertLess(q*7/128, risk)
