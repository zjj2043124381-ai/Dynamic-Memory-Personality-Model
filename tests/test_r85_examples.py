"""Known synthetic cases for forward regression, no new confirmatory evidence."""
import json
from fractions import Fraction as F
import unittest

from research.round85 import examples as ex


class SyntheticRegression(unittest.TestCase):
    def test_fixed_paths_are_not_mixed_guarantees(self):
        x = ex.allocation()
        self.assertEqual(len(x["fixed"]), 8)
        for a, row in x["fixed"].items():
            self.assertEqual(row, [20*a.count(w)-30 for w in "AB"])
        self.assertEqual(x["robust"], -10)
        self.assertEqual(x["coverage"], F(3, 4))
        self.assertEqual(x["mixed"], [0, 0])
        self.assertEqual(x["under_budget"], [0, 0])
        self.assertEqual(x["with_feedback"], [10, 10])
        self.assertEqual(x["visible_balance"], [30, 30])
        self.assertEqual(x["wrong_mapping"], [-30, -30])

    def test_same_hit_rate_opposite_fusion_net(self):
        x = ex.source_dependence()
        for key in ("discordant", "concordant"):
            self.assertEqual(x[key]["first"], F(13, 80))
        self.assertEqual(x["discordant"]["net"], F(3, 200))
        self.assertEqual(x["concordant"]["net"], F(-1, 100))
        self.assertEqual(x["equal_cluster"]["fused"], F(5, 16))
        self.assertEqual(x["kish"], [10, F(50, 17), F(25, 17)])

    def test_single_step_and_long_horizon(self):
        x = ex.anchors()
        self.assertEqual(x["first_fee_caps"], {"4/5": None, "1/2": F(".15"), "1/5": None})
        self.assertEqual(x["fixed_half_fee"], F(1, 60))
        self.assertEqual(x["persistent_fee"], F(47, 300))
        self.assertEqual(x["fair_switch"], F(".93"))
        self.assertEqual(len(x["switch_raw"]), 8)
        for key, value in x["switch_raw"].items():
            self.assertEqual(value, F(".33") + F(".6")*key.count(str(1-int(key[0]))))

    def test_select_one_before_check(self):
        x = ex.selection()
        self.assertEqual(x["plugin"], F(5, 8))
        self.assertEqual(x["optimism"], F(3, 8))
        self.assertEqual(x["all_four_winners"], F(3, 8))
        self.assertEqual(x["selected"], [F(".63"), F(".33")])
        self.assertEqual(x["per_panel"], F(".168"))
        self.assertEqual(x["per_check"], F(".175"))
        self.assertEqual(x["priority"], F(".384"))
        self.assertEqual(x["only_b"], F(".42"))
        self.assertEqual(x["no_screen"], F(".7"))
        self.assertEqual(x["recheck_all"], F(".33"))

    def test_missing_bounds(self):
        x = ex.missing()
        self.assertEqual(x["completions"], 18)
        self.assertEqual(x["bounds"], [[F(lo, d), F(hi, d)] for lo, hi, d in (
            (8, 13, 19), (3, 6, 10), (5, 7, 9), (3, 7, 10), (5, 6, 9),
            (77, 124, 180), (77, 123, 180))])
        self.assertGreater(x["aggregate_pass_school_fails"], 0)

    def test_fixed_timing_budget(self):
        x = ex.timing()
        self.assertEqual(x["fixed"], [[20, 0], [0, 20]])
        self.assertEqual(x["fair"], [10, 10])
        self.assertEqual(x["online"], [20, 20])
        self.assertEqual(x["matched_22"], [7, 8])

    def test_visibility_and_leave_person_out(self):
        x = ex.school()
        self.assertEqual(x["rows"]["raw"], [F(".02"), F(".82"), F(".26")])
        self.assertEqual(x["rows"]["break_even"], F(".7"))
        self.assertEqual(x["excluded"]["raw"], [F(1, 18), F(13, 18), F(5, 16)])
        self.assertEqual(x["excluded_people"]["raw"], [F(1, 8), F(5, 8), F(".34")])
        self.assertEqual(x["duplicate"]["raw"], [F(1, 72), F(61, 72), F(61, 242)])
        self.assertEqual(x["duplicate_people"], x["people"])
        self.assertEqual(x["leaked"]["raw"], [F(5, 72), F(41, 72), F(37, 144)])

    def test_event_clock_rejects_own_early_label(self):
        for args in [(3, 2, 3), (2, 4, 3)]:
            with self.assertRaises(ValueError):
                ex.event_clock(*args)
        ex.event_clock(2, 3, 4)
        x = ex.fee_signal()
        self.assertEqual(x["invalid_events"], [3])
        self.assertEqual(x["prediction"], F(".75"))
        self.assertEqual(x["flipped"], F(".15"))
        self.assertEqual(x["no_op"], F("-.09"))
        self.assertEqual(x["gross"], F(".018"))
        self.assertEqual(x["net"], F("-.012"))
        self.assertEqual(x["zero_crossings"], [F(".65"), F(".70")])

    def test_success_rate_and_selection_interaction(self):
        x = ex.ranking()
        self.assertEqual(len(x["actual"]), 10)
        self.assertNotIn("CD", x["actual"])
        self.assertEqual(x["actual"]["A"], F("-.2"))
        self.assertEqual(x["actual"]["AB"], F("1.6"))
        self.assertEqual(x["actual"]["BC"], F("3.1"))
        self.assertEqual(x["no_interaction"]["BC"], F("2.6"))
        self.assertEqual(x["shifted"]["BD"], F("6.5"))
        for key, answer in (("actual", "BC"), ("proxy", "BD"), ("shifted", "BD")):
            self.assertEqual(max(x[key], key=x[key].get), answer)
        self.assertEqual(x["incompatible_joint"], [F(".45"), F(".56")])

    def test_permission_before_and_after_key_resolution(self):
        x = ex.retrieval()
        self.assertEqual(sorted(x), ["123", "132", "213", "231", "312", "321"])
        active, withdrawn, prechecked, misbound = zip(*(x[k] for k in sorted(x)))
        self.assertEqual(active, (24, 24, 14, 24, 14, 24))
        self.assertEqual(withdrawn, (14, -6, 4, -6, -16, -6))
        self.assertEqual(prechecked, (14, 14, 4, 14, 4, 14))
        self.assertEqual(misbound, (-16, 14, 4, 14, 4, -16))

    def test_exact_json(self):
        out = ex.report()
        self.assertEqual(len(out), 10)
        self.assertEqual(out["anchors"]["persistent_fee"], "47/300")
        self.assertEqual(json.loads(json.dumps(out)), out)
