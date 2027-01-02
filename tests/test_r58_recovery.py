"""R58 recovery diagnostics. Tests never read private records."""
import json
import unittest

from dmpm import recoverable as m
from research.round58 import recovery as r


def fixture(branch="hold", positive=True):
    weights = [float(p == .5) for p in m.GRID]
    scores = {b: [(.002 if b == branch else .001)*positive, 0, 0] for b in m.BRANCHES}
    table = {f"{s}/{j}/pool":scores for s in (-1, 1) for j in range(3)}
    return dict(prior=dict(home=0., weights=weights), table=table)


def seq(bits):
    return [[0, int(v)] for v in bits]


def replay(bits="1110010", branch="hold", arm="adaptive"):
    model = fixture(branch)
    return list(m.corrections(seq(bits), model, arm, {}, m.compile_menu(model["table"])))


class RecoveryTests(unittest.TestCase):
    def test_reduced_continuation_then_full_is_not_repayment(self):
        path = replay()
        self.assertEqual([x.signed for x in path], [0, 0, .003, .003, .0015, -.003])
        count, values = r._audit(path)
        self.assertEqual(count["small_entry"], 0)
        self.assertEqual(count["inside_reduced"], 1)
        self.assertEqual(count["small_then_full_entry"], 1)
        self.assertEqual(count["full_return_end_in_debt"], 1)
        self.assertEqual(count["full_return_needed_balance_change"], 1)
        self.assertAlmostEqual(values["peak"]*1e6, 6073.)
        self.assertLessEqual(values["reserve"], .008)

    def test_small_start_and_later_exit_are_counted_by_person(self):
        c, _ = r._audit(replay("1110001110", "exit"))
        self.assertEqual((c["starts"], c["small_entry"], c["inside_small"]), (3, 1, 0))
        self.assertEqual((c["exit_people"], c["exit_later_move"]), (1, 1))
        self.assertEqual(c["small_with_followup"], 0)

    def test_forced_stop_is_different_from_exit(self):
        c, _ = r._audit(replay(arm="full_only"))
        self.assertEqual((c["stop_people"], c["exit_people"]), (1, 0))
        self.assertEqual(c["blocked"], 1)
        self.assertEqual(c["small_people"], 0)

    def test_probe_waiver_with_unchanged_predictions(self):
        model = fixture()
        model["prior"]["home"] = -.32
        result = r.report([(89123, seq("1101"))], model)["all"]
        self.assertEqual(result["adaptive"]["counts"]["no_probe"], 1)
        self.assertEqual(result["eager"]["counts"]["weak_paid"], 1)
        self.assertEqual(result["eager"]["counts"]["valued"], 0)
        self.assertEqual(result["vs_eager"]["counts"]["fee_only"], 1)
        self.assertAlmostEqual(result["vs_eager"]["gap_after_rebate"], 0.)
        self.assertEqual(result["vs_eager"]["counts"]["spared"], 1)

    def test_probe_decline_charged_without_a_move(self):
        result = r.report([(0, seq("1110"))], fixture(positive=False))["short"]
        c = result["adaptive"]["counts"]
        self.assertEqual((c["declined"], c["paid_still"], c["moves"]), (1, 1, 0))
        self.assertEqual(c["valued"], 1)
        self.assertEqual(c["harmed"], 1)

    def test_natural_short_and_marginal_vs_paired_tail(self):
        rows = [(123456789, seq(b)) for b in ("11", "1110010", "1110001110")]
        out = r.report(rows, fixture())
        self.assertEqual(out["all"]["people"], 3)
        self.assertEqual(out["short"]["people"], 2)
        self.assertNotIn("123456789", json.dumps(out, allow_nan=False))
        x = out["all"]
        for control in ("full_only", "eager"):
            pair = x["vs_"+control]
            self.assertAlmostEqual(pair["gap"]["mean"], pair["raw"]+pair["fee"])
            self.assertAlmostEqual(pair["marginal_tail_delta"],
                                   x["adaptive"]["charged"]["cvar05"]-x[control]["charged"]["cvar05"])
        self.assertIsNone(r.report(rows[2:], fixture())["short"])

    def test_detect_tampering(self):
        path = replay()
        for key in ("fee", "reserve", "balance", "p"):
            bad = path[:-1]+[path[-1]._replace(**{key:.01})]
            with self.assertRaises(ValueError):
                r._audit(bad)
        with self.assertRaises(ValueError):
            r._pair(path, path[:-1])
        with self.assertRaises(ValueError):
            r._pair(path, path[:-1]+[path[-1]._replace(y=1)])
        with self.assertRaises(ValueError):
            r.report([], fixture())

    def test_pending_and_no_probe_counterexamples(self):
        pending, empty = r.counterexamples().values()
        self.assertEqual(pending["two_pending"], 8064.5)
        self.assertLess(pending["full_after_hit"], pending["limit"])
        self.assertGreater(pending["full_after_hit_with_pending"], pending["limit"])
        self.assertEqual((empty["eager_net"], empty["skip_net"], empty["waive_net"]), (-2, 2, 2))
        self.assertEqual(empty["waive_queries"]-empty["skip_queries"], 80)
        a, b = empty["paired_probe_costs"]
        self.assertEqual(sum(a), sum(b))
        self.assertGreater(a[0], b[0])
