"""Post hoc R58 block eligibility on synthetic histories."""
import json
import unittest
from unittest.mock import patch

from dmpm import recoverable as m
from research.round58 import patience as p


def frozen():
    prior = dict(weights=[float(x == .5) for x in m.GRID], home=0.)
    scores = dict(exit=[.001,0,0], hold=[.002,0,0], reselect=[0,0,0])
    table = {f"{s}/{i}/pool":scores for s in (-1,1) for i in range(3)}
    return dict(prior=prior, table=table)


def seq(bits):
    return [[0,int(v)] for v in bits]


def run(bits, rule, model=None):
    model = model or frozen()
    return list(p.replay(seq(bits), model, rule, {}, m.compile_menu(model["table"])))


class PatienceTests(unittest.TestCase):
    def test_ninth_entry_keeps_history_and_rebuilds_risk(self):
        bits = "1110001110"
        ref, delayed = [run(bits, k) for k in ("adaptive","wait_eight")]
        self.assertTrue(all(x.p==x.base and not x.fee and not x.gains for x in delayed[:8]))
        self.assertEqual(delayed[8].signed, .003)
        self.assertEqual(delayed[8].reason, "hold")
        self.assertEqual([x.base for x in delayed], [x.base for x in ref])
        self.assertAlmostEqual(delayed[8].reserve, .003039)
        self.assertNotEqual(delayed[8].balance, ref[8].balance)

    def test_one_approved_block_includes_continuations(self):
        bits = "111111111111"
        one = run(bits, "one_block")
        self.assertEqual([i for i,x in enumerate(one,1) if x.signed], [3,4,5])
        self.assertEqual(one[:5], run(bits,"adaptive")[:5])
        self.assertTrue(all(not x.gains and not x.fee for x in one[5:]))
        self.assertEqual(one[-1].balance, one[4].balance)

    def test_paid_decline_does_not_use_authorization(self):
        model = frozen()
        model["table"]["1/0/pool"] = {k:[0,0,0] for k in m.BRANCHES}
        path = run("11100000011", "one_block", model)
        score = p._score(path)
        self.assertEqual((score["paid_still"],score["blocks"],score["probes"]), (1,1,2))
        self.assertEqual(path[2].reason, "declined")
        self.assertEqual(path[5].reason, "hold")
        self.assertEqual(path[8].reason, "skipped")

    def test_prefix_invariance_and_current_outcome_blindness(self):
        prefix = "1110001010"
        for k in p.RULES:
            a, b = run(prefix,k), run(prefix+"1111",k)
            self.assertEqual(a,b[:len(a)])
            c = run(prefix[:-1]+"1",k)
            self.assertEqual((a[-1].p,a[-1].fee,a[-1].reserve),
                             (c[-1].p,c[-1].fee,c[-1].reserve))

    def test_filters_skip_menu_entirely(self):
        class FailIfUsed(dict):
            def __contains__(self, key):
                raise AssertionError("unauthorized probe")
        path = list(p.replay(seq("111111111"), frozen(), "wait_eight", {}, FailIfUsed()))
        self.assertEqual(len(path), 8)
        self.assertEqual(p._score(path)["probes"], 0)

    def test_natural_short_has_no_coverage(self):
        rows = [(123456789,seq(bits)) for bits in ("11","1111","1110","111111111","1110001110")]
        out = p.report(rows, frozen())
        self.assertEqual((out["short"]["people"],out["long"]["people"]), (4,1))
        short = out["short"]["wait_eight"]
        self.assertEqual((short["coverage"],short["probes"],short["harmed"]), (0.,0,0))
        self.assertEqual(short["vs_adaptive"]["lost_previously_helped"], 2)
        self.assertEqual(short["vs_adaptive"]["lost_previously_harmed"], 1)
        self.assertEqual(out["all"]["one_block"]["vs_adaptive"]["lost_recipients"], 0)
        for k in p.RULES[1:]:
            d = out["all"][k]["vs_adaptive"]
            self.assertAlmostEqual(d["gap"]["mean"], d["raw"]+d["probe"]+d["move"])
            self.assertAlmostEqual(d["gap"]["mean"], d["first_eight"]+d["later"])
            self.assertAlmostEqual(d["gap"]["mean"], sum(d["coverage_terms"].values()))
        self.assertNotIn("123456789", json.dumps(out, allow_nan=False))

    def test_drift_or_bad_request_fails_closed(self):
        with self.assertRaises(ValueError):
            run("111", "after_last")
        with self.assertRaises(ValueError):
            p.report([], frozen())
        with patch.object(m, "corrections", return_value=[]), self.assertRaises(ValueError):
            p.report([(0,seq("1111"))], frozen())
