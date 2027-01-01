import copy
from itertools import product
import unittest

try:
    import numpy as np
    import psutil
except ImportError:
    raise unittest.SkipTest("R40 requires numpy and psutil")

from dmpm.matched_exit import (Clock, DEN, PLANS, POLICIES, SHORT, LONG, GAP,
                               account, clip, design, fit)
from dmpm.recovery_forecast import Forecast
from research.round40.cost import summarize
from research.round40.evaluate import hindsight, paired_check, validate
from research.round40.source import select

ZERO = (0.,)*11


def timeline(n=60):
    return [[(0, int(i >= 38))] for i in range(n)]


def ledger(data):
    return {k: {"test": [account(h, k, ZERO) for h in data], "coef": ZERO}
            for k in POLICIES}


class Plans(unittest.TestCase):
    def test_all_plan_invariants(self):
        for pair in PLANS.values():
            for steps in pair:
                self.assertEqual(steps[:2], (1, 1))
                self.assertEqual(sum(map(abs, steps)), 8)
                self.assertEqual(sum(v*v for v in steps), 20)
                self.assertTrue(all(abs(v*200) <= 1000 for v in steps))
        self.assertEqual(sorted(SHORT), sorted(GAP))
        self.assertNotEqual(sorted(SHORT), sorted(LONG))

    def test_first_and_second_pulse_cannot_see_future(self):
        h = timeline()
        for suffix in product((0, 1), repeat=3):
            sample = h[:45]+[[(0, v)] for v in suffix]
            trace = []
            result = account(sample, "exit", ZERO, trace=trace)
            self.assertEqual(result[2], 43)
            self.assertEqual(result[4], -1)
            self.assertEqual([r[1] for r in trace[-5:]], list(LONG))

    def test_choice_uses_revealed_feedback(self):
        a = timeline()
        b = a[:43]+[[(0, 0)]]*2+a[45:]
        one, two = [], []
        for h, log in ((a, one), (b, two)):
            account(h, "exit", ZERO, trace=log)
        self.assertEqual([v[:2] for v in one[:35]], [v[:2] for v in two[:35]])
        self.assertEqual(one[35][1], 1)
        self.assertEqual(two[35][1], 3)

    def test_truncated_are_counted_separately(self):
        data = [timeline(n) for n in range(43, 49)]
        out, started, complete = validate(ledger(data), "test", data)
        self.assertEqual(started.sum(), 5)
        self.assertEqual(complete.sum(), 1)
        self.assertNotEqual(out["short"][3, 5], out["long"][3, 5])
        self.assertEqual(out["exit"][:, 7].tolist(), [33, 34, 35, 37, 38, 39])

    def test_measured_increment_for_both_cues(self):
        h = timeline()
        h[45] = [(0, 1), (1, 1), (1, 0)]
        for p in PLANS:
            trace = []
            row = account(h, p, ZERO, trace=trace)
            moves = [abs(out[1]-base[1]) for _, _, base, out in trace]
            self.assertEqual(sum(moves), 1600)
            self.assertEqual(sum(d*d for d in moves), 800000)
            self.assertEqual(row[5:7], [8, 20])
            self.assertAlmostEqual(row[11]*row[1], .00008)

    def test_forced_zero_direction(self):
        row = account([[(1, 0)]]*60, "exit", ZERO, force=40)
        self.assertEqual(row[2], -1)
        self.assertEqual(row[9], 1)
        self.assertEqual(row[7], 50)

    def test_small_batch_order(self):
        h = timeline()
        h[46] += [(1, 0), (1, 0)]
        self.assertAlmostEqual(account(h, "exit", ZERO)[0],
                               account([b[::-1] for b in h], "exit", ZERO)[0])

    def test_dose_exactly_bounds_increment(self):
        self.assertEqual((clip(-10), clip(2)), (1000, DEN-1000))
        h = timeline()
        for offset in (-10., 10.):
            for p in PLANS:
                r = account(h, p, (offset, *ZERO[1:]))
                self.assertLessEqual(abs((r[10]+r[11])*r[1]), .032)

    def test_bad_input(self):
        for p in ("exit", "bad"):
            with self.assertRaises(ValueError):
                account(timeline(), p)
        with self.assertRaises(ValueError):
            Clock("short").step(12, [0], [0]*11)
        with self.assertRaises(ValueError):
            fit([timeline(10)])

    def test_legacy_parity(self):
        h = timeline()
        h[28].extend([(1, 1), (0, 1)])
        m = Forecast()
        stream = iter(design(h))
        for t, batch in enumerate(h):
            if t >= 10:
                _, x, _, _ = next(stream)
                for cue in (0, 1):
                    self.assertEqual(x[cue][5], m.predict(cue)/10000)
            m.update(batch)

    def test_fit_shape(self):
        beta = fit([timeline(45), timeline(60)])
        self.assertEqual(len(beta), 11)
        self.assertTrue(np.isfinite(beta).all())


class Integrity(unittest.TestCase):
    def setUp(self):
        self.data = [timeline(60), timeline(46)]
        self.log = ledger(self.data)

    def test_residual_identity_and_oracle(self):
        results, _, full = validate(self.log, "test", self.data)
        self.assertLess(paired_check(self.data, results, full, ZERO), 1e-12)
        self.assertGreaterEqual(hindsight(results, full)["selection_gap"], -1e-14)

    def test_control_fee_and_phantom_activation(self):
        for j, value in ((7, .2), (2, 43), (8, 1)):
            log = copy.deepcopy(self.log)
            log["fixed"]["test"][0][j] = value
            with self.assertRaisesRegex(ValueError, "control accounting"):
                validate(log, "test", self.data)

    def test_substituted_schedule(self):
        for j in (0, 10):
            self.log["exit"]["test"][0][j] = self.log["inverse"]["test"][0][j]
        with self.assertRaisesRegex(ValueError, "wrong schedule"):
            validate(self.log, "test", self.data)

    def test_corrupted_or_missing_records(self):
        for j in (2, 3, 4, 5, 6, 7, 11):
            log = copy.deepcopy(self.log)
            log["short"]["test"][0][j] += 1
            with self.assertRaises(ValueError):
                validate(log, "test", self.data)
        del self.log["gap"]
        with self.assertRaises(ValueError):
            validate(self.log, "test", self.data)

    def test_slices(self):
        x = {p: list(range(1, 5401)) for p in ("train", "test", "replication")}
        split = select(x)["data"]
        self.assertEqual(split["train"][-1], 1600)
        self.assertEqual(split["test"][0], 2401)
        self.assertEqual(split["replication"][-1], 5400)
        x["test"].pop()
        with self.assertRaises(ValueError):
            select(x)

    def test_budget_per_pair(self):
        row = dict(elapsed_ns=10**9, cpu_ns=100, peak_rss_bytes=2**25, read_bytes=22,
                   write_bytes=500, payload_bytes=20, persisted_bytes=10)
        runs = {p: [dict(row, trial=i) for i in range(3)] for p in POLICIES}
        self.assertTrue(summarize(runs)["strict_cost"])
        runs["short"][0]["elapsed_ns"] -= 1
        self.assertFalse(summarize(runs)["strict_cost"])
        runs["exit"][1]["read_bytes"] = None
        self.assertFalse(summarize(runs)["complete_under_caps"])


class Diagnostics(unittest.TestCase):
    def test_exact_null_paths(self):
        from research.round40.diagnostics import null_paths
        result = null_paths()
        self.assertEqual([result[k]["harmed"] for k in ("exit", "short", "long", "inverse")],
                         [22, 20, 17, 15])
        for entry in result.values():
            self.assertEqual(entry["mean"], .00008)
            self.assertEqual(entry["variance"], .00008)

    def test_reassignment_and_spared(self):
        from research.round40.diagnostics import allocation
        a, b, base = np.array([.1, .8, .6]), np.array([.4, .2, .7]), np.array([.3, .3, .3])
        x = np.array([.1, .2, .7])
        d = allocation(x, a, b, base, 1)
        self.assertEqual((d["both_bad"], d["discordant"], d["spared_on_discordant"]), (1, 2, 2))
        self.assertEqual(d["expected_harmed"], 2.)
        options = [np.where(np.arange(3) == i, a, b).mean() for i in range(3)]
        self.assertAlmostEqual(d["randomization_sd"], np.std(options))
        self.assertAlmostEqual(d["loss_minus_random"], x.mean()-np.mean(options))
        with self.assertRaises(ValueError):
            allocation(base, a, b, base, 1)

    def test_recompose_and_ceiling(self):
        from research.round40.diagnostics import diagnose
        data = [timeline(60), timeline(48), timeline(46), timeline(20)]
        log = ledger(data)
        r = diagnose(log, "test", data)
        self.assertAlmostEqual(r["ceiling"]["max_mean_gain"], .016*(1/50+1/38))
        self.assertAlmostEqual(sum(r["before_decomposition"].values()),
                               r["adaptive_minus_calibration"]["before"])
        self.assertEqual(r["exit"]["n"], 2)
        log["adaptive"]["test"][0][0] += .001
        with self.assertRaisesRegex(ValueError, "decomposition"):
            diagnose(log, "test", data)

    def test_admissible_counts(self):
        from research.round40.diagnostics import allocation
        a, b = np.array([.1, .2, .5]), np.array([.3, .4, .5])
        for impossible in (0, 1, 2.5, True):
            with self.assertRaises(ValueError):
                allocation(a, a, b, b, impossible)
        for feasible in (2, 3):
            self.assertEqual(allocation(a, a, b, b, feasible)["first_count"], feasible)

    def test_loss_trigger_precedes_reallocation(self):
        from research.round40.diagnostics import split_loss
        h = timeline(48)
        for bits in product((0, 1), repeat=3):
            row = split_loss(h[:45]+[[(0, y)] for y in bits], ZERO, 43, 1, False)
            self.assertEqual(row[12], split_loss(h, ZERO, 43, 1, False)[12])
