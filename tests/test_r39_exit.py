import hashlib
from pathlib import Path
import tempfile
import unittest


try:
    import numpy as np
    import psutil
except ImportError:
    raise unittest.SkipTest("R39 requires numpy and psutil")

from dmpm.exit_policy import (EXITS, LIMIT, WORKERS, Episode, account, frames,
                              screen, train)
from research.round38.late import TABLE, replay_alarm
from research.round39.cost import summarize
from research.round39.evaluate import assess, scenarios
from research.round39.source import EDGES, prepare, select


def trajectory():
    return [[(0, 1)]]*50 + [[(1, 0)]]*20 + [[(1, 1)]]*40


class SourceTests(unittest.TestCase):
    def test_archive_hash(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d)/"bad"
            bad.write_bytes(b"zip")
            with self.assertRaises(ValueError):
                prepare(bad, bad)

    def test_cutoff_censor_ties(self):
        rows = [(u, i, 4, EDGES[u-1]+i) for u in (1, 2, 3) for i in range(11)]
        rows += [(3, 11, 3, EDGES[2]+10), (3, 12, 3, EDGES[3])]
        result = select(rows, {i: i % 2 for i in range(13)})
        out = result["support"]["replication"]
        self.assertEqual((out["censored"], out["scored_events"], out["scored_batches"]),
                         (1, 2, 1))
        self.assertEqual(result["data"]["replication"][0][-1], [(0, 1), (1, 0)])

    def test_ranking_and_sample_limit(self):
        rows = [(u, u, 4, EDGES[0]+t) for u in range(1, 8) for t in range(120)]
        cues = {i: i % 2 for i in range(1, 8)}
        data = select(rows, cues, 2)["data"]["train"]
        order = sorted(cues, key=lambda i: hashlib.sha256(f"r39|{i}".encode()).digest())
        self.assertEqual(len(data[0]), 110)
        self.assertEqual([h[0][0][0] for h in data], [cues[i] for i in order[:2]])

    def test_repeated_account_block(self):
        with self.assertRaises(ValueError):
            select([(1, 1, 4, 1), (2, 1, 4, 2), (1, 1, 4, 3)], {1: 1})


class ExitTests(unittest.TestCase):
    def test_screen(self):
        self.assertFalse(screen(23, .3, .9, .8, 1.))
        self.assertFalse(screen(24, .3, .6, .3, .9))
        self.assertTrue(screen(24, .8, .3, .25, .35))

    def test_nonpositive_patience_and_rearm(self):
        g = Episode("hybrid", lambda x: 0.)
        state = (0, 0, 0, 0, 0, .8, .8)
        on = [t for t in range(80) if g.decide(t, .1, .8, state)]
        self.assertEqual(on, [24, 25, 64, 65])
        self.assertEqual(g.calls, 4)

    def test_maximum_durations(self):
        for p, length in (("full32", 32), ("fixed8", 8)):
            trace = []
            r = account(trajectory(), p, TABLE, force=True, trace=trace)
            self.assertEqual(r[3], length)
            self.assertEqual([t for t, on, *_ in trace if on], list(range(54, 54+length)))

    def test_return_preempts_network(self):
        g = Episode("hybrid", lambda x: 1., force=True)
        state = (0, 0, 0, 0, 0, .8, .8)
        for i in range(54, 58):
            self.assertTrue(g.decide(i, .1, .8, state))
        self.assertFalse(g.decide(58, .1, .8, (*state[:-1], .15)))
        self.assertEqual(g.calls, 3)

    def test_causal_fork(self):
        a = trajectory()
        b = a[:70]+[[(1, 0)]]*40
        for p in EXITS:
            traces = [[], []]
            for history, trace in zip([a, b], traces):
                account(history, p, TABLE, lambda x: 1., force=True, trace=trace)
            self.assertEqual(traces[0][:61], traces[1][:61])

    def test_r38b_identical_prefix_opposite_best_actions(self):
        h = [[(0, 1)]]*50+[[(0, 0)]]*8
        def excess(seq):
            losses = replay_alarm(seq)[0]
            ref = account(seq, "old_static", TABLE)[1]
            return (losses["continuous"]-ref)*(len(seq)-10)
        for y, expected in ((0, -.4811425473), (1, .7159392346)):
            self.assertAlmostEqual(excess(h+[[(0, y)]])-excess(h), expected, places=8)

    def test_synthetic_prefix(self):
        s = dict(scenarios(8))
        for i in range(8):
            self.assertEqual(s["noise"][i][:53], s["persistent"][i][:53])
            self.assertEqual(s["return70"][i][:70], s["persistent"][i][:70])

    def test_guard_every_prefix(self):
        h = trajectory()
        for t in range(54, len(h)+1):
            row = account(h[:t], "hybrid", TABLE, lambda x: 1., force=True)
            ref = account(h[:t], "static", TABLE)
            self.assertLessEqual(row[0]*(row[1]-ref[1]), LIMIT+1e-12)

    def test_fitted_dense_matches_sparse(self):
        samples = dict(scenarios(6))["return70"]
        table, net = train(samples, "hybrid")
        for h in samples:
            a = account(h, "hybrid", table, net)
            b = account(h, "dense", table, net)
            self.assertEqual(a[:6], b[:6])
            self.assertLess(a[6], b[6])

    def test_tied_feedback(self):
        a = trajectory()
        a[52] += [(0, 1), (0, 1)]
        b = [x[::-1] for x in a]
        self.assertAlmostEqual(account(a, "return", TABLE)[1], account(b, "return", TABLE)[1])
        self.assertEqual(len(list(frames(a, TABLE))), 100)

    def test_invalid_trajectory(self):
        with self.assertRaises(ValueError):
            account(trajectory()[:10], "return", TABLE)
        with self.assertRaises(ValueError):
            Episode("hybrid")
        with self.assertRaises(ValueError):
            account(trajectory(), "hybrid", TABLE, lambda x: float("nan"), force=True)


class AuditTests(unittest.TestCase):
    def test_cost_gate_requires_all_three(self):
        row = dict(elapsed_ns=10**9, cpu_ns=100, peak_rss_bytes=2**25, read_bytes=22,
                   write_bytes=500, payload_bytes=20, persisted_bytes=10)
        runs = {p: [dict(row, trial=i) for i in range(3)] for p in WORKERS}
        self.assertTrue(summarize(runs)["strict_cost"])
        runs["hybrid"][1]["elapsed_ns"] += 1_000_000
        self.assertFalse(summarize(runs)["strict_cost"])
        runs["return"][0]["cpu_ns"] = None
        self.assertFalse(summarize(runs)["complete_under_caps"])
        del runs["full32"]
        with self.assertRaises(ValueError):
            summarize(runs)

    def test_invalid_support(self):
        with self.assertRaises(ValueError):
            assess([trajectory()], {}, "test", 39)
        ledger = {p: dict(weights=[3, 3, 2, 2], test=[[100, .2, 0, 0, 0, 0, 0]])
                  for p in WORKERS}
        ledger["static"]["test"][0][0] = 99
        with self.assertRaises(ValueError):
            assess([trajectory()], ledger, "test", 39)


class ConfirmationTests(unittest.TestCase):
    def test_screen_rejects_short_weak_evidence(self):
        from research.round39.follow import Confirm
        g = Confirm("return", [[(0, i % 2)] for i in range(30)])
        state = (1., .5, .8, .3, .3, .75, .75)
        self.assertFalse(g.decide(30, .5, .75, state))
        self.assertEqual(g.checks, 1)
        with self.assertRaises(ValueError):
            g.decide(31, .5, .75, state)

    def test_retained_prefix_and_shared_onset(self):
        from research.round39.follow import Confirm, checkpoint
        h = trajectory()
        table, net = checkpoint()
        traces = []
        for name in ("return", "full32"):
            g = Confirm(name, h[:10])
            trace = []
            row = account(h, name, table, net, gate=g, trace=trace)
            traces.append([t for t, on, *_ in trace if on])
            self.assertGreater(row[2], 0)
            self.assertEqual(row[6], 0)
        self.assertEqual(traces[0][0], traces[1][0])
        self.assertGreater(len(traces[1]), len(traces[0]))

    def test_locked_network(self):
        from research.round39.follow import checkpoint
        table, net = checkpoint()
        self.assertEqual(table.default, (3, 3, 2, 2))
        self.assertTrue(np.isfinite(net([0.]*12)))
        h = trajectory()
        sparse = account(h, "hybrid", table, net)
        dense = account(h, "dense", table, net)
        self.assertEqual(sparse[:6], dense[:6])

    def test_disjoint_ranks(self):
        cues = {i: i % 2 for i in range(1, 8)}
        rows = [(u, u, 5, EDGES[1]+t) for u in range(1, 8) for t in range(11+u)]
        small = select(rows, cues, 3)["data"]["test"]
        big = select(rows, cues, 6)["data"]["test"]
        self.assertEqual(small, big[:3])
        self.assertFalse(set(map(len, small)) & set(map(len, big[3:])))
