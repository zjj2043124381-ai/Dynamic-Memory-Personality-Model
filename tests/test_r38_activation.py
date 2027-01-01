from itertools import product
from pathlib import Path
import random
import tempfile
import unittest

from dmpm.activation import (GRID, LIMIT, POLICIES, Table, features, fit, mix,
                             replay, safe_fraction)
from dmpm.activation_cost import summarize
from dmpm.movie_stream import CUTS, flags, load, split
from dmpm.recovery_forecast import ARMS, Forecast

try:
    import numpy as np
    import psutil
except ImportError:
    np = None


def fixture():
    return Table((10, 0, 0, 0), ((0, 10, 0, 0),)*16, (.001,)*16, (1,)*16)


def stream(n=70):
    rng = random.Random(38)
    return [[(rng.randrange(2), rng.randrange(2)) for _ in range(1+(i % 9 == 0))]
            for i in range(n)]


class ExternalTests(unittest.TestCase):
    def test_unanimous_cue(self):
        data = [b"01::a::Comedy|Horror", b"1::b::Drama", b"2::c::Comedy", b"3::d::"]
        self.assertEqual(flags(data), {1: 0, 2: 1, 3: 0})

    def test_fail_closed_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/"movies.dat").write_bytes(b"partial")
            with self.assertRaisesRegex(ValueError, "snapshot"):
                load(tmp)

    def test_whole_account_censor_and_ties(self):
        movies = {i: i % 2 for i in range(15)}
        rows = [(u, i, 7, CUTS[u-1]+i) for u in (1, 2, 3) for i in range(11)]
        rows += [(1, 11, 10, CUTS[1]), (2, 11, 8, CUTS[1]+10), (4, 2, 1, 1)]
        cohorts, counts = split(rows, movies)
        self.assertEqual(split(rows[::-1], movies), (cohorts, counts))
        self.assertEqual(counts["train"]["excluded"], 1)
        self.assertEqual(counts["check"]["censored"], 1)
        self.assertEqual(counts["test"]["scored_records"], 2)
        self.assertEqual(cohorts["test"][0][-1], [(0, 0), (1, 1)])
        self.assertEqual(len(cohorts["replication"]), 1)
        with self.assertRaises(ValueError):
            split(rows+rows[:1], movies)

    def test_no_scoreable_prefix(self):
        for name in POLICIES:
            with self.assertRaises(ValueError):
                replay(stream(10), name, fixture())


class GateTests(unittest.TestCase):
    def test_legacy_forecasts_match_batch_means(self):
        history = stream()
        for name in ARMS:
            model = Forecast(name)
            values = []
            for t, batch in enumerate(history):
                if t >= 10:
                    values.append(sum((model.predict(c)/10000-y)**2 for c, y in batch)
                                  / len(batch))
                model.update(batch)
            self.assertAlmostEqual(replay(history, name)[1], sum(values)/len(values))

    def test_unchanged_past_predictions(self):
        a, b = [], []
        history = stream()
        replay(history, "guarded", fixture(), trace=a)
        replay(history[:21]+[[(1, 1-y) for _, y in history[21]]], "guarded",
               fixture(), trace=b)
        self.assertEqual(a[:11], b[:-1])
        self.assertEqual(a[11][-1], b[-1][-1])

    def test_tie_order(self):
        h = stream()
        for p in POLICIES:
            self.assertAlmostEqual(replay(h, p, fixture())[1],
                                   replay([b[::-1] for b in h], p, fixture())[1])

    def test_worst_label_and_cue(self):
        self.assertEqual(safe_fraction([.1, .5], [.1, 1.], 0), 0)
        self.assertEqual(safe_fraction([.5, .5], [.5, .6], 0), .25)
        self.assertEqual(safe_fraction([.5, .5], [.5, .6], -.2), 1)
        for s in (float("nan"), .0401):
            with self.assertRaises(ValueError):
                safe_fraction([.5], [.7], s)

    def test_every_binary_prefix(self):
        for suffix in product((0, 1), repeat=6):
            history = [[(0, 1)]]*10 + [[(0, y)] for y in suffix]
            trace = []
            result = replay(history, "guarded", fixture(), trace=trace)
            spent = 0
            for i, (_, _, _, _, p) in enumerate(trace):
                base = (11+sum(suffix[:i]))*10000//(12+i)/10000
                spent += (p[0]-suffix[i])**2-(base-suffix[i])**2
                self.assertLessEqual(spent, LIMIT+1e-12)
            self.assertAlmostEqual(spent, 6*(result[1]-replay(history, "static", fixture())[1]))

    def test_zero_signal_no_activation(self):
        base = fixture()
        table = Table(base.default, base.weights, (0.,)*16, base.mass)
        self.assertEqual(replay(stream(), "guarded", table), replay(stream(), "static", table))

    def test_cell_boundaries(self):
        m = Forecast("uniform")
        m.q = 1000
        m.total = (2, 2)
        self.assertEqual(features(m, 30)[0], 15)
        m.q = 7500
        self.assertEqual(features(m, 29)[0], 5)

    def test_hedge_long_history(self):
        h = [[(0, i % 2)] for i in range(4400)]
        self.assertTrue(0 < replay(h, "hedge")[1] < 1)


class ResourceTests(unittest.TestCase):
    def test_costs_require_replays_and_reads(self):
        row = dict(elapsed_ns=10**9, cpu_ns=100, peak_rss_bytes=2**25, read_bytes=22,
                   write_bytes=500, payload_bytes=20, persisted_bytes=10,
                   input_digest="one", output_digest="same")
        runs = {p: [dict(row, trial=i) for i in range(3)] for p in POLICIES}
        self.assertTrue(summarize(runs)["complete_under_caps"])
        runs["guarded"][0]["read_bytes"] = None
        self.assertFalse(summarize(runs)["complete_under_caps"])
        runs["static"][0]["output_digest"] = "different"
        with self.assertRaises(ValueError):
            summarize(runs)


@unittest.skipIf(np is None, "requires numpy and psutil")
class FitTests(unittest.TestCase):
    def test_grid_against_direct_enumeration(self):
        histories = [stream(11), stream(15), stream(54)]
        self.assertEqual(len(set(GRID)), 286)
        direct = [0.]*len(GRID)
        for h in histories:
            m = Forecast("uniform")
            for t, batch in enumerate(h):
                if t >= 10:
                    pair = features(m, t)[1]
                    for i, w in enumerate(GRID):
                        direct[i] += sum((mix(pair[c], w)-y)**2 for c, y in batch)/(
                            len(batch)*(len(h)-10))
                m.update(batch)
        table = fit(histories)
        self.assertEqual(table.default, GRID[direct.index(min(direct))])
        self.assertAlmostEqual(sum(table.mass), 3)
        self.assertEqual(table.default, fit(histories, static_only=True).default)
        self.assertTrue(all(v >= -1e-12 for v in table.gains))

    def test_matched_timing_identity(self):
        from research.round38.evaluate import timing
        data = [stream(11), stream(20)]
        result = timing(data, fixture())
        self.assertAlmostEqual(result["timing_gain"], 0.)
        self.assertAlmostEqual(result["threshold_gain"], np.mean([
            replay(h, "static", fixture())[1]-replay(h, "threshold", fixture())[1]
            for h in data]))

    def test_dropped_account_and_bad_denominator(self):
        from research.round38.evaluate import matrix
        data = [stream(11), stream(20)]
        ledger = {p: {"test": [replay(h, p, fixture()) for h in data]} for p in POLICIES}
        self.assertEqual(matrix(ledger, "test", data).shape, (2, 11))
        ledger["static"]["test"][0][0] += 1
        with self.assertRaises(ValueError):
            matrix(ledger, "test", data)
        del ledger["static"]
        with self.assertRaises(ValueError):
            matrix(ledger, "test", data)


@unittest.skipIf(np is None, "requires numpy and psutil")
class LateTests(unittest.TestCase):
    def test_continuous_guard(self):
        from research.round38.late import continuous
        for p, q, spent in product((0., .2, .7, 1.), (0., .3, 1.), (-.5, 0., .039, .04)):
            f = continuous([p], [q], spent)
            self.assertTrue(0 <= f <= 1)
            risk = max((p+f*(q-p)-y)**2-(p-y)**2 for y in (0, 1))
            self.assertLessEqual(risk, (LIMIT-spent)/2+1e-12)
            if f < 1:
                self.assertAlmostEqual(risk, (LIMIT-spent)/2)

    def test_late_alarm_direction(self):
        from research.round38.late import evidence
        prefix = list(range(51))+[50]*8
        self.assertEqual(evidence(prefix, 1), 0)
        self.assertGreater(evidence(prefix, -1), 6)
        self.assertEqual(evidence(list(range(51)), 1), 0)

    def test_no_current_outcome_in_alarm(self):
        from research.round38.late import replay_alarm
        h = [[(0, 1)]]*50+[[(0, 0)]]*30
        _, peak, _, alarms = replay_alarm(h)
        self.assertGreater(alarms[0], 50)
        self.assertLessEqual(peak["continuous"], LIMIT+1e-12)
        i = alarms[0]
        self.assertEqual(replay_alarm(h[:i]+[[(0, 1)]])[3], [i])

    def test_invalid_transfer_archive(self):
        from research.round38.late import transfer
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td)/"sample.zip"
            bad.write_bytes(b"incorrect")
            with self.assertRaises(ValueError):
                transfer(bad)

    def test_vanishing_moves_on_stationary_constant(self):
        from research.round38.late import summarize
        out = summarize([[[(0, 1)]]*100, [[(1, 0)]]*80])
        self.assertEqual(out["alarms"], 0)
        self.assertEqual(out["vs_static"]["continuous"]["harm"], 0.)
