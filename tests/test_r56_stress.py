from unittest import TestCase

from research.round56 import stress as s


class TimingTests(TestCase):
    def test_matched_doses_and_fees(self):
        for i in range(16):
            for regime in s.REGIMES:
                events = tuple(s.path(i, regime, True))
                for arm in s.ARMS:
                    picks, forced = s.schedule(events, i, arm)
                    self.assertEqual(tuple(t // 3 for t in picks), tuple(range(8)))
                    self.assertLessEqual(forced, len(picks))
                    actual, _ = s.score(events, picks)
                    truth = sum((.5 - e.aligned)**2 -
                                (.5 + s.DOSE * (t in picks) - e.aligned)**2
                                for t, e in enumerate(events))
                    self.assertAlmostEqual(actual, (truth - .00032) / 24)

    def test_cold_permission_and_no_label_leakage(self):
        blank = tuple(s.Event(t, 24, 24, True, .8) for t in range(24))
        self.assertEqual(s.schedule(blank, 0, "staged"), s.schedule(blank, 0, "never"))
        self.assertEqual(s.schedule(blank, 0, "early"), (tuple(range(2, 24, 3)), 8))
        for arm in s.ARMS:
            events = tuple(s.path(0, "pulse", True))
            picks, _ = s.schedule(events, 0, arm)
            for k in range(24):
                flipped = tuple(e._replace(aligned=not e.aligned, probability=1-e.probability)
                                if e.write >= k else e for e in events)
                other, _ = s.schedule(flipped, 0, arm)
                self.assertEqual([t for t in picks if t <= k], [t for t in other if t <= k])

    def test_out_of_order_write_and_exclusive_cutoff(self):
        events = [s.Event(t, 24, 24, False, .2) for t in range(24)]
        events[0] = s.Event(0, 1, 7, True, .8)
        events[1] = s.Event(1, 1, 2, False, .2)
        events[2] = s.Event(2, 2, 3, False, .2)
        self.assertEqual(s.schedule(events, 0, "staged")[0][:3], (0, 3, 8))
        events[0] = s.Event(0, 1, 2, False, .2)
        self.assertEqual(s.schedule(events, 0, "staged")[0][:3], (0, 5, 8))
        events[0] = s.Event(0, 3, 1, False, .2)
        with self.assertRaises(ValueError):
            s.schedule(events, 0, "staged")

    def test_no_timing_advantage_in_stable_latent_outcomes(self):
        report = s.report(16)
        self.assertEqual(report, s.report(16))
        for key, cell in report["cells"].items():
            if key.startswith("stable"):
                self.assertEqual({m["latent_gain_micro"] for m in cell.values()}, {781.333333})
            for row in cell.values():
                self.assertEqual(sum(row["staged_better_tie_worse"]), 16)

    def test_require_matched_blocks(self):
        with self.assertRaises(ValueError):
            s.score(tuple(s.path(8, "stable", True)), tuple(range(8)))
