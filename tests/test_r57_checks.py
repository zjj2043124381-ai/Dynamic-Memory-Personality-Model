"""R57 synthetic checks. No learner files or fitted coefficients required."""
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import prod
from unittest import TestCase

from dmpm import forward_memory as m
from research.round57 import stress


@lru_cache(None)
def squared(bits, label):
    return (Fraction(1 + sum(bits[-5:]), 3 + len(bits[-5:])) - label) ** 2


def realized(n, kind, regime, arm):
    """Enumerate every binary answer, including the last one, with exact masses."""
    extra = int(kind == "independent")
    total = harmed = gain = 0
    for p in (1, 4):
        q = p if regime == "stable" else 5 - p
        rates = (p,) * (n + extra + 1) + (q, q)
        for bits in product((0, 1), repeat=len(rates)):
            mass = prod(r if x else 5 - r for r, x in zip(rates, bits, strict=True))
            old = bits[:n]
            report = bits[n] if extra else old[0]
            if kind == "fix":
                old = (1 - report,) + old[1:]
            elif kind == "false_fix":
                report = 1 - report
            append = extra or arm == "append"
            new = old + (report,) if append else (report,) + old[1:]
            delta = -5 if not append and kind == "copy" else -30
            for y in bits[-3:]:
                delta += 1_000_000 * (squared(old, y) - squared(new, y))
                old, new = old + (y,), new + (y,)
            total += mass
            gain += mass * delta
            harmed += mass * (delta < 0)
    return total, gain / total, Fraction(harmed, total)


class IndependentChecks(TestCase):
    def test_all_48_arms_and_realized_harm(self):
        cells = stress.report()["cells"]
        for n, kind, regime, arm in product(
            (1, 2, 5), ("copy", "independent", "fix", "false_fix"),
            ("stable", "reversal"), ("source", "append")
        ):
            name = f"{n}_{kind}_{regime}"
            with self.subTest(cell=name, arm=arm):
                total, gain, harmed = realized(n, kind, regime, arm)
                self.assertEqual(total, 2 * 5 ** (n + (kind == "independent") + 3))
                summary = cells[name][arm]
                self.assertAlmostEqual(float(gain), summary["net_three"], delta=5.1e-7)
                if name == "2_fix_reversal" and arm == "append":
                    self.assertGreater(gain, 0)
                    self.assertEqual(harmed, Fraction(5552, 10000))
                    self.assertEqual(summary["negative_path_mass"], .66)

    def test_smoothing_alone_changes_apparent_winner(self):
        history = (0, 0, 1, 0, 1)
        ema = .5
        for value in history:
            ema = (ema + value) / 2
        self.assertEqual(ema, .640625)
        # One common next label. Refitting a prior per tail changes this question.
        for k in range(1, 6):
            s = m.State(.5)
            for value in history[-k:]:
                s.update(0, value)
            self.assertEqual(s.window(), (1 + sum(history[-k:])) / (3 + k))
            self.assertGreater((1 - s.window()) ** 2, (1 - ema) ** 2)
            other = (1 + sum(history[-k:])) / (2 + k)
            self.assertEqual(other > ema, k == 1)

    def test_replacement_differs_from_an_independent_source(self):
        same, other = m.State(1/3), m.State(1/3)
        for h, key in ((same, 0), (other, 1)):
            h.update(0, 1)
            h.update(0, 1)
            h.update(key, 0)
            self.assertEqual(h.window(), .5)
        self.assertEqual(same.latest, {0: 0})
        self.assertEqual(other.latest, {0: 1, 1: 0})
        # Unseen query key isolates the pooled forecast from its local readout.
        self.assertLess(same.source(2), 1/3)
        self.assertGreater(other.source(2), 1/3)

    def test_missing_future_terms_are_not_identified_zero_gains(self):
        # A=(1,1,1), B=(-1,missing,missing), both missing gains in [-2,2].
        observed = (1, 1, 1, -1)
        self.assertEqual(sum(observed) / len(observed), .5)
        totals = [sum(observed) + x + y for x, y in product((-2, 2), repeat=2)]
        self.assertEqual([min(totals)/2, max(totals)/2], [-1, 3])
        self.assertEqual([min(totals)/6, max(totals)/6], [-1/3, 1])
        first, summed = m.shadow([(.5, 1)], 0, 1)
        self.assertEqual(first, summed)
        self.assertLess(m.shadow([(.5, 1), (.5, 0), (.5, 0)], 0, 1)[1], 0)

    def test_delayed_feedback_requires_unsettled_reserve(self):
        # Synthetic charged ledger only. R57 live replay assumes prompt labels.
        # The pre-screen below is a different policy: rejected steps pay a probe.
        def simulate(full):
            due = (4, 2, 3)
            posted, costs = [], []
            for t in (1, 2, 3):
                visible = sum(cost if full or a < t else fee for a, cost, fee in posted)
                maximum = round(1e6 * m.risk(.5 + m.STEP, .5, .5, m.PROBE + m.MOVE))
                move = visible + maximum <= m.LIMIT * 1e6
                fee = 5 + 25 * move
                posted.append((due[t-1], fee + 4016 * move, fee))
                costs.append(sum(cost for _, cost, _ in posted))
            return costs
        self.assertEqual(simulate(True), [4046, 4051, 4056])
        self.assertEqual(simulate(False), [4046, 8092, 8097])

    def test_real_gate_rejects_before_probe_and_funds_only_from_balance(self):
        h = m.State(.5)
        for k, y in enumerate((1, 0, 1)):
            h.update(k, y)
        model = {"table": {"dir1": [(.01, 0, 0)] * 2}}
        def decision(balance):
            return m.gate(h, 3, .5, .6, 3, balance, model, "forward")[:3]
        self.assertEqual(decision(.004046), (0, 0., "budget"))
        self.assertEqual(decision(-.003954), (1, m.MOVE + m.PROBE, "move"))
        self.assertEqual(decision(.008 - .004046)[0], 1)
        self.assertEqual(decision(.008 - .004046 + 1e-9)[0], 0)

    def test_cheaper_median_does_not_buy_a_failed_rotation_or_cpu(self):
        from research.round41.cost import summarize

        arms = m.ARMS
        rows = {}
        for i, arm in enumerate(arms):
            # Lower wall time wins two out of three trials against W.
            wall = {"forward": (8, 8, 11), "window": (10, 10, 10)}.get(arm, (12,) * 3)
            rows[arm] = [
                dict(elapsed_ns=t * 10**8, cpu_ns=10**8 if arm == "dynamic_q" else 2 * 10**8,
                     read_bytes=40, write_bytes=8, peak_rss_bytes=2**26, fit_ns=0,
                     payload_bytes=40, persisted_bytes=8, trial=j, position=(i-4*j) % len(arms))
                for j, t in enumerate(wall)
            ]
        bill = summarize(rows, arms, arms[1:])
        self.assertTrue(bill["within_caps"])
        self.assertLess(bill["arms"]["forward"]["median_units"],
                        bill["arms"]["window"]["median_units"])
        for other in arms[1:]:
            self.assertEqual(bill["paired_cost_pass"][other],
                             other not in ("dynamic_q", "window"))
        self.assertFalse(bill["strict_cost"])
