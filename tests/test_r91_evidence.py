"""R91 synthetic developer checks. No held seeds and no timing."""
from collections import Counter
from copy import deepcopy
from itertools import product
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from dmpm.activation_cost import encode
from research.round91 import cohort as c, engine as e, replay as r, study, meter

MODEL = tuple((100, -i, -13, -50+i, 34) for i in range(24))
LOCK = "b"*40


class Decisions(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [c.batch(c.DEV[0], 1, t) for t in range(e.T)]
        cls.rules = e.table(MODEL)
        cls.oracle = r.rules(MODEL)

    def test_complete_table_by_enumeration(self):
        for i, badge, channel in product(range(24), (0, 1), e.ROUTES):
            raw = self.rules[i, badge, channel]
            opt, value = self.oracle[i, badge, channel]
            self.assertEqual(raw.after, opt)
            self.assertEqual(raw.value+10000*max(0, sum(MODEL[i][1:])), value)

    def test_perfect_intent_can_fail_witness(self):
        # Fitted marginal ordering from R88 one-hop cell 8. Even an
        # exact positive intent cannot overcome false links in that cell.
        g = (-106, -69, -560, 58)
        self.assertLess(g[2]+g[3], 0)
        self.assertGreater(g[3], 0)
        self.assertLess(g[1]+g[3], 0)
        test = ((121, -31, -5, -403, 56),)*24
        table = e.table(test)
        self.assertFalse(any(table[0, 1, "I"].after))
        self.assertTrue(table[0, 1, "V"].after[1])
        self.assertFalse(any(table[0, 1, "B"].after))
        self.assertFalse(table[0, 0, "V"].after[1])

    def test_exact_positive_boundary_tie_abstains(self):
        # At nominal 86%, -43*(.14)+7*(.86) == 0.
        model = ((100, 0, 0, -43, 7),)*24
        self.assertFalse(e.table(model)[1, 0, "V"].after[1])
        self.assertTrue(e.table(model)[1, 1, "V"].after[1])

    def test_heldout_inputs_and_bad_packets(self):
        self.assertFalse(set(c.FRESH) & set(c.DEV))
        for args in ((1, 0, 0), (91001, 0, -1), (91002, 0, 12), (91001, 4, 6)):
            with self.assertRaises(ValueError):
                c.batch(*args)
        for packet in (bytes([2, 1]), bytes([0, 2]), bytes([3, 0]), b"", b"abc"):
            with self.assertRaises(ValueError):
                e.unpack(packet, "V")
        with self.assertRaises(ValueError):
            e.table(((19, 0, 0, 0, 1),)*24)

    def test_renewal_and_substitution(self):
        for b in self.rows:
            self.assertEqual(b.work["withdrawals"], 2)
            self.assertEqual(b.work["stale"], 5)
            self.assertEqual(b.work["blocked_expired"], 2)
            self.assertEqual(len(e.seats(b.visible)), 3)
            for x, z in zip(b.visible, b.private, strict=True):
                if z.key.kind in ("renew", "expired", "withdraw"):
                    self.assertEqual(x.hops, 1)
                    self.assertEqual(z.chain, z.key.kind == "renew")
                self.assertEqual(z.matched, z.chain and z.key.intended)

    def test_full_same_seats_equal_fees_independent_replay(self):
        positions = [e.seats(b.visible) for b in self.rows]
        for mode, arm in product(c.MODES, e.ARMS):
            traces = list(study.play(self.rows, self.rules, arm, mode))
            with patch.object(e.Controller, "purchase", side_effect=AssertionError), \
                    patch.object(c, "contact", side_effect=AssertionError):
                self.assertTrue(r.verify(self.rows, MODEL, arm, mode, traces, self.oracle))
            self.assertEqual(positions, [tuple(x[0] for x in row[0]) for row in traces])
            totals, stages = study.evaluate(self.rows, traces)
            self.assertEqual((totals["price"], totals["contacts"], totals["frame_bytes"]), (144, 36, 72))
            self.assertEqual(totals["feedback_bytes"], 30)
            self.assertEqual(sum(stage["charged"] for stage in stages.values()), totals["charged"])
            self.assertEqual(totals["wrong_source"]+totals["wrong_content"]+totals["correct"]
                             +totals["rejections"], 144)

    def test_signed_cost_replay(self):
        traces = list(study.play(self.rows, self.rules, "chain", "stable"))
        counts, _ = study.evaluate(self.rows, traces)
        self.assertTrue(r.check_scores(self.rows, traces, counts))
        for item in ("charged", "price", "brier", "wrong_source"):
            fake = counts.copy()
            fake[item] += 1
            with self.assertRaises(ValueError):
                r.check_scores(self.rows, traces, fake)

    def test_stop_and_delayed_recovery(self):
        x = self.rows[0].visible
        for arm in ("dynamic", "latch"):
            ai = e.Controller(arm, self.rules)
            for t, evidence in enumerate((b"", b"", bytes([4]*3), bytes([5, 0, 0]), bytes([5, 0, 0]))):
                plan = ai.purchase(t, x, evidence)
                if t in (2, 3):
                    self.assertEqual(ai.block, {"I"})
                    self.assertTrue(all(route == "V" if take else route == "I" for _, route, take in plan))
                if t == 4:
                    self.assertEqual("I" in ai.block, arm == "latch")
                with self.assertRaises(ValueError):
                    ai.purchase(t, x, evidence)
                ai.settle([bytes([0, 0])]*3)
            with self.assertRaises(ValueError):
                ai.settle([bytes([0, 0])]*3)

    def test_clocks(self):
        ai = e.Controller("dynamic", self.rules)
        with self.assertRaises(ValueError):
            ai.purchase(1, self.rows[0].visible, b"")
        with self.assertRaises(ValueError):
            ai.purchase(0, self.rows[0].visible, bytes([0, 0, 0]))
        ai.purchase(0, self.rows[0].visible, b"")
        with self.assertRaises(ValueError):
            ai.settle([b""]*3)

    def test_future_draw_and_label_invariance(self):
        original = list(study.play(self.rows, self.rules, "dynamic", "stable"))
        changed = []
        for t, b in enumerate(self.rows):
            fields = []
            for z in b.private:
                draws = (99,)*6 if t >= 6 else z.draws
                fields.append(z._replace(draws=draws, key=z.key._replace(label=0)))
            changed.append(b._replace(private=tuple(fields)))
        new = list(study.play(changed, self.rules, "dynamic", "stable"))
        self.assertEqual(original[:6], new[:6])
        # The first changed response is at 6. Before collecting its delayed
        # audit at 8, both slot and channel decisions must still coincide.
        self.assertEqual([q[0] for q in new[:8]], [q[0] for q in original[:8]])

    def test_no_duplicate_authority(self):
        for kind in ("copy", "hidden"):
            no = list(study.play(self.rows, self.rules, "paid_ignore", kind))
            main = list(study.play(self.rows, self.rules, "static", kind))
            for a, b in zip(main, no, strict=True):
                self.assertEqual(a[1], b[1])
                if kind == "copy":
                    self.assertEqual(a[-1], b[-1])

    def test_tamper_rejected(self):
        items = list(study.play(self.rows, self.rules, "dynamic", "drift_both"))
        for idx, bad in ((0, ()), (1, (b"",)*3), (3, b"bad"), (4, ("I","V")), (5, ())):
            copy = list(items)
            head = list(copy[0])
            head[idx] = bad
            copy[0] = tuple(head)
            with self.assertRaises(ValueError):
                r.verify(self.rows, MODEL, "dynamic", "drift_both", copy, self.oracle)

    def test_one_audit_channels(self):
        for mode, expected in (("stable", 60), ("one_audit", 30), ("copy", 0)):
            seq = list(study.play(self.rows, self.rules, "joint", mode))
            totals, _ = study.evaluate(self.rows, seq)
            self.assertEqual(totals["feedback_bits"], expected)

    def test_fractional_paired_tail(self):
        self.assertAlmostEqual(study.tail([100, 40]+[0]*28), 80/study.UNIT)


class Meter(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.info = meter.design(LOCK, False)
        with patch.object(c, "fit", return_value=MODEL):
            cls.inputs = meter.payloads(cls.info)
        jobs = []
        for step in meter.schedule(cls.info):
            b, expected = cls.inputs[step["arm"]]
            actual, ops = meter.serve(b.splitlines(), step["arm"])
            if actual != expected:
                raise AssertionError("test packet mismatch")
            jobs.append(dict(step, ops=ops, source=meter.digest(b), outcome=meter.digest(actual),
                             payload_bytes=len(b), persisted_bytes=len(actual), elapsed_ns=2,
                             cpu_ns=1, peak_rss_bytes=1, read_bytes=2, write_bytes=3))
        cls.receipt = meter.pack(cls.info, jobs, meter._environment(), cls.inputs)

    def test_equal_input_lengths_and_no_labels(self):
        self.assertEqual(len(set(len(source) for source, _ in self.inputs.values())), 1)
        for source, _ in self.inputs.values():
            self.assertNotIn(b"label", source)
            self.assertNotIn(b"role", source)
            self.assertNotIn(b"endpoint", source)
        with patch.object(meter, "payloads", return_value=self.inputs), \
                patch.object(meter, "call", side_effect=AssertionError):
            self.assertTrue(meter.verify(self.receipt, LOCK))
        self.assertFalse(self.receipt["strict_cost"])
        self.assertIsNone(self.receipt["gates"]["paired"])

    def test_order_tamper_even_with_updated_hash(self):
        for k, value in (("ops", {}), ("serial", False), ("outcome", "0"*64), ("source", "0"*64),
                         ("peak_rss_bytes", -1), ("cpu_ns", True)):
            bill = deepcopy(self.receipt)
            bill["jobs"][0][k] = value
            del bill["digest"]
            bill["digest"] = meter.digest(encode(bill))
            with self.assertRaises(ValueError), patch.object(meter, "payloads", return_value=self.inputs):
                meter.verify(bill, LOCK)

    def test_schedule_no_time_or_dataset(self):
        schedule = list(meter.schedule({"trials": 3}))
        self.assertEqual(len(schedule), 33)
        self.assertEqual([s["arm"] for s in schedule if s["position"] == 0],
                         [e.ARMS[j] for j in (0, 4, 8)])
        with self.assertRaises(FileExistsError):
            meter.measure(LOCK, Path(__file__))
        with self.assertRaises(ValueError):
            meter.design("", True)

    def test_missing_os_counter_blocks_gate(self):
        rows = deepcopy(self.receipt["jobs"])
        rows[0]["read_bytes"] = None
        bill = meter.pack(self.info, rows, meter._environment(), self.inputs)
        self.assertFalse(bill["gates"]["complete"])
