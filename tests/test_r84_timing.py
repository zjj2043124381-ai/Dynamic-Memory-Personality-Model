"""Development-only R84 audit, independent replay and timing counterexamples."""
import unittest
from statistics import fmean

from research.round84 import engine as m, audit, replay, witness


class TimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = m.fit()
        cls.people = [m.world(m.DEV[0], i, False, "usual") for i in range(m.N)]
        cls.keys = [x.public for x in cls.people]
        cls.tape = m.schedule(m.DEV[0], False)
        cls.result = audit.report(m.DEV[:2])

    def test_same_observable_history_incompatible_schedules(self):
        a = m.World(self.keys[0], 7, m._stamp(1), m._stamp(1), (1,)*9)
        b = a._replace(delay=1, targets=(0, 0, 0)+(1,)*6)
        self.assertEqual(a.public, b.public)
        self.assertEqual((a.now, a.later), (b.now, b.later))
        z = witness.witness()
        for case, w in (("stable", a), ("reversal", b)):
            for t, label in ((0, "early"), (3, "late")):
                y = m.effect(w, t)
                self.assertEqual(625*(y.corrected-y.spoiled), z["gross_micro"][case][label])
        for i in range(301):
            p = i/300
            self.assertGreaterEqual(max((1-p)*1875, 3750*p), z["minimax_regret"]-1e-9)

    def test_acquisition_never_sees_future(self):
        for scene in m.SCENES:
            other = [m.world(m.DEV[0], i, False, scene) for i in range(m.N)]
            visible = [x.public for x in other]
            self.assertEqual(visible, self.keys)
            baseline = m.allocate(self.keys, self.table, self.tape, "conditional")
            self.assertEqual(m.allocate(visible, self.table, self.tape, "conditional"), baseline)
        with self.assertRaises(ValueError):
            m.allocate(self.people, self.table, self.tape, "conditional")

    def test_support_and_blind_training(self):
        self.assertEqual(self.table, replay.refit())
        self.assertEqual(sum(v["n"] for k, v in self.table.items() if k[0] != 2), 3072)
        self.assertEqual(len(self.table), 96)
        for cell, x in self.table.items():
            self.assertGreater(x["n"], 0)
            self.assertLessEqual(x["corrected"]+x["spoiled"], 3*(x["n"]-x["expired"]))
            self.assertGreaterEqual(x["potential"], x["corrected"])

    def test_maturity_check_at_exact_boundary(self):
        w = m.World(self.keys[0], 2, m._stamp(1), m._stamp(1), (0, 1, 1, 1, 0))
        self.assertEqual(m.effect(w, 0).corrected, 3)
        self.assertEqual(m.effect(w, 3).spoiled, 1)
        self.assertEqual(m.effect(w, 3).expired, 0)
        self.assertEqual(m.effect(w._replace(delay=3), 3).after_end, 1)
        no_more = m.effect(w._replace(targets=(1, 0, None, None, None)), 3)
        self.assertEqual((no_more.expired, no_more.after_end, no_more.no_new), (1, 0, 1))

    def test_unknown_zero_horizon_and_uninformative_notice(self):
        w = m.World(self.keys[0], 1, m._stamp(0), m._stamp(1), ())
        self.assertEqual(m.effect(w, 0).expired, 1)
        self.assertEqual(m.effect(w, None).expired, 0)
        live = m.effect(w._replace(targets=(1,)), 0)
        self.assertEqual((live.expired, live.unchanged, live.corrected), (0, 1, 0))

    def test_equal_roster_and_dose(self):
        orders = {a: m.allocate(self.keys, self.table, self.tape, a)[0] for a in m.EQUAL}
        for arm, v in orders.items():
            self.assertEqual(len(v), m.QUOTA)
            self.assertEqual(v, replay.allocation(self.keys, self.table, self.tape, arm))
        for a in ("early", "late", "withheld", "random_time", "frozen_late"):
            self.assertEqual(orders[a].keys(), orders["conditional"].keys())
        for i, (t, use) in orders["withheld"].items():
            self.assertEqual(orders["conditional"][i][0], t)
            self.assertFalse(use)

    def test_residual_burden_identity_and_direct_replay(self):
        for w in self.people:
            for t in (0, 3, None):
                for use in (True, False):
                    r = m.effect(w, t, use)
                    self.assertEqual(tuple(r), replay.direct(w, t, use))
                    self.assertEqual(r.corrected+r.unchanged, sum(y == 1 for y in w.targets))
                    self.assertLessEqual(r.corrected+r.spoiled, m.LIMIT)

    def test_one_help_does_not_repair_prior_loss(self):
        w = m.World(self.keys[0]._replace(recovery=True), 1, m._stamp(1), m._stamp(1), (1,))
        gain = audit._gain(m.effect(w, 0))
        self.assertEqual(gain, 605)
        self.assertLess(gain, m.PRIOR)
        self.assertGreaterEqual(audit._gain(m.effect(w._replace(targets=(1, 1)), 0)), m.PRIOR)

    def test_all_audited_charges(self):
        for pair in self.result["scenes"].values():
            for p in pair.values():
                for arm in m.EQUAL:
                    a = p["arms"][arm]
                    self.assertEqual(a["operations"]["orders"], 16)
                    self.assertEqual(a["operations"]["accrued_fee"], 320)
                    self.assertEqual(a["operations"]["payload_bytes"], 256)
                    self.assertEqual(a["outcomes"]["people"], 32)
                self.assertEqual(p["arms"]["withheld"]["loss"]["mean"], 10.)
                self.assertEqual(p["arms"]["free"]["loss"]["mean"], 0.)
                self.assertAlmostEqual(p["late_minus_early"]["mean"],
                                       p["delay_only"]["mean"]+p["refresh_after_delay"]["mean"])

    def test_quota_ceiling(self):
        winners = m.ceiling(self.people)
        self.assertEqual(len(winners), m.QUOTA)
        total = sum(audit._gain(m.effect(self.people[i], when, use))
                    for i, (when, use) in winners.items())
        self.assertEqual(total, replay.optimal(self.people))
        for duo in self.result["scenes"].values():
            for phase in duo.values():
                self.assertGreaterEqual(phase["incremental_loss"]["ceiling"]["mean"], 0.)

    def test_calibration_and_fractional_tail(self):
        for p in self.result["scenes"]["usual"].values():
            for row in p["calibration"].values():
                self.assertAlmostEqual(row["expected_gain"],
                                       row["expected_avoided"]-row["expected_introduced"]-20)
                self.assertAlmostEqual(row["actual_gain"],
                                       row["realized_avoided"]-row["realized_introduced"]-20)
                self.assertAlmostEqual(row["expired"], row["endpoint_expired"]+row["no_further_match"])
                self.assertEqual(row["orders"], sum(part[0] for part in row["expiry_calibration"]))
        xs = [100, 88]+[-10]*30
        self.assertAlmostEqual(audit.risk(xs)["tail5"], fmean(sorted(xs*20)[-32:]))

    def test_expiry_ablation_changes_only_delivery_factor(self):
        for k in self.keys:
            for when in (0, 3):
                val = m.prediction(k, when, self.table)
                no_expiry = m.score(val, "ignore_expiry")+m.PRICE
                weighted = m.score(val, "conditional")+m.PRICE
                self.assertAlmostEqual(weighted, no_expiry*(1-val.expired))

    def test_invalid_exposure(self):
        for bad in ((), (84001,), (84009, 84009)):
            with self.assertRaises(ValueError):
                audit.report(bad)
        with self.assertRaises(ValueError):
            m.world(84001, 0, False, "null")
        with self.assertRaises(ValueError):
            m.allocate(self.keys, self.table, self.tape, "ceiling")
        for bad in (self.people[0]._replace(delay=0), self.people[0]._replace(now=b"")):
            with self.assertRaises(ValueError):
                m.effect(bad, 0)
