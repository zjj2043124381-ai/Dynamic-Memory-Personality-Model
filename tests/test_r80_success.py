"""R80 synthetic development checks. Strictly disjoint from formal seeds."""
from copy import deepcopy
from statistics import fmean
import unittest

from research.round80 import model as m, audit, meter


class SuccessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = m.fit()
        cls.wire, cls.truth = m.archive(m.DEV[0], 0, "selected")

    def test_narrow_fit_and_partitions(self):
        self.assertGreater(self.model["examples"], 100)
        self.assertEqual(m.fit("blind")["base"], self.model["base"])
        self.assertEqual(m.fit("sparse")["sparse"], self.model["sparse"])
        self.assertEqual(m.fit("expert"), {})
        self.assertFalse(set(m.FIT) & set(m.DEV))
        for args in [(m.DEV[0], 0, "train"), (m.FIT[0], 0, "null"), (m.DEV[0], -1, "selected")]:
            with self.assertRaises(ValueError):
                m.archive(*args)
        for args in [[], [m.FIT[0]], [m.DEV[1]]*2]:
            with self.assertRaises(ValueError):
                audit.report(args)
            with self.assertRaises(ValueError):
                meter.measure(args)

    def test_four_actual_reads(self):
        for arm in m.ARMS:
            paid = dict(reads=0, bytes=0)
            m.run(self.wire, self.model, arm, paid)
            self.assertEqual(paid, dict(reads=192, bytes=3072))
        q = self.wire[0].request
        with self.assertRaises(ValueError):
            m.open_four(q._replace(refs=q.refs[:-1]))
        bad = q.refs[3]._replace(value=b"")
        with self.assertRaises(ValueError):
            m.open_four(q._replace(refs=(*q.refs[:3], bad)))
        flipped = q.refs[3]._replace(value=m._bit(1-q.refs[3].value[0]))
        with self.assertRaises(ValueError):
            m.open_four(q._replace(refs=(*q.refs[:3], flipped)))

    def test_eligibility_and_actual_deletion_of_future(self):
        for k in (0, 1, 7, 8, 23, 47):
            self.assertEqual([n.slot for n in self.wire[k].ready],
                             [j for j, t in enumerate(self.truth) if t.checked and j+t.delay == k])
        for arm in m.ARMS:
            self.assertEqual(m.run(self.wire[:17], self.model, arm),
                             m.run(self.wire, self.model, arm)[:17])
        impossible = m.Notice(0, True, False, .7, False)
        for r in (impossible, impossible._replace(propensity=0), impossible._replace(slot=-1)):
            bad = self.wire[0]._replace(ready=(r,))
            with self.assertRaises(ValueError):
                m.run((bad,), self.model, "dual")
        bad = self.wire[1]._replace(ready=(impossible, impossible))
        with self.assertRaises(ValueError):
            m.run((self.wire[0], bad), self.model, "dual")

    def test_no_matured_evidence(self):
        empty = [x._replace(ready=()) for x in self.wire]
        expected = m.run(empty, self.model, "blind")
        for arm in ("dual", "fast", "slow", "copies", "logs", "probes", "veto", "bounded"):
            self.assertEqual(m.run(empty, self.model, arm), expected)

    def test_conditional_independence_and_saturation(self):
        # p(alternative right)=.1 and tag correctness .73 leaves odds below one.
        self.assertLess(m._tilt(.1, 1, .73), .5)
        self.assertGreater(m._tilt(.32, 1, .73), .5)
        self.assertEqual(m._tilt(.32, 0, .5), .32)
        for s, z in zip(*m.archive(m.DEV[0], 0, "saturated"), strict=True):
            signal = m.open_four(s.request)
            self.assertEqual(z.probability > .5, signal.support == 1)

    def test_history_before_mark_switch_is_fixed(self):
        wire, truth = m.archive(m.DEV[0], 0, "selected", True)
        edits = 0
        for a, b, y, z in zip(self.wire, wire, self.truth, truth, strict=True):
            self.assertEqual(a.ready, b.ready)
            self.assertEqual(y.alternative_right, z.alternative_right)
            self.assertEqual((y.logged, y.paid, y.delay), (z.logged, z.paid, z.delay))
            edits += z.flipped
            self.assertEqual(a.request.refs[1].success != b.request.refs[1].success, z.flipped)
        self.assertGreater(edits, 0)
        self.assertLess(edits, m.T)

    def test_local_mark_inversion_without_history_change(self):
        for arm in m.ARMS:
            t = 31
            target = self.wire[t]
            moved = tuple(r._replace(success=not r.success) if j < 2 else r
                          for j, r in enumerate(target.request.refs))
            changed = target._replace(request=target.request._replace(refs=moved))
            before = m.run(self.wire[:t+1], self.model, arm)[-1]
            after = m.run((*self.wire[:t], changed), self.model, arm)[-1]
            self.assertEqual(before.inverted_mark, after.use)
            self.assertEqual(before.evidence, after.evidence)

    def test_exact_prefix_reproduction(self):
        for arm in m.ARMS:
            a = m.run(self.wire, self.model, arm)
            self.assertEqual(audit.verify(self.wire, self.truth, self.model, arm, a), 48)
            with self.assertRaises(ArithmeticError):
                audit.verify(self.wire, self.truth, self.model, arm, (*a[:-1], a[-1]._replace(probability=42)))

    def test_reversal_and_bounded_risk(self):
        wire, key = m.archive(m.DEV[1], 4, "reverse")
        left = m.run(wire, self.model, "bounded")
        right = m.run(wire, self.model, "blind")
        self.assertLessEqual(sum(a.use != b.use for a, b in zip(left, right, strict=True)), 2)
        # Worst labels adversarially favor blind at every disagreement.
        self.assertLessEqual(.5*sum(a.use != b.use for a, b in zip(left, right, strict=True))
                             +m.CHECKS*m.PRICE, 1.075)
        self.assertEqual(sum(z.paid for z in key), 6)

    def test_replayed_sufficient_statistics(self):
        a, b = m.Evidence(), m.Evidence()
        for z in (a, b):
            z.add(2, True, 1., 1)
            self.assertEqual(z.probability(4, "dual"), .5)
        a.add(6, False, 2., 1)
        a.add(3, True, 3., 1)
        b.add(3, True, 3., 1)
        b.add(6, False, 2., 1)
        for arm in ("dual", "fast", "slow"):
            self.assertAlmostEqual(a.probability(9, arm), b.probability(9, arm))
        self.assertLess(abs(a.probability(30, "fast")-.5), abs(a.probability(9, "fast")-.5))

    def test_logged_choice_versus_random_probe(self):
        # In this development path, biased observation inflates the
        # logged mean. Compare with the first 40 slots (maturity guarantee).
        paths = {a: m.run(self.wire, self.model, a) for a in ("blind", "sparse", "success")}
        totals = audit.off_policy(self.wire, self.truth, paths)
        out = audit.estimands(totals)
        self.assertEqual(out["slots"], 40)
        self.assertLessEqual(out["log_bounds"][0], out["target"])
        self.assertGreaterEqual(out["log_bounds"][1], out["target"])
        self.assertGreater(out["raw_log_mean"], out["target"])
        self.assertAlmostEqual(out["target"], fmean(
            .5*(int(paths["blind"][i].use != self.truth[i].alternative_right)-
                int(paths["success"][i].use != self.truth[i].alternative_right)) for i in range(40)))

    def test_summary_unit_and_coverage(self):
        run = audit.report(m.DEV[:1], profiles=1)
        self.assertFalse(run["all_gates"])
        for scene, s in run["scenes"].items():
            self.assertEqual(s["replay_checks"], 48*2*len(m.ARMS))
            self.assertEqual(s["profiles"], 1)
            self.assertEqual(s["sampling"]["audited"], 6)
            self.assertEqual(s["perturbation"]["blind"]["propagated"], 0)
            for a, row in s["clean"].items():
                self.assertAlmostEqual(row["actual_increment"], s["clean"]["blind"]["brier"]-row["brier"])
                self.assertEqual(row["overrides"], row["regressions"]+row["corrections"])
                self.assertEqual(row["slots"], sum(k[0] for k in row["calibration"]))

    def test_same_observed_history_opposite_true_values(self):
        # 40 eligible slots, label approval observed on only ten.
        # Unlogged outcomes can all agree, or all disagree. Their known
        # decision signs coincide. The observed log is identical.
        x = m.Forecast(.5, False, False, 0)
        paths = {"blind": [x]*48, "sparse": [x]*48,
                 "success": [x._replace(use=True)]*48}
        endpoints = []
        for hidden in (False, True):
            labels = [m.Truth(i < 10 or hidden, .5, i < 10, i < 10, False, 1, False)
                      for i in range(48)]
            v = audit.estimands(audit.off_policy(self.wire, labels, paths))
            self.assertEqual(v["raw_log_mean"], .5)
            self.assertEqual(v["log_bounds"], [-.25, .5])
            endpoints.append(v["target"])
        self.assertEqual(endpoints, [-.25, .5])

    def test_exact_probe_reconstruction(self):
        # Enumerate a one-in-eight independent audit on each of six blocks.
        # Averaging the eight deterministic shifts gives exact inclusion.
        paths = {a: m.run(self.wire, self.model, a) for a in ("blind", "sparse", "success")}
        totals = []
        for shift in range(8):
            labels = [z._replace(paid=j % 8 == shift, checked=z.logged or j % 8 == shift)
                      for j, z in enumerate(self.truth)]
            totals.append(audit.estimands(audit.off_policy(self.wire, labels, paths)))
        for kind in ("probe_ht", "probe_aug"):
            self.assertAlmostEqual(fmean(z[kind] for z in totals), totals[0]["target"])

    def test_billing_drift(self):
        bill = dict(seeds=list(m.DEV[:1]), trials=1, status="PARTIAL", release="BLOCKED",
                    strict_cost=False, rows={})
        for i, arm in enumerate(m.ARMS):
            paid = {} if arm in ("expert", "success") else self.model
            row = meter.traces(arm, bill["seeds"], paid)
            row.update(arm=arm, position=i, trial=0, outer_ns=row["service_ns"]+10, cpu_ns=0,
                       rss=100, model_bytes=0, model_sha="", fit_ns=10)
            bill["rows"][arm] = [row]
        self.assertTrue(meter.verify(bill))
        for key in ("reads", "payload_bytes", "audits", "slots", "position", "notices"):
            c = deepcopy(bill)
            c["rows"]["dual"][0][key] += 1
            with self.assertRaises(ValueError):
                meter.verify(c)
        with self.assertRaises(ValueError):
            meter.check_traces(bill)
