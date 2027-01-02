"""R81 synthetic regressions. Never access private packets or external data."""
import copy
from math import gcd
from pathlib import Path
import unittest
from unittest.mock import patch

from dmpm.account_holdout import digest
from dmpm.activation_cost import encode
from research.round41.cost import summarize
from research.round50 import cost
from research.round54 import ledger
from research.round75 import student
from research.round81 import context as c, replay as r


A = [0, 0, -1, 0]
B = [0, 1, -1, 0]
C = [1, 2, -1, 1]
Z = [0, 31, -1, 2]


def packet(train=False):
    if train:
        rows = [[i//3+1, f"d{i}", "fit", [[A, i%2], [A, int(i>2)], [B, i%2], [C, (i//2)%2]],
                 [[A, int(i < 2)], [B, int(i > 1)], [C, (i+1)%2]]] for i in range(8)]
        return dict(schema="r66-frozen-v1", stage="dev", rows=rows)
    rows = [[1, "cold", "test", [], [[A, 0], [Z, 1], [C, 0]]],
            [1, "short", "test", [[A, 1]], [[A, 1], [C, 0], [A, 1]]],
            [2, "repeat", "test", [[A, 0], [A, 0], [A, 1], [C, 1], [C, 1]], [[B, 1]]],
            [4, "alone", "test", [[Z, 1]], [[Z, 1], [B, 0]]]]
    peers = [[a, p, h] for a, p, _, h, _ in rows]
    peers += [[1, f"x{i}", [[A if i < 4 else B, 1]]] for i in range(10)]
    peers += [[2, f"y{i}", [[A if i < 5 else B, 0]]] for i in range(11)]
    return dict(schema="r66-frozen-v1", stage="test", rows=rows, peers=peers)


def chart(data, models, arm):
    h = c.compile_model(models, arm, data=data)
    return [list(c.forecasts(row, h)) for row in data["rows"]]


class R81Context(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = packet(True)
        cls.models = c.fit(cls.train)

    def setUp(self):
        self.data = packet()

    def forecast(self, a="raw_mixed"):
        return chart(self.data, self.models, a)

    def test_all_heads_train_serve(self):
        self.assertEqual(c.ARMS, r.ARMS)
        self.assertEqual(c.ANCHORS, r.ANCHORS)
        m = c.bind(self.data)
        for a in c.ARMS:
            single = c.fit(self.train, a)
            self.assertEqual(single, c.subset(self.models, a))
            self.assertEqual(c.losses(self.data, self.models, a), m.losses(self.data, single, a))
            h = m.compile_model(single, a)
            self.assertEqual([list(m.forecasts(row, h)) for row in self.data["rows"]], self.forecast(a))
        for a in c.PLAIN:
            self.assertEqual(student.losses(self.data, self.models[a], a), c.losses(self.data, self.models, a))

    def test_no_feedback_no_future_no_length(self):
        original = {a: self.forecast(a) for a in c.ARMS}
        for row in self.data["rows"]:
            row[4] = [[k] for k, y in row[4]]+[[Z]]
        for a in c.ARMS:
            self.assertEqual(original[a], [q[:-1] for q in self.forecast(a)])
        # A completely absent target is irrelevant to other people's predictions.
        self.data["rows"][1][4] = []
        for a in c.ARMS:
            self.assertEqual(original[a][0], self.forecast(a)[0][:-1])

    def test_no_person_id_signal(self):
        expected = {a: self.forecast(a) for a in c.ARMS}
        for row in self.data["rows"] + self.data["peers"]:
            row[1] += "salt"
        self.data["peers"].reverse()
        self.data["rows"].reverse()
        for a in c.ARMS:
            self.assertEqual(expected[a], self.forecast(a)[::-1])

    def test_first_person_removed_completely(self):
        for i in (6, 7):  # keep the positive-control shift inside the .05 cap
            self.data["peers"][i][2][0][1] = 0
        p = self.forecast("school")
        q = self.forecast("same_key")
        # The student's own changed signal must be removed even if it
        # changes which disjoint comparison group they belong to.
        self.data["rows"][1][3][:] = [[B, 0]]*111
        self.assertEqual(p[1], self.forecast("school")[1])
        self.assertEqual(q[1], self.forecast("same_key")[1])
        self.assertNotEqual(q[0], self.forecast("same_key")[0])
        self.assertEqual(self.forecast("raw_mixed")[3], self.forecast("logit")[3])
        self.assertEqual(self.forecast("raw_route")[3], self.forecast("logit")[3])

    def test_peer_duplicate_does_not_buy_precision(self):
        for i in (6, 7):
            self.data["peers"][i][2][0][1] = 0
        before = {a: self.forecast(a) for a in c.ARMS}
        self.data["peers"][5][2] *= 1000
        for arm in c.ARMS:
            self.assertEqual(self.forecast(arm), before[arm])
        self.data["peers"][5][2].append([A, 0])
        self.assertNotEqual(self.forecast("same_key"), before["same_key"])

    def test_repeating_focal_history_only_modifies_raw_head(self):
        old = {a: self.forecast(a) for a in c.ARMS}
        self.data["rows"][1][3] *= 7
        for a in (*c.CONTEXT, "personal", "offset"):
            self.assertEqual(old[a], self.forecast(a))
        self.assertNotEqual(old["logit"], self.forecast("logit"))

    def test_empty_unknown_and_abstention(self):
        self.assertEqual(self.forecast("offset")[0], self.forecast("personal")[0])
        self.assertNotEqual(self.forecast("raw_route")[0][0], self.forecast("logit")[0][0])
        self.assertEqual(self.forecast("raw_route")[0][1:], self.forecast("logit")[0][1:])
        rows = list(r.traces(self.data, self.models))
        self.assertEqual([x[1]["status"] for x in rows[0]], ["agree", "no_key", "no_subject"])
        self.assertEqual([x[1]["seen"] for x in rows[0]], [True, False, True])
        self.assertEqual(rows[3][0][1]["peers"], 0)
        # Unknown subjects cannot be joined through a null school.
        for rec in self.data["rows"]+self.data["peers"]:
            rec[0] = None
        self.assertEqual(self.forecast(), self.forecast("logit"))
        self.assertEqual(self.forecast("raw_pool"), self.forecast("logit"))

    def test_same_subject_and_matches_are_disjoint(self):
        _, b = list(r.traces(self.data, self.models))[0][0]
        self.assertEqual((b["peers"], b["matches"]), (11, 5))
        self.assertEqual(c.permission(7, 3, 500000000, 900000000), "weak")
        self.assertEqual(c.permission(7, 3, 500000001, -900000000), "conflict")
        self.assertEqual(c.permission(6, 3, 4000000000, 900000000), "thin")
        self.assertEqual(c.permission(7, 3, 500000001, 900000000), "agree")

    def test_missing_school_and_missing_fit_key_are_orthogonal(self):
        self.data["peers"].extend([[1, "help", [[Z, 0]]]])
        evidence = next(r.traces(self.data, self.models))
        self.assertFalse(evidence[1][1]["seen"])
        self.assertGreater(evidence[1][1]["matches"], 0)
        self.assertTrue(evidence[2][1]["seen"])
        self.assertEqual(evidence[2][1]["peers"], 0)

    def test_different_school_and_pooled_controls(self):
        subset = [rec for rec in self.data["peers"] if rec[0] != 4]
        self.data["peers"] = subset
        self.data["rows"].pop()
        self.assertEqual(self.forecast("raw_elsewhere"), self.forecast("raw_sham"))
        self.assertNotEqual(self.forecast("raw_sham"), self.forecast())
        self.data["rows"].pop()
        self.data["peers"] = [rec for rec in subset if rec[0] == 1]
        self.assertEqual(self.forecast(), self.forecast("raw_pool"))
        self.assertEqual(self.forecast("logit"), self.forecast("raw_elsewhere"))
        self.assertEqual(self.forecast("logit"), self.forecast("raw_sham"))

    def test_peer_set_required_for_complete_frame(self):
        roster = [r[:2] for r in self.data["peers"]]
        self.assertEqual(c.require_full(self.data, roster)["history_only"], 21)
        del self.data["peers"][-1]
        with self.assertRaises(ValueError):
            c.require_full(self.data, roster)
        self.data.pop("peers")
        with self.assertRaises(ValueError):
            c.require_full(self.data, roster)
        self.assertEqual(self.forecast("raw_route"), self.forecast("logit"))

    def test_reject_duplicates_and_cross_packet_reuse(self):
        head = c.compile_model(self.models, data=self.data)
        for case in ("duplicate", "changed", "missing"):
            d = copy.deepcopy(self.data)
            if case == "duplicate":
                d["peers"].append(d["peers"][2])
            elif case == "changed":
                d["peers"][1] = [2, "short", [[A, 0]]]
            else:
                del d["peers"][0]
            with self.assertRaises(ValueError):
                c.losses(d, self.models)
        with self.assertRaises(ValueError):
            list(c.forecasts([8, "cold", "test", [], [[A, 0]]], head))
        with self.assertRaises(ValueError):
            c.compile_model(self.models)
        with self.assertRaises(ValueError):
            c.fit(self.data)
        with self.assertRaises(ValueError):
            c.compile_model(self.models["raw_mixed"], "raw_route")

    def test_frozen_person_and_weak_subgroups(self):
        scores = {a: c.losses(self.data, self.models, a) for a in c.ARMS}
        stats = r.diagnostics(self.data, self.models, scores)
        self.assertEqual(stats["counts"]["roster"], 25)
        self.assertEqual(stats["paired"]["logit"]["short"]["cold"]["n"], 1)
        self.assertEqual(stats["paired"]["logit"]["short"]["short"]["n"], 3)
        self.assertGreater(stats["scored_only_minus_complete"]["raw_mixed"]["changed"], 0)
        self.assertNotIn("alone", str(stats))

    def test_replay_events_and_tamper(self):
        scores = {a: c.losses(self.data, self.models, a) for a in c.ARMS}
        evidence = r.compare(self.train, self.data, self.models, scores)
        self.assertLessEqual(evidence["score_error"], 1.e-12)
        independent = list(r.traces(self.data, self.models))
        for a in c.ARMS:
            for values, checkpoints in zip(self.forecast(a), independent, strict=True):
                for p, (ps, _) in zip(values, checkpoints, strict=True):
                    self.assertAlmostEqual(p, ps[a], places=12)
        scores["logit"][0] += .01
        with self.assertRaises(ValueError):
            r.compare(self.train, self.data, self.models, scores)
        bad = copy.deepcopy(self.models)
        bad["logit"]["fine"]["beta"][0] += .03
        with self.assertRaises(ValueError):
            r.compare(self.train, self.data, bad, scores)

    def test_ledger_rotation_and_digest_by_synthetic_receipt(self):
        """Pure format validation only. Never publish or use this as an actual bill."""
        arms, marker = c.ARMS, "synthetic"
        self.assertEqual((len(arms), gcd(4, len(arms))), (17, 1))
        params = {a: encode(self.models[a]) for a in arms}
        scores = {a: c.losses(self.data, self.models, a) for a in arms}
        bodies = {a: encode(v) for a, v in scores.items()}
        train, test = encode(self.train), encode(self.data)
        dev = dict(stage="dev", sha256=digest(train))
        meta = dict(stage="test", sha256=digest(test), counts=dict(scored=len(self.data["rows"])))
        lock = dict(models={"1": self.models}, development=dev)
        bill = dict(status="PARTIAL", release="BLOCKED", lock=marker,
                    platform="linux", python="3.12.0", psutil="7.0.0", test=meta, dev=dev,
                    models={a: digest(b) for a, b in params.items()},
                    scores={a: digest(b) for a, b in bodies.items()})
        files = {"test": {"blocks": test, "manifest": encode(meta)},
                 "dev": {"blocks": train, "manifest": encode(dev)}}
        for phase in ("serve", "full"):
            rows = {a: [] for a in arms}
            for trial in range(3):
                start = 4*trial
                for pos, a in enumerate(arms[start:]+arms[:start]):
                    size = len(test)+len(train if phase == "full" else params[a])
                    rows[a].append(dict(trial=trial, position=pos, fit_ns=1, cpu_ns=10,
                                        read_bytes=10, write_bytes=10, elapsed_ns=100,
                                        peak_rss_bytes=1000, payload_bytes=size,
                                        persisted_bytes=len(bodies[a])))
            bill[phase] = summarize(rows, arms, arms[1:])
        with patch.object(Path, "read_bytes", lambda p: files[p.parent.name][p.name]):
            ledger.check(bill, "test", lock, c)
            self.assertEqual(len(cost._verify(bill, scores, meta, lock, arms=arms,
                                              parameters=c.subset, lock_id=marker)), len(arms)-1)
            bill["full"]["arms"]["logit"]["runs"][2]["position"] += 1
            with self.assertRaises(ValueError):
                ledger.check(bill, "test", lock, c)

    def test_matched_support_and_unidentified_foreign_cells(self):
        probe = r.support_match(self.data, self.models)
        self.assertAlmostEqual(probe["local"], sum(c.losses(self.data, self.models))/4)
        self.assertEqual(probe["counts"]["queries"], 9)
        self.assertGreater(probe["counts"]["other_prediction"], 0)
        self.data["rows"] = self.data["rows"][:2]
        self.data["peers"] = [row for row in self.data["peers"] if row[0] == 1]
        unsupported = r.support_match(self.data, self.models)
        self.assertEqual(unsupported["foreign_mean"], unsupported["local"])
        self.assertGreater(unsupported["counts"]["unsupported"], 0)
        self.data.pop("peers")
        with self.assertRaises(ValueError):
            r.support_match(self.data, self.models)

    def test_conditioning_registry_on_targets_can_change_others(self):
        # All histories and labels of the focal person are fixed. One
        # peer loses every target. Only scored-only membership changes.
        self.data["peers"] = self.data["peers"][:4]
        before = self.forecast()[0]
        off = copy.deepcopy(self.data)
        del off["rows"][1]
        self.assertEqual(before, chart(off, self.models, "raw_mixed")[0])
        off.pop("peers")
        self.assertNotEqual(before, chart(off, self.models, "raw_mixed")[0])

    def test_raw_exchangeability_under_school_renumbering(self):
        for a in set(c.ARMS)-set(c.MISMATCH):
            renamed = copy.deepcopy(self.data)
            for row in renamed["rows"]+renamed["peers"]:
                row[0] = 99-row[0]
            self.assertEqual(self.forecast(a), chart(renamed, self.models, a))

    def test_clip_does_not_certify_prefix(self):
        # With zero local history, five exact and six other subject
        # donor votes support a wrong answer above the .008 budget.
        q = self.forecast("logit")[0][0]
        p = self.forecast("raw_mixed")[0][0]
        self.assertAlmostEqual(p-q, .05)
        self.assertGreater(p*p-q*q, .008)
        self.assertEqual(p, self.forecast("raw_route")[0][0])
