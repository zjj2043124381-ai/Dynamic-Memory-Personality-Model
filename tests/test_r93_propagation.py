"""Synthetic replay tests. No private TIMSS files needed."""
from copy import deepcopy
from itertools import combinations
from unittest import TestCase

import numpy as np

from dmpm.activation_cost import encode
from research.round81 import context
from research.round93 import index as idx, study as m

A = [0, 1, -1, 0]
B = [0, 2, -1, 2]
C = [1, 0, -1, 1]
Z = [1, 23, -1, 2]


def packet(training=False, groups=6):
    rows, peers = [], []
    for school in range(1, groups+1):
        for j in range(5):
            person = f"unit-{school}-{j}"
            history = ([] if not j else [[A, school % 2], [A, int(j > 2)],
                                         [B, j % 2], [C, int(school > 3)]])
            targets = [[A, int(school < 3)], [A, int(j > 1)], [C, int(j < 3)]]
            if not training:
                targets += [[Z, j % 2]]
            if j < 4:
                rows.append([school, person, "fit" if training else "test", history, targets])
            peers.append([school, person, history])
    return dict(schema="r66-frozen-v1", stage="dev" if training else "test",
                rows=rows, peers=peers)


class IndexControls(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = context.fit(packet(True))

    def setUp(self):
        self.data = packet()
        self.plan = idx.Projection(self.data, self.models)

    def test_all_school_full_reference(self):
        for s in self.plan.order:
            comparison = m.full_check(self.data, self.models, self.plan, omit=s)
            self.assertEqual(comparison["max_error"], 0)
            after = self.plan.counterfactual(omit=s)
            keep = self.plan.removal(omit=s)[self.plan.person]
            for arm in ("raw_mixed", "logit"):
                self.assertTrue(np.array_equal(after[arm][keep], self.plan.initial[arm][keep]))

    def test_missing_donor_two_to_one(self):
        panel = packet(groups=2)
        frame = idx.Projection(panel, self.models)
        m.full_check(panel, self.models, frame, omit=1)
        which = frame.removal(omit=1)[frame.person]
        values = frame.counterfactual(omit=1)
        for arm in ("raw_sham", "raw_elsewhere"):
            np.testing.assert_array_equal(values[arm][which], values["logit"][which])

    def test_actual_reassignment(self):
        for s in self.plan.order:
            forecast = self.plan.counterfactual(omit=s)
            original = self.plan.initial["raw_sham"]
            moved = abs(forecast["raw_sham"]-original) > 1e-14
            donor = (self.plan.loc[s]-1) % len(self.plan.order)
            mask = self.plan.removal(omit=s)[self.plan.person]
            self.assertFalse(np.any(moved & mask & (self.plan.school != donor)))

    def test_target_flip_no_access_in_nomination(self):
        d = deepcopy(self.data)
        for row in d["rows"]:
            row[4] = [[k, 1-y] for k, y in row[4]]
        q = idx.Projection(d, self.models)
        self.assertEqual(self.plan.source, q.source)
        self.assertEqual(m.schedules(self.plan), m.schedules(q))
        for arm in idx.ARMS:
            np.testing.assert_array_equal(q.initial[arm], self.plan.initial[arm])
        trimmed = deepcopy(self.data)
        trimmed["rows"] = trimmed["rows"][::2]
        self.assertEqual(idx.Projection(trimmed, self.models).source, self.plan.source)

    def test_single_source_scoped(self):
        for p in ("unit-3-0", "unit-3-1", "unit-3-4"):
            m.full_check(self.data, self.models, self.plan, revisions={p: None})
            after = self.plan.counterfactual(revisions={p: None})
            same = self.plan.school == self.plan.loc[3]
            for arm, mask in (("raw_mixed", ~same), ("raw_elsewhere", same)):
                retained = self.plan.removal(revisions={p: None})[self.plan.person] & mask
                np.testing.assert_array_equal(after[arm][retained], self.plan.initial[arm][retained])

    def test_complete_amendment_rebuild(self):
        before = encode(self.data)
        plans, count, overlap = m.schedules(self.plan)
        self.assertEqual(count, 1)
        self.assertLessEqual(overlap, count)
        for changes in plans.values():
            m.full_check(self.data, self.models, self.plan, revisions=changes)
        self.assertEqual(before, encode(self.data))
        self.assertIn("raw_mixed", m.repair(self.plan)["exact_random"])

    def test_duplicates_and_missing_peer(self):
        for fault in ("twice", "wrong", "no_peers"):
            d = deepcopy(self.data)
            if fault == "twice":
                d["peers"].append(d["peers"][0])
            elif fault == "no_peers":
                del d["peers"]
            else:
                d["peers"][0][0] = 5
            with self.assertRaises(ValueError):
                idx.Projection(d, self.models)

    def test_group_impact_public_only(self):
        result = m.analyze(self.data, self.models)
        self.assertNotIn(b"unit-", encode(result))
        self.assertEqual(result["school"]["routes"]["raw_mixed"]["moved_pairs"], 0)
        self.assertEqual(result["source"]["routes"]["raw_elsewhere"]["local_moves"], 0)
        self.assertEqual(result["source"]["routes"]["raw_mixed"]["remote_moves"], 0)
        self.assertEqual(len(result["school"]["contrasts"]), 10)

    def test_prior_roundoff_and_disjoint(self):
        data = [[A, 1], [A, 1], [A, 0], [B, 0]]
        facts = idx.residual(data, {})
        self.assertEqual(facts[0][tuple(A)], 166666667)
        self.assertEqual(facts[1][0], -166666667)
        a = idx.ballot(facts, [tuple(A), tuple(B), (0, 7, -1, 0), tuple(C)])
        self.assertEqual(a.tolist(), [[1, 166666667], [1, -500000000],
                                      [1, -166666667], [0, 0]])
        self.assertEqual(facts, idx.residual(data*5, {}))

    def test_history_only_without_scored_rows(self):
        extra = deepcopy(self.data)
        extra["peers"].append([20, "shadow", [[A, 1]]])
        q = idx.Projection(extra, self.models)
        held = q.removal(omit=20)
        self.assertTrue(held.all())
        self.assertEqual(m.full_check(extra, self.models, q, omit=20)["max_error"], 0)
        self.assertEqual(m.sweep(q, [20])["without_scored_removal"], 1)


class Amendments(TestCase):
    def test_not_yet_effective_and_never_resurrected(self):
        old = idx.Event("x", 2, 0, 9, [[A, 0]])
        later = idx.Event("x", 3, 1, 2, [[A, 1]])
        for changes in ([old, later], [later, old, later], [later, later, old]):
            self.assertEqual(idx.versioned(changes, 0)["x"], old.history)
            self.assertEqual(idx.versioned(changes, 1)["x"], later.history)
            self.assertIsNone(idx.versioned(changes, 2)["x"])
        new = idx.Event("x", 4, 3, 5, [[A, 0], [B, 0]])
        self.assertEqual(idx.versioned([new, later, old], 3)["x"], new.history)
        with self.assertRaises(ValueError):
            idx.versioned([old, old._replace(history=None)], 0)

    def test_bad_ticks(self):
        event = idx.Event("a", 5, 0, 3, None)
        for bad in (event._replace(version=0), event._replace(end=0), event._replace(start=True)):
            with self.assertRaises(ValueError):
                idx.versioned([bad], 1)
        with self.assertRaises(ValueError):
            idx.versioned([], -1)

    def test_randomization_exactly_matches_enumeration(self):
        rng = np.random.default_rng(93001)
        groups = np.array([0]*7+[1]*4+[2]*8+[3]*13+[4]*5+[5]*8)
        a, b = rng.random((2, len(groups)))
        policy = np.where(groups < 2, b, a)
        result = m.randomization(a, b, policy, groups, 6, 2)
        all_trials = np.array([policy-np.where(np.isin(groups, subset), b, a)
                               for subset in combinations(range(6), 2)])
        self.assertAlmostEqual(result["mean"], all_trials.mean())
        self.assertAlmostEqual(result["variance_of_mean"], all_trials.mean(axis=1).var())
        self.assertAlmostEqual(result["paired_tail05"], m.tail(all_trials.ravel()))
        self.assertAlmostEqual(result["prob_harmed"], (all_trials > 1e-14).mean())

    def test_no_unselected_factors(self):
        values = np.array([1., 2.])
        with self.assertRaises(ValueError):
            m.randomization(values, values, values+1, np.array([0, 1]), 2, 1)
