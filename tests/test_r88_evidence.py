"""Fast R88 developer controls. No formal seeds or process clocks."""
from collections import Counter
from itertools import combinations, product
from unittest import TestCase
from unittest.mock import patch

from dmpm.activation_cost import encode
from research.round88 import replay as r, scene as s, policy as p, study as a


def fake_model():
    # Nondegenerate positive and negative cells, including exact zero utility.
    return tuple(p.Cell(100+i, -100-i, 100+16*(i % 3)-20) for i in range(24))


class Fixture(TestCase):
    def test_no_grade_or_key_in_visible(self):
        batch = s.sheet(s.DEV[0], 0)
        self.assertEqual(s.Visible._fields, ("bit", "hops", "split", "cue", "quality", "badge", "tie"))
        self.assertEqual(len(batch.visible), 12)
        self.assertEqual(len(set(row.tie for row in batch.visible)), 12)
        self.assertEqual(batch.work["withdrawals"], 2)
        self.assertEqual(batch.work["stale"], 5)
        self.assertEqual(batch.work["queries"], 48)
        self.assertEqual(batch.work["blocked_expired"], 2)
        self.assertEqual(batch.work["payload_bytes"], 16*batch.work["reads"])
        for x, (y, ok) in zip(batch.visible, batch.truths, strict=True):
            if y.kind in ("expired", "withdraw", "redirect", "conflict"):
                self.assertFalse(ok)
            else:
                self.assertEqual(ok, y.intended)
            self.assertEqual(x.bit < 0, y.kind == "conflict")
        self.assertEqual(batch, s.sheet(s.DEV[0], 0))

    def test_disjoint_sets_and_invalid_use(self):
        self.assertFalse(set(s.FIT) & set(s.DEV))
        self.assertFalse((set(s.FIT) | set(s.DEV)) & set(s.FRESH))
        for bad in ((0, 0), (s.DEV[0], -1), (s.DEV[0], True)):
            with self.assertRaises(ValueError):
                s.wire(*bad)
        with self.assertRaises(ValueError):
            a.report(fresh="no")

    def test_fit_uses_only_training_and_no_oracle_draws(self):
        calls = []

        def design(seed, person):
            calls.append((seed, person))
            return fake

        views = tuple(s.Visible(1, i//8, bool(i&4), i&1, (i//2)%2, 0, i) for i in range(24))
        labels = tuple((s.Key("fit", 20, 1, True, 99, False), True) for _ in views)
        fake = s.Sheet(views, labels, (), (), {})
        with patch.object(s, "sheet", design), \
                patch.object(s, "observation", side_effect=AssertionError):
            model = p.fit()
        self.assertEqual(set(calls), set(product(s.FIT, range(p.SIZE))))
        self.assertEqual(model[0], p.Cell(len(calls), 0, 3*len(calls)))

    def test_exact_sensor_rates_and_no_label_or_endpoint_input(self):
        x = s.Visible(1, 0, False, 1, 1, 1, 30)
        key = s.Key("synthetic", 5, 0, False, 40, True)
        for mode, right in (("independent", 915), ("mislabel", 665), ("drift", 85),
                            ("marked_copy", 0), ("hidden_copy", 0)):
            correct = 0
            for d in range(1000):
                trial = key._replace(draw=d)
                got = s.observation(x, trial, mode)
                self.assertEqual(got, r.sensor(x, trial, mode))
                self.assertEqual(got, s.observation(x, trial._replace(label=1, endpoint=77), mode))
                correct += int(got[0] == trial.intended)
            self.assertEqual(correct, right)

    def test_fit_and_logical_counter_replay(self):
        origin = s.sheet(s.DEV[0], 1)
        copied = origin._replace(truths=tuple((key._replace(label=None if key.label is None
                                                            else 1-key.label), match)
                                              for key, match in origin.truths))
        for arm in p.ARMS:
            self.assertEqual(a.run_arm(origin, fake_model(), "independent", arm)[:2],
                             a.run_arm(copied, fake_model(), "independent", arm)[:2])


class Policy(TestCase):
    def setUp(self):
        self.d = s.sheet(s.DEV[1], 0)
        self.m = fake_model()

    def test_unopened_reports_cannot_change_actions(self):
        x = self.d.visible
        m = self.m
        slots = p.plan(x, m, "value", self.d.blind, self.d.spread)
        for arm in ("value", "naive", "paid_ignore"):
            for default in (0, 1):
                calls = []

                def fetch(i):
                    calls.append(i)
                    return int(i in slots) if i in slots else default, True

                out = p.act(x, m, arm, slots, fetch)
                self.assertEqual(tuple(calls), slots)
                if default:
                    self.assertEqual(original, out)
                else:
                    original = out
        with self.assertRaises(ValueError):
            p.act(x, m, "value", (1, 1, 2), lambda i: (1, True))

    def test_marker_vs_hidden_copy(self):
        model = (p.Cell(80, -90, 80),)*24
        row = s.Visible(0, 0, False, 1, 0, 1, 123)
        self.assertFalse(p.decision(row, model, "value"))
        self.assertFalse(p.decision(row, model, "value", (1, False)))
        self.assertTrue(p.decision(row, model, "value", (1, True)))
        self.assertTrue(p.decision(row, model, "naive", (1, False)))
        self.assertFalse(p.decision(row._replace(bit=-1), model, "value", (1, True)))

    def test_matched_slots_and_fixed_check_price(self):
        no = a.run_arm(self.d, self.m, "independent", "no_check")
        candidate = a.run_arm(self.d, self.m, "independent", "value")
        for mode, arm in product(s.MODES, p.ARMS):
            slots, moves, count = a.run_arm(self.d, self.m, mode, arm)
            if arm in ("value", "same_stop", "paid_ignore", "naive"):
                self.assertEqual(slots, candidate[0])
            paid = arm not in ("no_check", "same_stop", "unconditional", "refuse")
            self.assertEqual(count["contacts"], 3*paid)
            self.assertEqual(count["fees"], 12*paid)
            if arm == "paid_ignore" or (mode == "marked_copy" and arm == "value"):
                self.assertEqual(moves, no[1])
                self.assertEqual(count["loss"], no[2]["loss"]+12)

    def test_joint_utility_not_label_or_truth(self):
        for row in self.d.visible:
            m, a0, a1, gain = p.gains(row, self.m)
            self.assertEqual(m, a0+a1)
            self.assertGreaterEqual(gain, 0)
            self.assertEqual(gain, r.value(row, self.m))
            for answer in (None, (0, True), (1, True), (1, False)):
                self.assertEqual(p.decision(row, self.m, "value", answer),
                                 r.forecast(row, self.m, answer))

    def test_replay_rejects_flipped_and_wrong_slot(self):
        slots, moves, _ = a.run_arm(self.d, self.m, "independent", "value")
        purchase = {i: r.sensor(self.d.visible[i], self.d.truths[i][0], "independent") for i in slots}
        with self.assertRaises(ValueError):
            r.verify(self.d, self.m, "independent", "value", slots, (not moves[0],)+moves[1:], purchase)
        with self.assertRaises(ValueError):
            r.verify(self.d, self.m, "independent", "value", slots[::-1], moves, purchase)
        with self.assertRaises(ValueError):
            r.verify(self.d, self.m, "independent", "value", slots, moves, {})


class Evaluation(TestCase):
    def test_accounting(self):
        k = s.Key("sample", 3, 1, True, 777, False)
        self.assertEqual(r.costs(k, 1, True, True)["loss"], 25)
        self.assertEqual(r.costs(k, 0, True, True)["wrong_vote"], 200)
        self.assertEqual(r.costs(k, 1, False, True)["wrong_source_action"], 50)
        self.assertEqual(r.costs(k, 1, False, False)["recall_refusal"], 75)
        self.assertEqual(r.costs(k, 1, True, False)["avoidable_refusal"], 75)
        self.assertEqual(r.costs(k._replace(label=None), 1, False, True)["loss"], 175)
        self.assertEqual(r.costs(k._replace(label=None), -1, False, False)["loss"], 100)
        with self.assertRaises(ValueError):
            r.costs(k, -1, False, True)

    def test_independent_schedule_histogram_matches_all_220(self):
        person, model = s.sheet(s.DEV[2], 3), fake_model()
        mode = "independent"

        def evidence(j):
            return s.observation(person.visible[j], person.truths[j][0], mode)

        with patch.object(p, "decision", side_effect=AssertionError):
            base, changes, expected, perfect, h = r.all_schedules(person, model, mode)
        histogram = Counter()
        for slots in combinations(range(12), 3):
            moves = p.act(person.visible, model, "value", slots, evidence)
            cost = 12
            for x, (y, match), action in zip(person.visible, person.truths, moves, strict=True):
                cost += r.costs(y, x.bit, match, action)["loss"]
            histogram[cost] += 1
        self.assertEqual(h, histogram)
        self.assertEqual(sum(h.values()), 220)

    def test_conditional_risk_distribution(self):
        person, model = s.sheet(s.DEV[2], 2), fake_model()
        slots = (0, 1, 2)
        base, _, expected, _, _ = r.all_schedules(person, model, "independent")
        h = r.conditional_risk(person, model, slots)
        self.assertEqual(sum(h.values()), 10**9)
        self.assertEqual(sum(k*v for k, v in h.items()),
                         (12000+sum(expected[j] for j in slots))*10**6)
        tagged = a.mixture((Counter({-100: 1}), Counter({100: 1})))
        self.assertEqual(tagged["zero_crossing"], 0.5)
        self.assertEqual(a.tail(Counter({4: 1, 3: 1, -2: 28})), 11/(3*a.PER_PERSON))

    def test_small_dev_and_replay_seals(self):
        with patch.object(a, "PEOPLE", 1), patch.object(p, "fit", return_value=fake_model()), \
                patch.object(s, "DEV", s.DEV[:2]):
            rep = a.report()
            self.assertEqual(rep["release"], "BLOCKED")
            self.assertFalse(rep["strict_cost"])
            self.assertEqual(rep["profiles"], 2)
            self.assertEqual(encode(rep), encode(a.report()))
            self.assertEqual(len(rep["panels"]), 5)
            for pane in rep["panels"].values():
                self.assertEqual(sum(pane["slots"].values()), 6)
                self.assertEqual(pane["arms"]["value"]["n"], 24)
