"""Offline checks for the prospective synthetic study. Run with python -B."""

import json
import math
import unittest
from random import Random
from statistics import fmean, stdev

from dmpm import cue


class CueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = cue.simulate_history(417, 12, "dev")
        cls.labels = tuple(cue._draw(417, h, "heterogeneous", .55) for h in cls.dev)
        cls.model = cue.fit(cls.dev, cls.labels)
        cls.test = cue.simulate_history(417, 16)
        cls.locked = cue.lock_predictions(cls.test, cls.model)
        cls.answers = cue.randomize(417, cls.locked)

    def test_schedule(self):
        self.assertEqual(len({q.target for q in cue.TRIAL}), 16)
        for day in (10, 14, 21, 28):
            self.assertEqual([q.target is None for q in cue.SCHEDULE if q.day == day],
                             [True, True, False, False, False, False])
        for q in cue.TRIAL:
            self.assertEqual(self.test[0].events[q.target].context, q.context)
        counts = {sum(z for z, _ in a.trial) for a in self.answers}
        self.assertGreater(len(counts), 1)

    def test_one_record_by_hand(self):
        e = cue.Event(1, 0, 1, 1)
        item = cue.Item(3, 0, 0)
        for multiplier in (.5, 1., 2.):
            w = multiplier*(.25 + .5)/2
            expected = 1/(1+math.exp(-3.6*w/(1+w)))
            p = cue._p((e,), item, 0., .5, (1., 2.), math.log(multiplier))
            self.assertAlmostEqual(p, expected)
            fail = cue._p((e._replace(success=0),), item, 0., .5, (1., 2.), math.log(multiplier))
            self.assertAlmostEqual(fail, 1-p)

    def test_single_exponential_budget_and_dev_selection(self):
        self.assertEqual(len(set(cue.SHARED_GRID)), 12)
        self.assertEqual(len(set(cue.SINGLE_GRID)), 12)

        def single(h, q, half):
            freq = (sum(e.action for e in h.events)+6*self.model.rate)/30
            weights = [(2**((e.day-q.day)/half), 1 if e.action == e.success else -1)
                       for e in h.events if e.context == q.context]
            memory = sum(w*s for w, s in weights)/(1+sum(w for w, _ in weights))
            return 1/(1+(1-freq)/freq*math.exp(-3.6*memory))

        loss, half = min((fmean(-math.log(p if y else 1-p)
                                for h, a in zip(self.dev, self.labels)
                                for q, y in zip(cue.TRANSFER, a.transfer)
                                for p in [single(h, q, t)]), t) for t in cue.SINGLE_GRID)
        self.assertEqual(half, self.model.single_half)
        j = cue.NAMES.index("single")
        self.assertAlmostEqual(loss, self.model.dev_losses[j])
        for lock in self.locked:
            for q, ps in zip(cue.TRANSFER, lock.transfer):
                self.assertAlmostEqual(ps[j], single(lock.history, q, half))

    def test_success_shrinkage_and_common_score(self):
        for status, g in enumerate(self.model.g_by_success):
            evidence = [1 if z == (y == h.events[q.target].action) else -1
                        for h, a in zip(self.dev, self.labels)
                        for q, (z, y) in zip(cue.TRIAL, a.trial)
                        if h.events[q.target].success == status]
            self.assertAlmostEqual(g, (sum(evidence)+6*self.model.constant_g)/(len(evidence)+6))
        score = cue.evaluate(self.model, self.locked, self.answers, draws=0)
        result = score["trial"]["centered"]["gain_vs_success"]
        self.assertEqual(result["clusters"], len(self.locked))
        self.assertAlmostEqual(result["estimate"], fmean(self._direct_gain(i, False)
                                                        for i in range(len(self.locked))))

    def test_symmetric_uses_all_dev_trials_even_with_unequal_or_missing_groups(self):
        h = self.dev[0]
        for failures, amplitude in ((0, 1.), (4, .5), (8, 0.), (12, -.5), (16, -1.)):
            failed = {q.target for q in cue.TRIAL[:failures]}
            events = tuple(e._replace(success=int(i not in failed))
                           for i, e in enumerate(h.events))
            # Repeat exactly when treated, making every (2Z-1)(2R-1) equal to 1.
            trial = tuple((j % 2, e.action if j % 2 else 1-e.action)
                          for j, e in enumerate(events[q.target] for q in cue.TRIAL))
            labels = cue.Answers(h.pid, (0,)*8, trial)
            model = cue.fit((cue.History(h.pid, events),), (labels,))
            self.assertEqual(model.g_symmetric, (-amplitude, amplitude))

    def test_symmetric_uses_common_outcomes_and_person_clusters(self):
        u = [(2*e.success-1)*(2*z-1)*(2*int(y == e.action)-1)
             for h, a in zip(self.dev, self.labels)
             for q, (z, y) in zip(cue.TRIAL, a.trial) for e in [h.events[q.target]]]
        amplitude = fmean(u)
        self.assertEqual(self.model.g_symmetric, (-amplitude, amplitude))
        gains = []
        for lock, a in zip(self.locked, self.answers):
            values = []
            for q, (q0, q1), (z, y) in zip(cue.TRIAL, lock.repeat, a.trial):
                e = lock.history.events[q.target]
                outcome = (2*z-1)*(2*int(y == e.action)-q0-q1)
                ref = (2*e.success-1)*amplitude
                values.append((outcome-ref)**2-(outcome-(q1-q0))**2)
            gains.append(fmean(values))
        for draws in (0, 39):
            result = cue.evaluate(self.model, self.locked, self.answers, draws=draws)
            score = result["trial"]["centered"]["gain_vs_symmetric"]
            self.assertAlmostEqual(score["estimate"], fmean(gains))
            self.assertEqual(score["clusters"], len(gains))
            self.assertIsNotNone(score["ci95"])

    def _direct_gain(self, i, swap):
        lock, a = self.locked[i], self.answers[i]
        gains = []
        for j, (q, (z, y), (q0, q1)) in enumerate(zip(cue.TRIAL, a.trial, lock.repeat)):
            e = lock.history.events[q.target]
            outcome = (2*z-1)*(2*int(y == e.action)-q0-q1)
            if swap:
                r0, r1 = lock.swapped_repeat[j]
                ref = r1-r0
            else:
                ref = self.model.g_by_success[e.success]
            gains.append((outcome-ref)**2-(outcome-(q1-q0))**2)
        return fmean(gains)

    def test_developer_effect_is_not_sign_constrained(self):
        # Identical histories, one all control and one all treated.
        events = tuple(e._replace(success=1) for e in self.dev[0].events)
        dev = tuple(cue.History(f"dev/{i}", events) for i in range(2))
        for pattern, direction in (((0, 1), 1), ((1, 0), -1), ((0, 0), 0)):
            labels = tuple(cue.Answers(h.pid, (0,)*8, tuple(
                (z, int(events[q.target].action == pattern[z])) for q in cue.TRIAL))
                for z, h in enumerate(dev))
            model = cue.fit(dev, labels)
            self.assertEqual(model.g_by_success[0], model.constant_g)
            self.assertEqual(model.g_symmetric, (-direction, direction))
            rho = model.rho
            self.assertEqual((rho > 0)-(rho < 0), direction)

    def test_no_future_or_wrong_split(self):
        with self.assertRaises(ValueError):
            cue.fit(self.test, self.answers)
        with self.assertRaises(ValueError):
            cue.lock_predictions(self.dev, self.model)
        with self.assertRaises(ValueError):
            cue.lock_predictions(self.test[:1]*2, self.model)
        h = self.test[0]
        future = h.events[:-1] + (h.events[-1]._replace(day=10),)
        with self.assertRaises(ValueError):
            cue.lock_predictions((h._replace(events=future),), self.model)
        with self.assertRaises(ValueError):
            cue.evaluate(self.model, self.locked, self.answers[::-1])
        with self.assertRaises(ValueError):
            cue.fit(self.dev, (self.labels[0]._replace(trial=()),) + self.labels[1:])

    def test_lock_and_counterfactual_shift(self):
        before = repr(self.locked)
        opposite = cue.randomize(417, self.locked, "reversed", .55)
        changed = 0
        for h, a, b in zip(self.test, self.answers, opposite):
            self.assertEqual(a.transfer, b.transfer)
            for q, (za, ya), (zb, yb) in zip(cue.TRIAL, a.trial, b.trial):
                self.assertEqual(za, zb)
                if ya != yb:
                    changed += 1
                    self.assertEqual(za, 1)
                    old = h.events[q.target]
                    self.assertEqual(ya == old.action, bool(old.success))
        self.assertGreater(changed, 0)
        for lock in self.locked:
            for q, ps, repeat in zip(cue.TRIAL, lock.arms, lock.repeat):
                old = lock.history.events[q.target].action
                self.assertEqual(repeat, ps if old else (1-ps[0], 1-ps[1]))
        self.assertEqual(before, repr(self.locked))
        self.assertEqual(cue.randomize(417, self.locked, effect=0.),
                         cue.randomize(417, self.locked, "reversed", 0.))

    def test_success_only_direct_shift_in_both_cohorts(self):
        # Derive the assigned probability on the A scale independently of the
        # generator's conversion from A to repeating the earlier action.
        seen = set()
        for h in self.dev + self.test:
            base = cue._draw(417, h, "heterogeneous", 0.)
            out = cue._draw(417, h, "success_only", .55)
            self.assertEqual(out.transfer, base.transfer)
            self.assertEqual([z for z, _ in out.trial], [z for z, _ in base.trial])
            rng = Random(f"417/{h.pid}/future")
            b, d = cue._traits(417, h.pid, "heterogeneous")
            trials = iter(out.trial)
            for q in cue.SCHEDULE:
                u = rng.random()
                if q.target is None:
                    continue
                z, y = next(trials)
                old = h.events[q.target]
                p = cue._p(h.events, q, b, d, (.5, 14.))
                seen.add((z, old.action, old.success))
                shift = .12 if old.action == old.success else -.12
                self.assertEqual(y, int(u < min(.88, max(.12, p)) + z*shift))
        self.assertEqual(len(seen), 8)

    def test_success_only_boundaries_and_truth(self):
        for p_a, action, success, neutral, treated in (
            (.01, 1, 0, .12, 0.), (.99, 1, 1, .88, 1.),
            (.01, 0, 1, .88, 1.), (.99, 0, 0, .12, 0.),
            (.31, 0, 1, .69, .81), (.31, 1, 0, .31, .19)
        ):
            r0, r1 = cue._direct_repeat(p_a, cue.Event(1, 0, action, success))
            self.assertAlmostEqual(r0, neutral)
            self.assertAlmostEqual(r1, treated)
        audit = cue._simulation_check(417, self.locked, self.model, "success_only", None)
        truth, losses, grouped, clips = [], [], [], []
        for l in self.locked:
            b, d = cue._traits(417, l.history.pid, "heterogeneous")
            for q, (q0, q1) in zip(cue.TRIAL, l.repeat):
                success = l.history.events[q.target].success
                tau = .12 if success else -.12
                truth.append(tau)
                losses.append((tau-(q1-q0))**2)
                grouped.append((tau-self.model.g_by_success[success])**2)
                p = cue._p(l.history.events, q, b, d, (.5, 14.))
                clips.append(p < .12 or p > .88)
        self.assertAlmostEqual(audit["true_effect"], fmean(truth))
        self.assertAlmostEqual(audit["true_abs_effect"], .12)
        self.assertAlmostEqual(audit["neutral_clip_fraction"], fmean(clips))
        self.assertAlmostEqual(audit["true_gain_vs_zero"], .12**2-fmean(losses))
        self.assertAlmostEqual(audit["true_gain_vs_success"], fmean(grouped)-fmean(losses))
        self.assertAlmostEqual(audit["true_gain_vs_symmetric"],
                               (.12-self.model.g_symmetric[1])**2-fmean(losses))

    def test_swap_only_time_and_exclude_unmatched(self):
        people = []
        for i, n in enumerate((12, 13, 24)):
            events = tuple(e._replace(action=int(j < n), success=int((j+i) % 3 != 0))
                           for j, e in enumerate(self.test[i].events))
            people.append(cue.History(f"test/{i}", events))
        self.assertEqual(cue.match_pairs(people), ((0, 1),))
        locks = cue.lock_predictions(people, self.model)
        self.assertIsNone(locks[2].swapped)
        self.assertIsNone(locks[2].swapped_repeat)
        self.assertNotEqual(locks[0].intercept, locks[1].intercept)
        for i, j in ((0, 1), (1, 0)):
            for q, p in zip(cue.TRANSFER, locks[i].swapped):
                self.assertAlmostEqual(p, cue._p(people[i].events, q, locks[i].intercept,
                                                  locks[j].slow, self.model.halves))
            for q, arms in zip(cue.TRIAL, locks[i].swapped_repeat):
                for z, r in enumerate(arms):
                    p = cue._p(people[i].events, q, locks[i].intercept, locks[j].slow,
                               self.model.halves, z*self.model.rho)
                    self.assertAlmostEqual(r, p if people[i].events[q.target].action else 1-p)
        values = cue.evaluate(self.model, locks, self.answers[:3], draws=19)["matching"]
        self.assertEqual(values["coverage"], 2/3)
        self.assertEqual(values["swap_cost"]["clusters"], 1)
        self.assertIsNone(values["swap_cost"]["ci95"])

    def test_cue_swap_uses_recipient_outcome_and_pair_clusters(self):
        pairs = cue.match_pairs(self.test)
        gains = [(self._direct_gain(i, True)+self._direct_gain(j, True))/2 for i, j in pairs]
        result = cue.evaluate(self.model, self.locked, self.answers, draws=0)
        swap = result["trial"]["centered"]["gain_vs_swapped"]
        self.assertEqual(swap["clusters"], len(pairs))
        self.assertEqual(swap["coverage"], 2*len(pairs)/len(self.test))
        self.assertAlmostEqual(swap["estimate"], fmean(gains))
        radius = 1.959963984540054*stdev(gains)/math.sqrt(len(pairs))
        self.assertAlmostEqual(swap["ci95"][0], fmean(gains)-radius)
        self.assertAlmostEqual(swap["ci95"][1], fmean(gains)+radius)

    def test_equal_slow_components_make_cue_swap_exactly_zero(self):
        # Nonzero cue effects, identical time parameters, different outcomes.
        people = [cue.History(h.pid, self.test[0].events) for h in self.test[:4]]
        model = self.model._replace(rho=.55)
        locks = cue.lock_predictions(people, model)
        self.assertTrue(any(q0 != q1 for q0, q1 in locks[0].repeat))
        result = cue.evaluate(model, locks, self.answers[:4], draws=39)
        self.assertEqual(result["trial"]["centered"]["gain_vs_swapped"],
                         dict(estimate=0., ci95=[0., 0.], clusters=2, coverage=1.))

    def test_repeat_B_and_opposite_directions_by_hand(self):
        # Always repeat B. Positive and negative strata cancel in the mean.
        h = self.test[0]
        events = tuple(e._replace(action=0, success=j % 2) for j, e in enumerate(h.events))
        ok = [events[q.target].success for q in cue.TRIAL]
        self.assertEqual(sum(ok), 8)
        ps = tuple((.5, .25 if s else .75) for s in ok)
        repeat = tuple((1-p0, 1-p1) for p0, p1 in ps)
        lock = self.locked[0]._replace(history=cue.History(h.pid, events), arms=ps, repeat=repeat)
        observed = cue.Answers(h.pid, (0,)*8, tuple((s, 0) for s in ok))
        trial = cue._trial_summary([lock], [observed], self.model, None)
        self.assertEqual(trial["overall"]["observed"]["estimate"], 0.)
        self.assertEqual(trial["signed"]["observed"]["estimate"], 2.)
        self.assertEqual(trial["signed"]["predicted"]["estimate"], .25)
        self.assertEqual(trial["signed"]["error"]["estimate"], -1.75)
        self.assertEqual(trial["mse"], 1.75**2)
        self.assertEqual(trial["gain_vs_zero"]["estimate"], 4-1.75**2)
        centered = trial["centered"]
        self.assertEqual(centered["overall"]["observed"]["estimate"], -.25)
        self.assertEqual(centered["signed"]["observed"]["estimate"], 1.)
        self.assertEqual(centered["gain_vs_zero"]["estimate"], .4375)

    def test_common_centering_is_unbiased_for_both_scores(self):
        # Enumerate both assignments even when the locked forecasts are wrong.
        h = self.test[0]
        events = tuple(e._replace(action=1) for e in h.events)
        arms = ((.2, .65),)*16
        lock = self.locked[0]._replace(history=cue.History(h.pid, events), arms=arms, repeat=arms)
        model = self.model._replace(constant_g=-.25)
        for r0, r1 in ((0, 0), (0, 1), (1, 0), (1, 1)):
            results = []
            for z, r in enumerate((r0, r1)):
                a = cue.Answers(h.pid, (0,)*8, ((z, r),)*16)
                results.append(cue._trial_summary([lock], [a], model, None)["centered"])
            tau = r1-r0
            self.assertAlmostEqual(fmean(x["overall"]["observed"]["estimate"]
                                         for x in results), tau)
            self.assertAlmostEqual(fmean(x["gain_vs_constant"]["estimate"] for x in results),
                                   (tau+.25)**2-(tau-.45)**2)

    def test_no_direction_or_matching_does_not_claim_zero(self):
        model = self.model._replace(rho=0.)
        lock = cue.lock_predictions(self.test[:1], model)
        summary = cue.evaluate(model, lock, self.answers[:1], draws=19)
        self.assertIsNone(summary["matching"]["swap_cost"]["estimate"])
        self.assertIsNone(summary["trial"]["centered"]["gain_vs_swapped"]["estimate"])
        self.assertEqual(summary["trial"]["signed"]["n"], 0)
        self.assertIsNone(summary["trial"]["signed"]["observed"]["estimate"])
        self.assertEqual(summary["trial"]["overall"]["predicted"]["estimate"], 0.)

    def test_estimator_with_whole_clusters(self):
        # Two people with subgroup event counts 1 and 4. Keep the ratio of totals.
        ci = cue._ci([1., 3.], [[0, 0], [0, 1], [1, 1]], [1, 4])
        self.assertEqual(ci, dict(estimate=.8, ci95=[.75, 1.], clusters=2))
        normal = cue._ci([1., 3.], None)
        self.assertAlmostEqual(normal["ci95"][1], 2+1.959963984540054)
        scores = cue.evaluate(self.model, self.locked, self.answers, draws=0)
        explicit = fmean(-math.log(ps[-1] if y else 1-ps[-1])
                         for l, a in zip(self.locked, self.answers)
                         for ps, y in zip(l.transfer, a.transfer))
        self.assertAlmostEqual(scores["no_cue"]["models"]["personal"]["nll"], explicit)

    def test_synthetic_worlds_and_fast_path(self):
        suite = cue.run_suite(n_test=12, draws=0)
        json.dumps(suite, allow_nan=False)
        pos, neg, zero = (suite[k] for k in ("heterogeneous", "reversed", "null"))
        self.assertEqual(pos["fit"], neg["fit"])
        self.assertEqual(pos["no_cue"], neg["no_cue"])
        self.assertEqual(pos["matching"], zero["matching"])
        direct = suite["success_only"]
        self.assertEqual(direct["no_cue"], pos["no_cue"])
        self.assertEqual(direct["matching"], pos["matching"])
        self.assertIsNone(direct["design"]["rho_dev"])
        self.assertIsNone(direct["design"]["rho_test"])
        self.assertEqual(direct["design"]["repeat_delta_by_success"], (-.12, .12))
        self.assertEqual(direct["design"]["neutral_repeat_clip"], (.12, .88))
        self.assertAlmostEqual(direct["simulation_check"]["true_abs_effect"], .12)
        self.assertEqual(zero["simulation_check"]["true_abs_effect"], 0.)
        self.assertAlmostEqual(zero["simulation_check"]["true_gain_vs_symmetric"],
                               zero["fit"]["g_symmetric"][1]**2
                               - zero["simulation_check"]["effect_rmse"]**2)
        self.assertGreater(pos["simulation_check"]["true_signed_effect"], 0.)
        self.assertLess(neg["simulation_check"]["true_signed_effect"], 0.)
        self.assertEqual(pos["fit"]["best"], min(pos["fit"]["dev_losses"],
                                                 key=pos["fit"]["dev_losses"].get))
        boot = cue.run(n_test=12, draws=39)
        self.assertEqual(boot["trial"]["overall"]["error"]["estimate"],
                         pos["trial"]["overall"]["error"]["estimate"])
        self.assertEqual(pos["simulation_check"], boot["simulation_check"])


if __name__ == "__main__":
    unittest.main()
