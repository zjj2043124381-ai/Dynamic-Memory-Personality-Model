import json
import math
import unittest
from unittest.mock import patch

from dmpm import longitudinal as study
from dmpm.memory import Memory, predict, sigmoid


class HistoryTests(unittest.TestCase):
    def test_stream_budget_counts_events_and_probes(self):
        for options in ({"rolling": False}, {"rolling": True}, {"selection_index": 0},
                        {"selection_index": 1}):
            rng = study._uniform(31)
            reference = study._uniform(31)
            with patch.object(study, "_uniform", return_value=rng):
                list(study._person(31, **options))
            for _ in range(study.DRAWS_PER_PERSON):
                next(reference)
            self.assertEqual(next(rng), next(reference))

    def test_release_occurrence_and_context(self):
        early = study.Event(Memory("a", 1, -1, 0.5, 0.8), 6, 0)
        recent = study.Event(Memory("b", 3, 1, 0.5), 3, 1)
        later = study.Event(Memory("c", 7, -1, 0.5), 7, 1)
        events = [early, recent, later]
        self.assertEqual(study._snapshot(events, 5, 1), study._snapshot([recent], 5, 1))
        features, signals = study._snapshot(events, 6, 1)
        self.assertAlmostEqual(features[0], 0.5)  # most recent occurrence
        self.assertAlmostEqual(features[1], (1 - 0.08) / (1 + 1 + 0.08))
        for j, (name, h) in enumerate(study.DEFAULT.features):
            if name in ("dual", "dual_no_context"):
                match = {"a": 0.1} if name == "dual" else None
                ref = predict([early.memory, recent.memory], 6, matches=match,
                              fast_days=h / 4, slow_days=45 * h / 8)
                self.assertAlmostEqual(features[j], ref.evidence, places=13)
            if name == "hyperbolic":
                old, new = 0.08 / (1 + 5 / h), 1 / (1 + 3 / h)
                self.assertAlmostEqual(features[j], (new - old) / (1 + old + new))
        self.assertNotEqual(signals[0], signals[3])
        empty, truth = study._snapshot(events, 0, 1)
        self.assertFalse(any(empty + truth))
        with self.assertRaises(ValueError):
            study._snapshot(events, 6.5, 1)

    def test_translated_history_can_flip_only_with_nonexponential_weights(self):
        # With a single exponential, delaying all five events multiplies the
        # signed numerator by a positive scalar. The added neutral mass is positive.
        events = [study.Event(Memory(str(i), day, sign, 0.5), day, 0)
                  for i, (day, sign) in enumerate([(11, 1)] * 2 + [(1, -1)] * 3)]
        a, b = (study._snapshot(events, day, 0)[0] for day in (11, 21))
        j = study.DEFAULT.features.index(("dual", 8.0))
        self.assertAlmostEqual(sigmoid(3.6 * a[j]), 0.6351590778467566)
        self.assertAlmostEqual(sigmoid(3.6 * b[j]), 0.4356109456909670)
        for j, (name, h) in enumerate(study.DEFAULT.features):
            if name == "single":
                q = 2 ** (-10 / h)
                self.assertAlmostEqual(a[j], (2 - 3 * q) / (3 + 3 * q))
                self.assertAlmostEqual(b[j], q * (2 - 3 * q) / (1 + q * (2 + 3 * q)))
                self.assertGreater(a[j] * b[j], 0)

    def test_d2_matched_histories_crossover_and_ablations(self):
        def g(t):
            return 2 ** (-t / 45) - 2 ** (-t / 2)

        lam = (g(2) - g(1)) / (2 * (g(45) - g(1)))
        # Lambda balances total weight at zero. The slow-mass difference c
        # therefore offsets the fast one, giving W_A(t) - W_B(t) = c g(t).
        c = (0.5 - lam) * 2 ** (-1 / 45) - 0.5 * 2 ** (-2 / 45) + lam / 2
        self.assertLess(c, 0)
        days = (0, 2, 45, 45 * math.log2(3), 90)
        for v, signs in ((1, (0, 1, 1, 0, -1)), (0.4, (0, -1, -1, -1, -1))):
            a, b = ([Memory("x", -1, 0.25, x), Memory("y", -2, 0.25, y),
                     Memory("z", -45, 0.25, z), Memory("strong", -1, v, 1)]
                    for x, y, z in ((0.5, 0, lam), (lam, 0.5, 0)))
            self.assertEqual([(m.day, m.value) for m in a], [(m.day, m.value) for m in b])
            self.assertCountEqual([m.slow_share for m in a], [m.slow_share for m in b])
            for t, sign in zip(days, signs):
                with self.subTest(strong=v, day=t):
                    pa, pb = (predict(h, t, cue="strong", multiplier=2 ** (1 / 45))
                              for h in (a, b))
                    weights_a, weights_b = dict(pa.weights), dict(pb.weights)
                    wa, wb = math.fsum(weights_a.values()), math.fsum(weights_b.values())
                    self.assertAlmostEqual(wa - wb, c * g(t), places=13)
                    # Cross-multiplication leaves a factor that vanishes at
                    # slow weight 1/3 for v=1 and stays positive for v=0.4.
                    factor = 0.25 - (v - 0.25) * 2 ** (-t / 45)
                    self.assertAlmostEqual((pa.evidence - pb.evidence) * (1 + wa) * (1 + wb),
                                           c * g(t) * factor, places=13)
                    if sign:
                        self.assertGreater(sign * (pa.probability - pb.probability), 0)
                    else:
                        self.assertAlmostEqual(pa.probability, pb.probability, places=13)
                        if v == 1:
                            expected = 0.803033268520184 if t == 0 else 0.710949502625004
                            self.assertAlmostEqual(pa.probability, expected, places=13)
                    if t > 0:  # Without normalization the raw numerator always favors B.
                        raw_gap = sum((weights_a[m.key] - weights_b[m.key]) * m.value for m in a)
                        self.assertLess(raw_gap, 0)

    def test_lock_precedes_generation_of_any_future_row(self):
        original_stream, original_fit = study._person, study._fit
        fitted = []

        def stream(seed, grid, *, rolling, selection_index=None):
            previous = 0
            laws = study.ROLLING_WORLDS if rolling else study.WORLDS
            n_fits = len(laws) + int(selection_index is not None)
            for row in original_stream(seed, grid, rolling=rolling, selection_index=selection_index):
                self.assertGreater(row.day, previous)
                previous = row.day
                if row.day > study.LOCK:
                    self.assertEqual(fitted, list(range(n_fits)))
                yield row

        def fit(past, world, grid, *, rolling, candidates=None):
            self.assertTrue(all(row.day <= study.LOCK for rows in past for row in rows))
            fitted.append(world)
            return original_fit(past, world, grid, rolling=rolling, candidates=candidates)

        with patch.object(study, "PEOPLE", 2), patch.object(study, "_person", stream), \
             patch.object(study, "_fit", fit):
            first = study.study(7)
            fitted.clear()
            rolling = study.rolling_study(7)
            fitted.clear()
            with patch.object(study, "_selection_score", wraps=study._selection_score) as score:
                selection = study.selection_study(7)
        self.assertEqual(tuple(selection["worlds"]), study.SELECTION_WORLDS)
        self.assertIs(score.call_args_list[-2].args[0], score.call_args_list[-1].args[0])
        self.assertEqual(json.loads(json.dumps(selection, allow_nan=False)), selection)
        for world in selection["worlds"].values():
            for metric in ("log_loss", "brier"):
                baseline = world["S"]["models"]["single"][metric]
                for row in world.values():
                    self.assertAlmostEqual(row[metric]["shared_single_minus_single"],
                                           baseline - row["models"]["single"][metric])
        for name, original in first["worlds"].items():
            shared = selection["worlds"][name]["S"]
            for metric in ("log_loss", "brier"):
                for key, model in shared["models"].items():
                    self.assertEqual(model[metric], original["models"][key][metric])
                for key in ("single", "hyperbolic", "dual_no_context"):
                    self.assertEqual(shared[metric][key + "_minus_dual"],
                                     original["paired"][key][metric]["mean"])
                self.assertEqual(shared[metric]["dual_minus_shared_dual"], 0)
                self.assertEqual(shared[metric]["dual_minus_personal"],
                                 -original["paired"]["personal"][metric]["mean"])
        self.assertEqual(rolling["design"]["choices_per_kernel"], 120)
        for name in ("dual", "null"):
            controls = rolling["worlds"][name]
            self.assertEqual(controls["paired"]["dual_ar"]["log_loss"]["mean"], 0)
            for key in ("personal", "single", "dual"):
                self.assertEqual(controls["models"][key], dict(first["worlds"][name]["models"][key], ar=0.0))
        with patch.object(study, "PEOPLE", 2):
            self.assertEqual(first, study.study(7))
            self.assertNotEqual(first["worlds"], study.study(8)["worlds"])
        with self.assertRaises(ValueError):
            study._fit([[study.Row(study.LOCK + 1, (), ())]], 0)
        with self.assertRaises(ValueError):
            study._score({}, [[study.Row(study.LOCK, (), ())]], 0)

    def test_switch_swaps_only_the_hidden_readout_after_lock(self):
        # An event observed before the lock is reweighted too.
        event = study.Event(Memory("old", study.LOCK - 2, 1, 0.5), study.LOCK - 2, 0)
        for day in (study.LOCK, study.LOCK + 1):
            for i, h in enumerate((1.5, 12.0)):
                _, signals = study._snapshot([event], day, 0, selection_index=i)
                swapped = h if day == study.LOCK else (12.0, 1.5)[i]
                for value, scale in zip(signals[-2:], (h, swapped)):
                    self.assertAlmostEqual(value, 1 / (1 + 2 ** ((day - event.memory.day) / scale)))

        # A common seed isolates parity from the events, intercept and thresholds.
        streams = [study._person(31, selection_index=i) for i in (None, 0, 1)]
        changed = 0
        for plain, even, odd in zip(*streams, strict=True):
            for row in (even, odd):
                self.assertEqual((row.day, row.features, row.answers[:-2]), plain)
            if plain.day <= study.LOCK:
                self.assertEqual(even.answers[-2], even.answers[-1])
                self.assertEqual(odd.answers[-2], odd.answers[-1])
            else:
                self.assertEqual(even.answers[-2:], odd.answers[-2:][::-1])
                changed += even.answers[-2] != even.answers[-1]
        self.assertGreater(changed, 0)

    def test_selection_can_mistake_a_training_correlation_for_signal(self):
        # Equal and opposite training patterns cancel when the gain is pooled.
        # In the next window the apparent benefit reverses for the first person.
        def panel(start, reverse):
            return [[study.Row(start + i, (2 * y - 1,) * len(study.DEFAULT.features),
                               (y ^ person ^ reverse,))
                     for i, y in enumerate((0, 1) * 24)] for person in (0, 1)]

        past, future = panel(1, 0), panel(study.LOCK + 1, 1)
        locks = study._selection_fits(past, 0)
        result = study._selection_score(locks, future, 0)
        for s in ("S", "T"):
            self.assertEqual(result[s]["dual_nonzero_gain_rate"], 0)
            self.assertEqual(result[s]["log_loss"]["dual_minus_personal"], 0)
        self.assertEqual(result["P"]["dual_nonzero_gain_rate"], 0.5)
        self.assertGreater(result["P"]["log_loss"]["dual_minus_shared_dual"], 0)
        with self.assertRaises(ValueError):
            study._selection_fits(future, 0)
        with self.assertRaises(ValueError):
            study._selection_score(locks, past, 0)

    def test_rolling_controls_share_the_original_events_and_answers(self):
        plain = study._person(937001)
        rolling = study._person(937001, rolling=True)
        for a, b in zip(plain, rolling, strict=True):
            self.assertEqual((a.day, a.features), (b.day, b.features))
            for name in ("dual", "null"):
                self.assertEqual(a.answers[study.WORLDS.index(name)],
                                 b.answers[tuple(study.ROLLING_WORLDS).index(name)])
        # The two shortest scales must not silently select recent/equal columns.
        for h in study.DEFAULT.days[:2]:
            j = study.DEFAULT.features.index(("single", h))
            x = tuple(int(i == j) for i in range(len(study.DEFAULT.features)))
            rows = [study.Row(i, tuple(v * (2 * y - 1) for v in x), (y,))
                    for i, y in enumerate((1, 1, 0, 1, 0, 0), 1)]
            fits = study._fit([rows], 0, rolling=True)
            self.assertEqual(fits["single_ar"].feature, j)

    def test_observed_answer_affects_only_the_next_forecast(self):
        fits = {"dual_ar": study.Fit(None, 0, (0.0, 0.0), 0.8)}
        future = [[study.Row(study.LOCK + i, (), (y,)) for i, y in enumerate(ys, 1)]
                  for ys in ((1, 0, 0, 1), (1, 1, 0, 1))]
        with patch.object(study, "sigmoid", wraps=sigmoid) as link:
            study._score(fits, future, 0, last_choices=[0, 0])
        logits = [call.args[0] for call in link.call_args_list]
        self.assertEqual(logits[:4], [-0.8, 0.8, -0.8, -0.8])
        self.assertEqual(logits[4:], [-0.8, 0.8, 0.8, -0.8])

    def test_sensitivity_is_symmetric_and_cannot_change_outcomes(self):
        expected = {"standard": 40, "wide": 58, "dense": 334,
                    "fine-gains": 118, "fine-time": 76}
        reference = [r.answers for r in study._person(17)]
        for name, count in expected.items():
            grid = study._search(name)
            self.assertEqual([r.answers for r in study._person(17, grid)], reference)
            for kernel in study.KERNELS:
                scales = [h for k, h in grid.features if k == kernel]
                self.assertEqual(scales, list(grid.days))
                self.assertEqual(1 + len(scales) * len(grid.gains), count)
        with self.assertRaises(ValueError):
            study.study(3, search="unknown")

    def test_profile_and_matched_budgets(self):
        for name in study.KERNELS:
            self.assertEqual([h for k, h in study.DEFAULT.features if k == name], list(study.DEFAULT.days))
        for y in ([0] * 48, [1] * 48, [0, 0, 1] * 16):
            logits = [5.4, -5.4, 0.0] * 16
            _, b = study._profile(logits, y)
            self.assertAlmostEqual(sum(sigmoid(x + b) for x in logits) + b, sum(y))
        logits, y = [-50] * 48, [1] * 48
        _, b = study._profile(logits, y)
        self.assertLess(abs(b + sum(sigmoid(x + b) for x in logits) - sum(y)), 1e-8)
        for seed in (False, 0, 2**31, 1.5):
            with self.assertRaises(ValueError):
                study.study(seed)


class ForwardStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = study.study(20261219)

    def test_forward_and_reverse_controls(self):
        worlds = self.report["worlds"]
        for metric in ("log_loss", "brier"):
            def delta(world, model):
                return worlds[world]["paired"][model][metric]["mean"]

            self.assertGreater(delta("dual", "single"), 0)
            self.assertLess(delta("single", "single"), 0)
            self.assertGreater(delta("dual", "dual_no_context"), 0)
            self.assertLess(delta("no_context", "dual_no_context"), 0)
            self.assertEqual(delta("null", "personal"), 0)
        # A positive point estimate alone does not establish separation.
        self.assertLess(worlds["dual"]["paired"]["single"]["log_loss"]["ci95"][0], 0)

    def test_report_is_json_and_paired_by_person(self):
        self.assertEqual(json.loads(json.dumps(self.report, allow_nan=False)), self.report)
        n = self.report["design"]["people"]
        for world in self.report["worlds"].values():
            rows = {(r[0], r[1]): r for r in world["person_rows"]}
            self.assertEqual(len(rows), n * len(world["models"]))
            for name, model in world["models"].items():
                for j, metric in enumerate(("log_loss", "brier"), start=3):
                    diffs = []
                    for i in range(1, n + 1):
                        row = rows[i, name]
                        diffs.append(row[j] - rows[i, "dual"][j])
                        self.assertEqual(row[j + 2], diffs[-1])
                    mean = sum(diffs) / n
                    se = math.sqrt(sum((d - mean)**2 for d in diffs) / (n * (n - 1)))
                    self.assertAlmostEqual(mean, model[metric] - world["models"]["dual"][metric])
                    self.assertAlmostEqual(mean, world["paired"][name][metric]["mean"])
                    self.assertAlmostEqual(se, world["paired"][name][metric]["se"])
