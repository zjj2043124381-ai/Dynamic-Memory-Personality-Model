"""Synthetic, fold isolation and counterexample tests for early distillation."""
from importlib.util import find_spec
from unittest import SkipTest, TestCase
from unittest.mock import patch

from research.round65 import distill as d, fast

if find_spec("numpy") is None:
    raise SkipTest("the R63 teacher fit requires numpy")


def case():
    items = [[0, 0, 0, 0], [0, 1, 1, 1], [1, 0, 0, 1]]
    rows = [[5, "a", "fit", [[0, 1]], [[i%3, i%2] for i in range(11)]],
            [6, "b", "fit", [], [[1, 0], [2, 1]]],
            [7, "c", "fit", [[2, 1], [1, 0]], [[0, 0], [0, 1], [0, 0]]],
            [8, "d", "first", [], [[0, 1], [1, 1]]],
            [9, "e", "recover", [[0, 1]], [[2, 1], [0, 0]]]]
    return dict(rows=rows, items=items)


def compilers():
    packet = case()
    return {arm: d.compile_model(packet["items"], d.fit(packet, arm)) for arm in d.ARMS}


class DistillationTests(TestCase):
    def test_fit_and_projection_ignore_nonfit_labels(self):
        data = case()
        original = d.fit(data)
        data["rows"][3:] = [(0, None, "first"), (0, None, "recover")]
        self.assertEqual(d.fit(data), original)
        data["rows"].append((0, None, "test"))
        with self.assertRaises(ValueError):
            d.fit(data)

    def test_teacher_billed_but_absent_from_distilled_service(self):
        for arm in d.ARMS:
            timing = {}
            with patch.object(d.ref, "fit", wraps=d.ref.fit) as fit:
                trained = d.fit(case(), arm, timing=timing)
            self.assertEqual(fit.call_count, int(arm != "student"))
            self.assertEqual("base" in trained, arm in ("teacher", "hard"))
            self.assertEqual("early" in trained, arm == "base")
            self.assertEqual("fast" in trained, arm != "teacher")
            if arm == "student":
                self.assertEqual(timing["teacher_fit_ns"], 0)
            if arm == "base":
                with patch.object(d.compact, "base_forecasts", side_effect=AssertionError):
                    self.assertEqual(len(d.losses(case(), trained)), 5)
            self.assertEqual(set(timing), {"projection_ns", "teacher_fit_ns", "student_fit_ns"})

    def test_hard_switch_preserves_warmed_student_bit_for_bit(self):
        compiled = compilers()
        for history in [[], [[0, 1]]*4, [[2, 1]]*60]:
            for n in (1, 7, 8, 9, 40):
                events = [(i%3, i%2) for i in range(n)]
                paths = {k: list(d.forecasts([0, 0, 0, iter(history), iter(events)], c))
                         for k, c in compiled.items()}
                self.assertEqual(paths["hard"], paths["teacher"][:8]+paths["student"][8:])
                self.assertEqual(paths["base"][8:], paths["student"][8:])
                self.assertEqual(len(paths["base"]), n)

    def test_no_target_label_or_stream_length_lookahead(self):
        class Hidden:
            def __getitem__(self, i):
                if i != 0:
                    raise AssertionError("label leakage")
                return 0

        class Stream:
            def __len__(self):
                raise AssertionError("future length")
            def __iter__(self):
                yield Hidden()
                raise AssertionError("future question")

        for comp in compilers().values():
            pred = next(d.forecasts([None, None, None, [], Stream()], comp))
            self.assertTrue(.01 <= pred <= .99)

    def test_feedback_boundary_at_step_eight(self):
        comp = compilers()
        for arm in ("base", "hard"):
            a, b = [list(d.forecasts([0, 1, None, [], [(0, 1)]*7+[(0, y), (0, 0)]],
                                     comp[arm])) for y in (0, 1)]
            self.assertEqual(a[:8], b[:8])
            self.assertNotEqual(a[8], b[8])

    def test_prefix_projection_does_not_train_on_later_teacher_outputs(self):
        data = case()
        data["rows"] = data["rows"][:3]
        teacher, student = d.ref.fit(data, "base"), fast.fit(data)
        before = d._projection(data, student, teacher)
        original = d.compact.base_forecasts
        def limited(*args):
            for i, p in enumerate(original(*args)):
                if i >= 8:
                    raise AssertionError("extra supervision")
                yield p
        with patch.object(d.compact, "base_forecasts", limited):
            self.assertEqual(d._projection(data, student, teacher), before)

    def test_short_history_closer_to_teacher_can_hurt(self):
        # At cold start a .25 teacher and a .75 student disagree. Moving
        # toward .25 lowers imitation error but raises Brier when y=1.
        model = dict(arm="base", mean=[.5], frozen=False, fast=[[.75], [0.]*3],
                     early=[[-.25], [0.]*3])
        c = d.compile_model([[0]*4], model)
        first = next(d.forecasts((0, None, None, [], [(0, 1)]), c))
        self.assertEqual(first, .5)
        self.assertLess((first-.25)**2, (.75-.25)**2)
        self.assertGreater((first-1)**2, (.75-1)**2)

    def test_alignment_uses_all_events_and_correct_sign(self):
        terms = d._alignment([.75, .25], [.25, .75], [.5, .25], [(0, 1), (0, 0)])
        self.assertEqual(terms, (.03125, .125, -.0625, .09375, -.09375))
        with self.assertRaises(ValueError):
            d._alignment([.25], [.5], [.5], [(0, 0), (1, 1)])

    def test_invalid_projection_missing_answer_and_wrong_arm(self):
        data = case()
        model = d.fit(data)
        with self.assertRaises(ValueError):
            d.losses(data, model, "hard")
        with self.assertRaises(ValueError):
            d.compile_model(data["items"], dict(model, early=[[.1]*3, [0., 0., float("nan")]]))
        for comp in compilers().values():
            pred = d.forecasts([1, None, "fit", [], [(0, None), (1, 0)]], comp)
            next(pred)
            with self.assertRaises(ValueError):
                next(pred)

    def test_wrong_input_rejected_before_reading_payload(self):
        with patch("pathlib.Path.read_bytes", return_value=b'{"stage":"test"}') as fake:
            with self.assertRaises(ValueError):
                d.development("unavailable")
            fake.assert_called_once()
