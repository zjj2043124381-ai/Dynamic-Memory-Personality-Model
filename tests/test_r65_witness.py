"""No real rows. All exact-prefix collision examples are invented."""
import json
from math import nextafter
from unittest import TestCase

from research.round65 import witness as w


def row(key, y, school, history=(), item=0):
    return [school, key, "test", list(history), [(item, y)]]


def constant(p):
    def predict(person):
        for _ in person[4]:
            yield p
    return predict


def run(rows, probabilities=(.49, .49, .5, .51)):
    return w._audit(rows, 4, tuple(map(constant, probabilities)))


class PrefixWitnessTests(TestCase):
    def test_conflict_lower_bound_and_fast_excess_are_distinct(self):
        # p=.49 necessarily fails for y=1. A different deterministic
        # predictor can move the failures to the smaller y=0 group.
        data = [row("a", 0, 9), row("b", 1, 10), row("c", 1, 10)]
        out = run(data)
        self.assertTrue(out["post_hoc"])
        groups = out["first"]["both_cross"]
        self.assertEqual(groups["people"], 3)
        self.assertEqual(groups["conflicts"], 1)
        self.assertEqual(groups["lower_bound"], 1)
        self.assertEqual(groups["fast_breaches"], 2)
        other = run(data, (.51, .49, .5, .51))
        self.assertEqual(other["first"]["all"]["fast_breaches"], 1)
        self.assertEqual(out["prefix_breaches"], {"base": 0, "logit": 2, "window": 2, "any": 2})
        self.assertEqual(out["first"], out["zero_history"])
        self.assertEqual(out["with_history"]["all"]["people"], 0)
        self.assertEqual(out, run(reversed(data)))
        json.dumps(out, allow_nan=False)

    def test_require_same_item_and_complete_ordered_history(self):
        a, b = ((1, 1), (2, 0)), ((2, 0), (1, 1))
        data = [row("a", 0, 1, a), row("b", 1, 2, b),
                row("c", 1, 2, a, 3), row("d", 1, 2, ((1, 0), (2, 0)))]
        self.assertEqual(run(data)["first"]["all"]["groups"], 4)
        self.assertEqual(run(data)["first"]["all"]["lower_bound"], 0)
        data.append(row("e", 1, 1, a))
        out = run(data)
        self.assertEqual(out["with_history"]["both_labels"]["lower_bound"], 1)
        self.assertEqual(out["first"]["both_cross"]["lower_bound"], 0)

    def test_no_unobserved_label_or_hidden_followup_in_the_bound(self):
        data = [row("a", 1, 1), row("b", 1, 2)]
        out = run(data)
        self.assertEqual(out["first"]["cross_school"]["conflicts"], 1)
        self.assertEqual(out["first"]["all"]["lower_bound"], 0)
        data[1][4].append((1, 0))
        self.assertEqual(run(data)["first"], out["first"])
        data[0][4][0] = (0, 0)
        compatible = run(data, (.5, .499, .5, .501))
        self.assertEqual(compatible["first"]["both_cross"]["groups"], 1)
        self.assertEqual(compatible["first"]["both_cross"]["lower_bound"], 0)

    def test_mask_catches_identity_or_label_access_even_at_one_ulp(self):
        def leaking(person):
            yield nextafter(.5, 1.) if person[1] is not None else .5
        with self.assertRaisesRegex(ValueError, "identity"):
            w._audit([row("a", 1, 1)], 4, (constant(.49), leaking, constant(.5), constant(.51)))

    def test_group_checks_bitwise_consistency_even_when_mask_matches(self):
        calls = []

        def hidden_state(person):
            calls.append(1)
            yield .5 if len(calls) <= 2 else nextafter(.5, 1.)
        with self.assertRaisesRegex(ValueError, "unequal predictions"):
            w._audit([row("a", 0, 1), row("b", 1, 2)], 4,
                     (constant(.49), hidden_state, constant(.5), constant(.51)))

    def test_earlier_breach_cannot_be_erased(self):
        a = row("a", 0, 1)
        a[4] += [(0, 1), (0, 1)]
        out = run([a], (.8, .5, .5, .5))
        self.assertEqual(out["events"], 3)
        self.assertEqual(out["prefix_breaches"]["any"], 1)
        self.assertEqual(out["unbroken"], 1)
        self.assertEqual(out["first"]["all"]["conflicts"], 0)
        self.assertEqual(out["conflicts"], 2)

    def test_bad_rosters_and_labels(self):
        a = row("a", 0, 1)
        for rows in ([], [a, a], [row("x", 2, 1)], [row("x", True, 1)],
                     [row("x", 0, 1, ((-1, 1),))], [row("x", 0, 1, item=7)],
                     [[1, "id", "dev", [], [(0, 1)]]], [[1, "id", "test", [], []]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                run(rows)
        with self.assertRaises(ValueError):
            run([a], (.5, .5, float("nan"), .5))

    def test_public_api_with_locked_model_shape(self):
        def head(name, size):
            return {"mean": [.5], "frozen": False, name: [[0.], [0.]*size]}
        model = {"fast": {"mean": [.5], "frozen": False, "fast": [[.5], [0.]*3]},
                 "base": head("base", 9), "logit": head("logit", 14),
                 "window": head("window", 2)}
        data = {"items": [[0, 0, 0, 0]], "rows": [row("x", 1, 1), row("y", 0, 2)]}
        out = w.report(data, model)
        self.assertEqual(out["first"]["both_cross"]["people"], 2)
        self.assertEqual(out["first"]["all"]["lower_bound"], 0)
        self.assertEqual(out["prefix_breaches"]["any"], 0)
