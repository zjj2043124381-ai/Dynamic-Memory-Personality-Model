"""Independent small calculations for school and shared-item sensitivity."""
import json
from random import Random
from unittest import TestCase

import numpy as np

from research.round65.uncertainty import compare


def _exact(rows, schools, items):
    """Small scalar oracle, with separate per-pupil and population ratios."""
    people = {}
    for school, person, item, left, right in rows:
        k = school, person
        a, b, mass = people.get(k, (0., 0., 0.))
        people[k] = (a+items[item]*left, b+items[item]*right, mass+items[item])
    values = [((a-b)/w, a/w, b/w, schools[school])
              for (school, _), (a, b, w) in people.items()]
    total = sum(x[-1] for x in values)

    def tail(i):
        mass = total/20
        remaining = mass
        result = 0.
        for record in sorted(values, key=lambda z: -z[i]):
            step = min(remaining, record[-1])
            result += step*record[i]
            remaining -= step
        return result/mass

    return dict(mean=sum(d*w for d, _, _, w in values)/total,
                harm=sum(w for d, _, _, w in values if d > 1e-14)/total,
                tail5=tail(0), tail_gap=tail(1)-tail(2))


class UncertaintyTests(TestCase):
    def test_equal_pupil_not_equal_event_or_school(self):
        rows = [(1, 7, 1, .1, .5)]*4+[(1, 8, 1, .2, .3), (2, 7, 1, .5, .1)]
        out = compare(rows, 65, 19)
        self.assertEqual(out["support"]["people"], 3)
        self.assertEqual(out["support"]["people_one_event"], 2)
        self.assertAlmostEqual(out["point"]["mean"], -.1/3)
        self.assertAlmostEqual(out["point"]["harm"], 1/3)
        self.assertAlmostEqual(out["item"]["mean"]["p025"], -.1/3)

    def test_independent_scalar_reconstruction(self):
        rng = Random(1165)
        events = [(s, p, i, rng.random(), rng.random())
                  for s in range(3) for p in range(15) for i in range(4)
                  if (s+p+i) % 3]
        seed, draws = 1913, 9
        x, y = (np.random.Generator(np.random.PCG64(k))
                for k in np.random.SeedSequence(seed).spawn(2))
        sw, iw = x.exponential(size=(draws, 3)), y.exponential(size=(draws, 4))
        report = compare(events, seed, draws)
        for label in ("school", "item", "joint"):
            exact = [_exact(events, [1]*3 if label == "item" else a,
                            [1]*4 if label == "school" else b)
                     for a, b in zip(sw, iw, strict=True)]
            for metric in exact[0]:
                values = [r[metric] for r in exact]
                q = np.quantile(values, [.025, .5, .975])
                panel = report[label][metric]
                for name, value in zip(("p025", "median", "p975"), q, strict=True):
                    self.assertAlmostEqual(panel[name], value, places=12)
                if metric != "harm":
                    self.assertEqual(panel["negative"], sum(v < -1e-14 for v in values))
        self.assertEqual(report["support"]["shared_items"], 4)
        self.assertEqual(report["support"]["school_item_cells"], 12)

    def test_synthetic_common_item_reversal(self):
        # Both schools see both items. The schools share the *same* random
        # item weight. School-only reweighting cannot reverse the ranking.
        rows = [(s, "p", i, v, .5) for s in (1, 2)
                for i, v in (("good", .1), ("bad", .8))]
        out = compare(rows, 65011, 256)
        self.assertEqual(out["school"]["mean"]["flip_rate"], 0)
        self.assertGreater(out["item"]["mean"]["flip_rate"], .2)
        self.assertEqual(out["item"]["mean"]["negative"], out["joint"]["mean"]["negative"])

    def test_identity_and_zero_reference(self):
        out = compare([(0, "id", "one", .123, .123)], 23, 3)
        self.assertEqual(out["point"]["harm"], 0)
        self.assertIsNone(out["joint"]["mean"]["flip_rate"])
        self.assertEqual(out["joint"]["mean"]["ties"], 3)
        self.assertEqual(out["support"]["shared_items"], 0)

    def test_partial_tail_mass(self):
        rows = [(0, 0, 1, .5, 1), (0, 1, 1, .4, .1)]
        rows += [(0, s+2, 1, .2, .2) for s in range(28)]
        out = compare(rows, 2, 4)
        self.assertAlmostEqual(out["point"]["tail5"], .3/1.5)
        self.assertAlmostEqual(out["point"]["tail_gap"], (.5+.2-1-.1)/1.5)

    def test_deterministic_and_json_safe(self):
        rows = [(s, p, str(i), .1*p, .2*i) for s in (1, 2) for p in (1, 2, 3)
                for i in (1, 2)]
        out = compare(iter(rows), 98, 71)
        self.assertEqual(out, compare(reversed(rows), 98, 71))
        self.assertEqual(out["release"], "BLOCKED")
        json.dumps(out, allow_nan=False)

    def test_reject_bad_events_or_random_parameters(self):
        for row in [(None, 1, 1, .1, .2), (1, 1, "", .1, .2), (1, True, 1, .3, .2),
                    (1, 2, 3, -1, 0), (1, 1, 1, float("nan"), 0),
                    (1, 2, 1, 0, float("inf")), (1, 2, 3, True, 1)]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                compare([row], 1, 1)
        for seed, draws in ((True, 2), (-1, 3), (1, False), (0, 1.5), (0, 0)):
            with self.assertRaises(ValueError):
                compare([(1, 1, 1, 0, .5)], seed, draws)
        with self.assertRaises(ValueError):
            compare([], 1)

    def test_development_stage_fails_before_loading_events(self):
        from pathlib import Path
        from unittest.mock import patch
        from research.round65.uncertainty import development

        with patch.object(Path, "read_bytes", autospec=True,
                          return_value=b'{"stage":"test"}') as get:
            with self.assertRaises(ValueError):
                development(".")
        get.assert_called_once_with(Path("manifest"))
