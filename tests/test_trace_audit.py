"""Check the online model against independent log and packed-state calculations."""
import unittest
from itertools import product

from dmpm import trace_audit as t


def replay(a, b, g, x, tail):
    # Reconstruct each coordinate from the ordered inputs. The second
    # trace never uses the pre-update value of the first.
    def clip(n):
        return sorted((0, n, 7))[1]

    path = [clip(a + g * x * (a // 4 + 1))]
    for event in tail:
        path.append(clip(path[-1] + event))
    for u, sign in zip(path, (x, *tail)):
        if u > 3:
            b = clip(b + sign)
    return path[-1], b


def packed_after(state, delta):
    a, b = divmod(state, 8)
    if 0 <= a + delta < 8:
        a += delta
    if a // 4 and 0 <= b + delta < 8:
        b += delta
    return a * 8 + b


def packed_closure():
    """Independently iterate all previously seen states until no new pair."""
    def pack(pair):
        return 8 * pair[0] + pair[1]

    pairs = set()
    for a, b, g, x in product(range(8), range(8), (0, 1), (-1, 1)):
        first = pack(replay(a, b, g, x, ()))
        second = pack(replay(a, b, 0, x, ()))
        pairs.add((first, second))
    sizes = []
    while not sizes or sizes[-1] != len(pairs):
        sizes.append(len(pairs))
        pairs |= {(packed_after(p, x), packed_after(q, x))
                  for p, q in pairs for x in (-1, 1)}
    return sizes


class TraceAuditTest(unittest.TestCase):
    def test_restore_one_cannot_erase_both(self):
        result = t.compare(3, 2, 1, 1)
        self.assertEqual(result["observed"], (4, 3))
        self.assertEqual(result["restore_first"], (3, 3))
        self.assertEqual(result["gate_off"], (3, 2))

    def test_gate_off_keeps_the_signal(self):
        result = t.compare(4, 3, 0, -1)
        self.assertEqual(result["observed"], (4, 2))
        self.assertEqual(result["observed"], result["gate_off"])
        self.assertEqual(result["drop_event"], (4, 3))

    def test_same_endpoint_different_clean_world(self):
        # A saturated first level erases which of two prefixes led here.
        examples = [t.compare(a, 0, 1, 1) for a in (5, 6)]
        self.assertEqual(examples[0]["observed"], examples[1]["observed"])
        self.assertNotEqual(examples[0]["gate_off"], examples[1]["gate_off"])

    def test_post_bridge_sign_reversal(self):
        first = t.compare(3, 1, 1, 1)
        last = t.compare(3, 1, 1, 1, iter((1, -1, 1, -1)))
        self.assertEqual(first["observed"][1] - first["gate_off"][1], 1)
        self.assertEqual(last["observed"][1] - last["gate_off"][1], -1)

    def test_independent_replay_all_four_step_histories(self):
        for a, b, g, x in product(range(8), range(8), (0, 1), (-1, 1)):
            for tail in product((-1, 1), repeat=4):
                observed = t.compare(a, b, g, x, tail)
                self.assertEqual(observed["observed"], replay(a, b, g, x, tail))
                self.assertEqual(observed["gate_off"], replay(a, b, 0, x, tail))

    def test_panel_separates_worked_example_from_other_paths(self):
        self.assertEqual(t.panel(True), dict(
            paths=4032, gate_on=2016, observed_differs=1254,
            restore_residual=244, drop_mismatch=1284, second_reversals=22,
            endpoint_sum=[13852, 15848]))
        full = t.panel()
        self.assertEqual(full["paths"], 4096)
        self.assertEqual(full["gate_on"], 2048)
        self.assertEqual(full["restore_residual"], 260)
        self.assertEqual(full["second_reversals"], 23)

    def test_downstream_signal(self):
        self.assertEqual(t.endogenous(), dict(
            paths=8192, changed_signal=2048, different_end=770))

    def test_minimum_exact_state_capacity(self):
        result = t.capacity()
        self.assertEqual(result["ordinary"], 64)
        self.assertEqual(result["before_evidence_if_gate_arrives_first"], 128)
        self.assertEqual(result["paired_through_depth"], packed_closure())
        self.assertEqual(result["paired_through_depth"][:5], [171, 245, 346, 471, 620])
        self.assertEqual(result["paired_all"], 1821)
        self.assertEqual(result["paired_bits"], 11)

    def test_reject_bad_levels_signs_and_gate(self):
        for a, b, g, x in ((8, 1, 1, 1), (3, -1, 1, 1), (1, 1, True, -1),
                           (0, 0, 2, 1), (1, 2, 1, 0), (1, 2, 1, .5)):
            with self.assertRaises(ValueError):
                t.bridge(a, b, g, x)
        with self.assertRaises(ValueError):
            t.compare(3, 2, 1, 1, (1, True))
        with self.assertRaises(ValueError):
            t.panel(1)


if __name__ == "__main__":
    unittest.main()
