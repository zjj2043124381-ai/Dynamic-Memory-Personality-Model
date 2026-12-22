from itertools import product
from unittest import TestCase

from dmpm.coupling import _backward, _trees, study
from dmpm.plasticity import Episode, Rule, _feedback_input, replay


class CouplingTests(TestCase):
    def test_affine_endpoints_against_every_two_step_vertex_policy(self):
        # At each of five joint histories, pair the two next actions using
        # the same U or mirrored U. Integrate via exact dyadic subintervals.
        levels = [((.25, .75),), ((.5, .25), (.75, .5))]
        leaves = [(0.,), (.008,), (.02,), (.025,)]
        estimates, _ = _backward(levels, leaves)
        u = (.125, .375, .625, .875)
        values = []
        for policy in product((0, 1), repeat=5):
            hits = 0
            for r, s in product(u, repeat=2):
                a = int(r < .25)
                b = int((1-r if policy[0] else r) < .75)
                x = 2*a + int(s < levels[1][a][0])
                v = 1-s if policy[1+2*a+b] else s
                y = 2*b + int(v < levels[1][b][1])
                hits += abs(leaves[x][0] - leaves[y][0]) > .01
            values.append(hits/16)
        self.assertEqual(estimates[:2], (min(values), max(values)))
        self.assertEqual((estimates[2], estimates[4]), (values[0], values[-1]))
        self.assertLessEqual(estimates[0], estimates[3])
        self.assertLessEqual(estimates[3], estimates[1])

    def test_independent_randomness_can_separate_identical_actors(self):
        values, hits = _backward([((.5, .5),)], [(0.,), (.02,)])
        self.assertEqual(hits, 2)
        self.assertEqual(values, (0., 1., 0., .5, 1., .5))
        self.assertEqual(_backward([((.5, .5),)], [(0.,), (.01,)])[1], 0)

    def test_corrected_leaf_matches_replay_for_every_realized_action_path(self):
        initial, error, plan, suffix, _ = _feedback_input(29)
        levels, leaves = _trees(initial, error, plan, suffix)
        for k, actions in enumerate(product((-1, 1), repeat=6)):
            log = initial + [error]
            prefix = 0
            for day, (action, (_, cues, w, flip, _)) in enumerate(zip(actions, plan), 2):
                current = replay("p", log, day-1, Rule())
                self.assertEqual(current.read(("A",), day).probability, levels[day-2][prefix][1])
                log.append(Episode("p", f"m{day}", day, day, cues, -action if flip else action, w))
                prefix = 2*prefix + int(action == 1)
            result = replay("p", log + suffix, 15, Rule(), excluded=("X",))
            self.assertEqual(leaves[k], tuple(result.read((c,), 16).probability for c in "BCDEF"))

    def test_fixed_panel_and_control(self):
        report = study()
        self.assertEqual(report["distinct_initial_histories"], 48)
        self.assertEqual(report["terminal_pairs"], 196608)
        self.assertEqual(report["qualifying_terminal_pairs"], 188224)
        expected = report["expected_count"]
        for name, target in dict(minimum=34.316442947075, maximum=46.397804651347,
                                 common=34.833461714241, independent=44.459363425666,
                                 opposite=46.251064430269,
                                 independent_no_error=42.854023691038).items():
            self.assertAlmostEqual(expected[name], target, places=9)
