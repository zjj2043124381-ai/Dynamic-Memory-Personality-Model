"""R66 anonymous-key probes. No real data or process measurements."""
from copy import deepcopy
from importlib.util import find_spec
import json
from statistics import fmean
from unittest import TestCase, skipUnless

from dmpm.activation_cost import encode
from research.round66 import ablate as a, anonymous as m


# Item 0/1 share key A in the fitting catalog. Item 2 has key B.
# Items 3/4 alias A in the held catalog, item 5 is a B singleton.
ITEMS = [[0, 1, 0, 0], [0, 1, 2, 0], [1, 2, 0, 1],
         [0, 1, 1, 0], [0, 1, 4, 0], [1, 2, 4, 1]]


def data():
    dev = dict(items=deepcopy(ITEMS), rows=[])
    for j in range(24):
        u, v = j % 2, (j//2) % 2
        dev["rows"].append([j//2, f"train-{j}", "fit",
                            [[0, u], [1, v], [2, 1-v]], [[0, u], [2, 1-v]]])
    test = dict(items=deepcopy(ITEMS), rows=[
        [10, "pupil-a", "test", [[0, 1], [1, 0]], [[3, 0], [4, 1], [5, 1]]],
        [10, "pupil-b", "test", [[0, 0], [2, 1]], [[3, 0], [5, 1]]],
        [10, "pupil-c", "test", [], [[5, 0]]],
        [11, "pupil-d", "test", [[0, 1]], [[4, 1]]]])
    return dev, test


class NeverRead:
    def __init__(self, i):
        self.i = i

    def __getitem__(self, j):
        if j:
            raise AssertionError("forbidden feedback")
        return self.i


class PairTests(TestCase):
    def test_reciprocal_and_fractional_tail(self):
        # 5% of 25 is 1.25 pupils. Pair same-person losses before ranking.
        pairs = [(.95, .15), (.5, .1), (.1, .9)]+[(0., 0.)]*22
        s = a._compare(pairs)
        self.assertEqual((s["helped"], s["harmed"], s["tied"]), (1, 2, 22))
        self.assertAlmostEqual(s["paired_tail5"], .72)
        self.assertAlmostEqual(s["reverse_paired_tail5"], .64)
        self.assertNotAlmostEqual(s["paired_tail5"], s["memory_tail5"]-s["other_tail5"])
        self.assertAlmostEqual(s["gain"], -.4/25)
        self.assertEqual(a._compare([]), {"people": 0})
        self.assertIsNone(a._tail([]))

    def test_donor_assignment_is_blind_and_order_independent(self):
        rows = data()[1]["rows"]
        for matched in (False, True):
            ids = a.donors(rows, same_length=matched)
            self.assertEqual(set(ids), set(ids.values()))
            self.assertEqual(len(ids), 2 if matched else 3)
            for i, j in ids.items():
                self.assertNotEqual(i, j)
                self.assertEqual(rows[i][0], rows[j][0])
                if matched:
                    self.assertEqual(len(rows[i][3]), len(rows[j][3]))
            rev = [r[:3]+[[None]*len(r[3]), None] for r in rows[::-1]]
            changed = a.donors(rev, same_length=matched)
            self.assertEqual({rows[i][1]: rows[j][1] for i,j in ids.items()},
                             {rev[i][1]: rev[j][1] for i,j in changed.items()})

    def test_mask_preserves_head(self):
        model = {"offset": [.1], "prior": [.2], "beta": [1, 2, 3, 4, 5]}
        for n in (1, 2):
            alt = a._mask(model, n)
            self.assertEqual(alt["offset"], [.1])
            self.assertEqual(alt["prior"], [.2])
            self.assertEqual(alt["beta"], model["beta"][:-n]+[0.]*n)
        self.assertEqual(model["beta"], [1, 2, 3, 4, 5])


@skipUnless(find_spec("numpy"), "R66 refit needs numpy")
class AblationTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev, cls.test = data()
        cls.model = m.fit(cls.dev)

    def test_restrictions_and_counts(self):
        result = a.report(self.dev, self.test, self.model)
        self.assertEqual((result["status"], result["release"]), ("PARTIAL", "BLOCKED"))
        self.assertFalse(result["process_cost_tested"])
        self.assertEqual(result["history"]["events"], 5)
        self.assertEqual(result["history"]["repeats"], 1)
        self.assertEqual(result["history"]["distinct_person_keys"], 4)
        self.assertAlmostEqual(result["history"]["mean_inverse_concentration"], 4/3)
        self.assertEqual(result["history"]["query_aggregate_reads"]["memory"], 35)
        panels = result["panels"]
        for name, people, events in (("all", 4, 7), ("short", 4, 7), ("cold", 1, 1),
                                     ("catalog_multiple", 3, 4), ("person_multiple", 1, 2),
                                     ("no_exact_history", 2, 2), ("one_exact_history", 2, 3),
                                     ("repeated_exact_history", 1, 2)):
            self.assertEqual((panels[name]["people"], panels[name]["forecasts"]),
                             (people, events), name)
        pairs = panels["all"]["contrasts"]
        self.assertEqual(pairs["school_swap"]["people"], 3)
        self.assertEqual(pairs["length_swap"]["people"], 2)
        self.assertEqual(panels["cold"]["contrasts"]["no_history"]["tied"], 1)
        for v in pairs.values():
            self.assertEqual(v["helped"]+v["harmed"]+v["tied"], v["people"])

    def test_preserve_paired_targets_and_reference(self):
        res = a.report(self.dev, self.test, self.model)
        panel = res["panels"]["all"]["contrasts"]
        before = m.losses(self.test, self.model)
        self.assertEqual(panel["pooled"]["memory_mean"], fmean(before))
        self.assertEqual(panel["pooled"]["other_mean"], fmean(m.losses(self.test, self.model, "pooled")))
        packet = m.prepare(self.test, "test")
        rows = packet["rows"]
        cc = m.compile_model(self.model)
        for name, matched in (("school_swap", False), ("length_swap", True)):
            changed = []
            for i, j in a.donors(rows, same_length=matched).items():
                changed.append(rows[i][:3]+[rows[j][3], rows[i][4]])
            expected = m.losses(dict(packet, rows=changed), self.model)
            self.assertAlmostEqual(panel[name]["other_mean"], fmean(expected))
        for r in rows:
            self.assertEqual(len(a._score(r, cc, [])), len(r[4]))

    def test_one_oov_key_and_no_possible_swap(self):
        raw = dict(items=[[4, 7, 0, 8]], rows=[[1, "only", "test", [], [[0, 1]]]])
        held_topic = next(i for i in range(40) if m.split([[4, 7, i, 8]])[0])
        raw["items"][0][2] = held_topic
        panels = a.report(self.dev, raw, self.model)["panels"]
        self.assertEqual(panels["catalog_multiple"]["people"], 0)
        self.assertEqual(panels["person_multiple"]["people"], 0)
        self.assertEqual(panels["all"]["contrasts"]["school_swap"], {"people": 0})
        self.assertEqual(panels["all"]["contrasts"]["no_history"]["memory_mean"], .25)
        raw["rows"][0][4] = []
        self.assertEqual(a.report(self.dev, raw, self.model)["panels"]["all"]["people"], 0)

    def test_no_forbidden_labels_no_mutation_and_aggregate_output(self):
        dev, test = data()
        initial = encode([dev, test, self.model])
        original = a.report(dev, test, self.model)
        self.assertEqual(encode([dev, test, self.model]), initial)
        self.assertNotIn(b"pupil-", encode(original))
        self.assertEqual(json.loads(encode(original)), original)
        for r in dev["rows"]:
            r[3].append(NeverRead(3))
            r[4].append(NeverRead(5))
        for r in test["rows"]:
            r[3].append(NeverRead(3))
            r[4].append(NeverRead(0))
        self.assertEqual(a.report(dev, test, self.model), original)

    def test_all_arms_see_one_key_no_target_label_or_future(self):
        packet = m.prepare(self.test, "test")
        row = packet["rows"][0]
        def queries():
            yield NeverRead(row[4][0][0])
            raise AssertionError("future event consumed")
        for name in m.ARMS:
            cc = m.compile_model(self.model, name)
            expected = next(m.forecasts(row, cc))
            self.assertEqual(next(m.forecasts([None]*3+[row[3], queries()], cc)), expected)
            edited = [None]*3+[row[3][::-1], [NeverRead(k) for k,_ in row[4]]]
            self.assertEqual(list(m.forecasts(row, cc)), list(m.forecasts(edited, cc)))

    def test_development_prediction_stage_is_not_training(self):
        dev, test = data()
        for row in test["rows"]:
            row[0] += 100
            row[2] = "first"
        dev["rows"].extend(test["rows"])
        self.assertEqual(m.fit(dev), self.model)
        self.assertEqual(a.report(dev, dev, self.model)["panels"]["all"]["people"], 4)
