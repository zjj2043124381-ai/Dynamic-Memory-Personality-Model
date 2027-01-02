"""All synthetic. The trusted projection must remove prohibited observations."""
from copy import deepcopy
from importlib.util import find_spec
import json
from statistics import fmean
from unittest import TestCase, skipUnless

from dmpm.activation_cost import encode
from research.round66 import anonymous as m


# 0 and 1 train. 2 and 3 are held aliases. 4 is a held disjoint key.
ITEMS = [[0, 1, 0, 0], [1, 2, 2, 1], [0, 1, 1, 0], [0, 1, 4, 0], [1, 2, 4, 1]]


class NoAnswer:
    def __init__(self, key):
        self.key = key

    def __getitem__(self, idx):
        if idx != 0:
            raise AssertionError("prohibited label access")
        return self.key


def fixture():
    data = []
    for j in range(16):
        y = j % 2
        data.append([j//2, str(j), "fit", [[0, y], [1, (j//2)%2], [2, 1-y]],
                     [[0, y], [1, (j//2)%2], [4, y]]])
    data.extend([[20, "a", "first", [[2, 1], [0, 0], [1, 1]], [[2, 0], [3, 1], [1, 1]]],
                 [21, "b", "recover", [], [[4, 1]]],
                 [22, "c", "first", [[3, 1]], [[0, 0]]]])
    return dict(rows=data, items=deepcopy(ITEMS))


class FilterTests(TestCase):
    def test_whole_family_and_duplicates(self):
        items = ITEMS + [[0, 4, 1, 2], [1, 2, 1, 0]]
        self.assertEqual(m.split(items), (False, False, True, True, True, True, False))
        self.assertEqual(m.coverage(ITEMS), dict(items=5, held_items=3, families=5,
                         held_families=3, aliases=2, held_multiplicity=[2, 1],
                         held_singletons=1, shared_alias_items=3))

    def test_projection_and_no_forbidden_access(self):
        data = fixture()
        data["rows"][-3][3][0] = NoAnswer(2)
        data["rows"][-3][4][-1] = NoAnswer(1)
        d = m.prepare(data, "validation")
        self.assertEqual(d["counts"], dict(retained=2, excluded=1, scored=2, schools=2,
                                           prior=2, forecasts=3, short=2, cold=1))
        self.assertEqual(d["rows"][0][4], [[[0,1,-1,0],0], [[0,1,-1,0],1]])
        self.assertEqual(d["rows"][1][3], [])
        for row in d["rows"]:
            for k, _ in row[3]+row[4]:
                self.assertEqual(k[2], m.OOV)

    def test_repeated_source_and_wrong_folds(self):
        for field, value in ((0, 0), (1, "0"), (2, "test"),
                             (3, [[1, 1], [1, 0]]), (4, [[-1, 0]]), (4, [[2, True]])):
            data = fixture()
            data["rows"][-3][field] = value
            with self.assertRaises(ValueError):
                m.prepare(data, "validation")
        for items in ([], [[True, 0, 0, 1]], [[1, 2, 0]], [[1, 0, -1, 2]]):
            with self.assertRaises(ValueError):
                m.split(items)

    def test_conflicting_answers_bound(self):
        self.assertEqual(m.alias_floor(fixture()), dict(scored=2, repeated_people=1,
                         conflicting_people=1, hindsight_brier_lower_bound=.125))
        data = fixture()
        data["rows"][-3][4][0][1] = 1
        floor = m.alias_floor(data)
        self.assertEqual(floor["hindsight_brier_lower_bound"], 0)
        self.assertEqual(floor["conflicting_people"], 0)


@skipUnless(find_spec("numpy"), "R66 regression needs numpy")
class ForecastTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()
        cls.model = m.fit(cls.data)
        cls.val = m.prepare(cls.data, "validation")

    def test_excluded_labels_and_folds_have_zero_fit_effect(self):
        raw = fixture()
        for row in raw["rows"][:-3]:
            row[3][-1] = NoAnswer(2)
            row[4][-1] = NoAnswer(4)
        for row in raw["rows"][-3:]:
            row[3:] = [None, None]
        self.assertEqual(m.fit(raw), self.model)
        raw["rows"][0][4][0][1] ^= 1
        self.assertNotEqual(m.fit(raw, "memory"), self.model["memory"])

    def test_no_forecast_feedback_or_identity(self):
        for arm in m.ARMS:
            compiled = m.compile_model(self.model, arm)
            row = self.val["rows"][0]
            p = list(m.forecasts(row, compiled))
            self.assertEqual(p[0], p[1])
            events = [NoAnswer(k) for k, _ in row[4]]
            edited = [None, None, None, row[3][::-1], iter(events)]
            self.assertEqual(p, list(m.forecasts(edited, compiled)))
            edited[4] = iter(events[:1])
            self.assertEqual(p[:1], list(m.forecasts(edited, compiled)))
            edited[4] = [[row[4][0][0], 1], [row[4][0][0], 0]]
            self.assertEqual(p, list(m.forecasts(edited, compiled)))

    def test_reindex_and_permute(self):
        raw = fixture()
        raw["items"].reverse()
        for row in raw["rows"]:
            for wave in row[3:]:
                wave.reverse()
                for event in wave:
                    event[0] = 4-event[0]
        self.assertEqual(m.fit(raw), self.model)
        for arm in m.ARMS:
            self.assertEqual(m.losses(self.data, self.model, arm), m.losses(raw, self.model, arm))

    def test_fit_and_service_contract(self):
        dev = json.loads(encode(m.prepare(self.data, "dev")))
        self.assertEqual(tuple(self.model), m.ARMS)
        for arm in m.ARMS:
            model = m.subset(self.model, arm)
            self.assertEqual(model, m.fit(dev, arm))
            brier = m.losses(self.val, json.loads(encode(model)), arm)
            self.assertEqual(brier, m.losses(self.data, self.model, arm))
            self.assertEqual(len(brier), 2)
            self.assertGreaterEqual(fmean(brier), .125)
            self.assertLessEqual(max(brier), 1.)
        with self.assertRaises(ValueError):
            m.fit(self.val)
        with self.assertRaises(ValueError):
            m.losses(dev, self.model)
        with self.assertRaises(ValueError):
            m.fit(dev, "answer_key")

    def test_distinct_arm_cost_and_unknown_key(self):
        trained = self.model["memory"]
        ratio = deepcopy(trained)
        ratio["beta"] = [1., 0., 0., 0., 0.]
        compiled = m.compile_model(ratio)
        row = [None]*3 + [[], [[[8,7,-1,9], 0]]]
        self.assertEqual(list(m.forecasts(row, compiled)), [.5])
        row[3] = [[[0,1,-1,0], 1]]
        self.assertGreater(next(m.forecasts(row, compiled)), .5)
        for arm in m.ARMS:
            self.assertEqual(len(m._channels((0,1,-1,0), arm)), m.READS[arm])
            self.assertLessEqual(m.READS[arm], 5)
        with self.assertRaises(ValueError):
            m.predict({}, [0,1,1,0], compiled)
        with self.assertRaises(ValueError):
            m.compile_model(dict(trained, frozen=False))
        with self.assertRaises(ValueError):
            m.compile_model(dict(trained, beta=[1., 0., 0., 0., float("nan")]))

    def test_private_test_projection_excludes_nonheld(self):
        raw = fixture()
        raw["rows"] = raw["rows"][-3:]
        for row in raw["rows"]:
            row[2] = "test"
        test = m.prepare(raw, "test")
        self.assertEqual(m.losses(raw, self.model), m.losses(test, self.model))
        self.assertEqual(m.losses(test, self.model), m.losses(self.val, self.model))
        with self.assertRaises(ValueError):
            m.fit(raw)
