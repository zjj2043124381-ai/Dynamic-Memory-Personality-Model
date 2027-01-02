"""R79 anti-leakage, budget and counterfactual stress. Developer seeds only."""
from collections import defaultdict
from copy import deepcopy
from itertools import product
from statistics import fmean
from unittest import TestCase
from unittest.mock import patch

from research.round79 import evaluate as e, options as o, replay as r, education


def fixture(y=(1, 0, 1, 0), lags=(1, 1, 1, 1)):
    events = tuple(o.Query(i, 500, 1, i, d) for i, d in enumerate(lags))
    return o.Case(True, events, tuple(y), len(y), "test")


class KnowledgeTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = tuple(o.panel(79001))
        cls.test = tuple(o.panel(79011))
        cls.model = o.fit(cls.fit)

    def test_time_and_distinct_origin_not_receipt_count(self):
        z = fixture(lags=(3, 1, 1, None))
        z = z._replace(inputs=tuple(x._replace(source=0) if i < 2 else x
                                    for i, x in enumerate(z.inputs)))
        trace = list(o.clocks(z))
        self.assertEqual(trace[1].arrivals, ())
        self.assertEqual(trace[2].arrivals[0][0], 1)
        self.assertEqual(trace[2].state[2], 1)
        self.assertEqual(trace[3].state[2], 2)
        self.assertEqual(list(o.clocks(z, dedupe=False))[3].state[2], 3)
        self.assertEqual([i for i, _ in trace[3].arrivals], [0, 2])

    def test_unavailable_feedback_and_new_keys_hidden_from_all_arms(self):
        case = fixture(lags=(3, None, 2, None))
        for name in o.ARMS:
            fixed = list(o.run(case, self.model, name))
            for t in range(len(case.inputs)):
                permitted = {i for i, x in enumerate(case.inputs)
                             if x.lag is not None and x.tick+x.lag <= t}
                class Mask:
                    def __getitem__(self, j):
                        if j not in permitted:
                            raise AssertionError("inspected an unmatured label")
                        return case.labels[j]
                def prefix():
                    yield from case.inputs[:t+1]
                    raise AssertionError("lookahead")
                blind = case._replace(inputs=prefix(), labels=Mask(), total=object(), regime=object())
                stream = o.run(blind, self.model, name)
                for _ in range(t+1):
                    decision = next(stream)
                self.assertEqual(fixed[t], decision)

    def test_fixed_first_movement_and_debt_attribution(self):
        x = fixture(lags=(None, None, None, None))
        for a in o.ARMS:
            first, second, *_ = o.run(x, self.model, a)
            self.assertTrue(first.enabled and first.start)
            self.assertEqual((second.debt, second.settled_debt), (300, 0))
        self.assertEqual([p.enabled for p in o.run(x, self.model, "settled")],
                         [True, False, False, False])

    def test_debt_is_not_the_value_of_intervening(self):
        # q=.5, p=.52, restart fee=300. One opportunity left.
        event = fixture().inputs[0]
        high, low = (o.gain(event, y)-300 for y in (1, 0))
        self.assertEqual((high, low), (19300, -20700))
        # Every outcome misses a debt of 25k, but the option is attractive.
        self.assertLess(max(high, low), 25000)
        self.assertGreater((3*high+low)/4, 0)
        # A debt of 5k can be repaired with chance .5 but value is negative.
        self.assertLess(5000, high)
        self.assertEqual((high+low)/2, -700)
        self.assertGreater((high+low)/2, -5000)

    def test_censoring_is_zero_future_not_an_excluded_path(self):
        for h in (0, 2, 4):
            self.assertEqual(o.outcome([1000], 0, h, False), (700, 0, 0))
        self.assertEqual(o.outcome([-100, 400, 700], 0, 2, True), (400, 0, 600))
        self.assertEqual(o.outcome([-100, 400, 700], 0, 0, True), (-300, 0, 0))

    def test_degenerate_paths_and_unsupported_fallback(self):
        empty = o.Case(True, (), (), 7, "empty")
        x = e._residual([empty], self.model, 0, None)
        self.assertEqual(x["counts"]["no_opportunity"], 1)
        self.assertEqual(x["paired"]["first_stop"]["improvement"], 0)
        for name in ("value", "two", "debt", "settled", "q"):
            paths = list(o.run(fixture(), ({}, {}), name))
            self.assertEqual([x.enabled for x in paths], [True, False, False, False])
        for lag in (0, -1, True):
            with self.assertRaises(ValueError):
                list(o.clocks(fixture(lags=(lag, 1, 1, 1))))
        with self.assertRaises(ValueError):
            list(o.panel(80000))

    def test_exact_uniform_and_exact_fee_matched_against_exhaustion(self):
        for n in range(1, 9):
            raw = [(-1)**i*(1234+12*i) for i in range(n)]
            by_dose, by_price = defaultdict(list), defaultdict(list)
            path = {}
            for flags in product((False, True), repeat=n-1):
                enabled = (True,)+flags
                starts = [v and (not i or not enabled[i-1]) for i,v in enumerate(enabled)]
                amount, blocks = sum(enabled), sum(starts)
                score = sum(x*g for x,g in zip(enabled, raw))-200*amount-100*blocks
                by_dose[amount].append(score)
                by_price[amount, blocks].append(score)
                path[amount, blocks] = [o.Decision(a, 0, b, True, 0) for a,b in zip(enabled, starts)]
            for key, acts in path.items():
                dose, price = e.equal(raw, acts)
                self.assertAlmostEqual(dose, fmean(by_dose[key[0]]))
                self.assertAlmostEqual(price, fmean(by_price[key]))
        with self.assertRaises(ValueError):
            e.occupancy(5, 4, 4)

    def test_independent_fit_distribution_and_replay(self):
        cases = self.test[:4]
        choices = [{a:tuple(o.run(c, self.model, a, .10)) for a in o.ARMS} for c in cases]
        with patch.object(o, "decide", side_effect=AssertionError),\
             patch.object(o, "fit", side_effect=AssertionError),\
             patch.object(o, "clocks", side_effect=AssertionError):
            self.assertTrue(r.check_fit(self.fit, self.model))
            for c, runs in zip(cases, choices):
                r.check(self.model, c, runs, .10)
        forged = list(choices[0]["value"])
        forged[0] = forged[0]._replace(enabled=False)
        with self.assertRaises(ValueError):
            r.check(self.model, cases[0], {"value":forged}, .10)
        table, q = deepcopy(self.model)
        q[next(iter(q))] = (10**9, 0.)
        with self.assertRaises(ValueError):
            r.check_fit(self.fit, (table, q))

    def test_malformed_labels_and_exact_price(self):
        for original in (20, 240, 495, 980):
            for sign in (-1, 1):
                x = o.Query(0, original, sign, 2, None)
                for y in (0, 1):
                    self.assertEqual(o.gain(x, y), r.price(x, y))
                with self.assertRaises(ValueError):
                    o.gain(x, True)

    def test_cluster_resampling_and_protection(self):
        self.assertTrue(e._bands({"one":[1., 2.]}, 1)["blocked"])
        b = e._bands({"one":[1.]*20, "two":[-1.]*20}, 2)
        self.assertEqual(b["lower"], {"one":1., "two":-1.})
        self.assertEqual(e._tail([3., -10., 1.]), 10.)
        result = e.experiment(self.fit, self.test[:4], self.test[4:10])
        self.assertEqual(result["release"], "BLOCKED")
        self.assertEqual(result["process_cost"], "BLOCKED")
        self.assertEqual(result["operations"]["first_stop"]["recoveries"], 0)


class EducationTests(TestCase):
    def test_empty_history_no_artificial_eligibility(self):
        head = dict(moments=dict(mean=[.5,.5], rho=[0,0], noise=[.15,.15],
                                 variance=[.1,.1]), coefficients=[[.5, 1.],[.5,1.]])
        a,b = (0,0,-1,0), (1,1,-1,0)
        target = [(a, 0), (a, 1), (a, 0)]
        blank = education.project([None]*3+[[], target], head, None)
        self.assertEqual(blank.inputs, ())
        self.assertEqual(blank.total, 3)
        prior = [(b, 1), (b, 1)]
        batch = education.project([None]*3+[prior, target], head, None)
        other = education.project([None]*3+[prior, [(k, 1-y) for k,y in target]], head, None)
        self.assertEqual(batch.inputs, other.inputs)
        self.assertTrue(all(x.lag is None for x in batch.inputs))
        self.assertEqual(len(set(e.source for e in batch.inputs)), 1)
        delayed = education.project([None]*3+[prior, target], head, 2)
        self.assertEqual(len(list(o.clocks(delayed))[-1].arrivals), 1)
