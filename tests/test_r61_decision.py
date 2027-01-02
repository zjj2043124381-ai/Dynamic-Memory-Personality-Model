"""R61 synthetic, prequential permission paths with no external data or fitted files."""
import math
import unittest

from dmpm import permission_memory as m
from research.round61 import evaluate


def context(n, sign=1, subject="M"):
    return m.Context(subject, n, sign, 0., 0., 0., 0., 0, 0., 0, False)


def sample(tag, key, values, school=1, fold="fit"):
    return [tag, school, key, fold, values, ["a", "a"]+["b"]*(len(values)-2)]


def constant(p=.5):
    """Subject-specific intercepts and no history effect, to isolate permission."""
    sizes = {"M": 10, "R": 11, "J": 1}
    model = dict(first={}, recover={}, scale={})
    for tag, n in sizes.items():
        model["scale"][tag] = [[.5, .5]]*(n+1)
        for head in m.HEADS:
            width = len(m.features(context(1, subject=tag), head))
            model.setdefault(head, {})[tag] = [math.log(p/(1-p))]*n + [0.]*(width-n)
    return model


def try_recovery(p=.5, sign=1, bias=.10, n=5, spent=(0., 0.)):
    cell = f"M|{int(4*p)}|{sign}"
    model = {"recover": {cell: [bias, n]}}
    return m.decide(context(3, sign), p, model, True, spent, "adaptive")


class PermissionTests(unittest.TestCase):
    def test_first_action_can_trade_expected_gain_for_lower_risk(self):
        # At p=.2 and estimated truth .203, up/down gains are -24.24/-38.64
        # micro. Applying the risk penalty yields -64.09/-48.79, so go down.
        a = m.decide(context(1), .2, {"first": {"M|0|0": [.003, 9]}},
                     True, (0., 0.), "adaptive")
        self.assertEqual(a.why, "first")
        self.assertAlmostEqual(a.p, .1988)
        self.assertAlmostEqual(a.gain, -.00003864)
        self.assertAlmostEqual(a.risk, .203)
        self.assertAlmostEqual(a.gain-.00005*a.risk, -.00004879)

    def test_shadow_eligibility_and_count_are_per_opportunity(self):
        # Constant .6. Eligible only at forecasts 3 and 7, since the preceding
        # credits at positions 5 and 9 are zero. All targets but #3 are 0.
        model = constant(.6)
        r = sample("M", "a", [0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0])
        cells = m.calibrate([r], model, "recover")
        self.assertEqual(set(cells), {"M|2|1"})
        self.assertEqual(cells["M|2|1"][1], 2)
        self.assertAlmostEqual(cells["M|2|1"][0], (1-2*.6)/17)
        r[4][3] = 0
        after = m.calibrate([r], model, "recover")["M|2|1"]
        self.assertEqual(after[1], 2)
        self.assertAlmostEqual(after[0], -1.2/17)
        # Support can reach five with two pupils, not five independent pupils.
        duplicate = sample("M", "b", [1]*11)
        self.assertEqual(m.calibrate([r, duplicate], model, "recover")["M|2|1"][1], 6)

    def test_independent_training_and_shadow_calibration(self):
        # Complementary fit histories produce balanced labels. Only the
        # corresponding calibration school can alter either table.
        rows = [sample(k, k+str(i), [i]*n, i+1)
                for k, n in (("M", 11), ("R", 12), ("J", 2)) for i in (0, 1)]

        def train(first, later):
            early = sample("M", "a", [1, first]+[1]*9, 3, "first")
            late = sample("M", "b", [1, 1, 1, later]+[1]*7, 4, "recover")
            return m.fit(rows+[early, late], "adaptive")

        a, b, c = train(0, 0), train(1, 0), train(0, 1)
        self.assertEqual(a["base"], b["base"])
        self.assertEqual(a["base"], c["base"])
        self.assertEqual(a["scale"], c["scale"])
        self.assertEqual(a["first"], c["first"])
        self.assertEqual(a["recover"], b["recover"])
        self.assertNotEqual(a["first"], b["first"])
        self.assertNotEqual(a["recover"], c["recover"])
        with self.assertRaises(ValueError):
            m.fit(rows+[sample("J", "x", [0, 1], 5, "test")])

    def test_both_signs_at_exact_risk_and_support_boundaries(self):
        for sign in (-1, 1):
            self.assertEqual(try_recovery(sign=sign, bias=sign*.05, n=4).why, "support")
            self.assertEqual(try_recovery(sign=sign, bias=sign*.049999).why, "risk")
            a = try_recovery(sign=sign, bias=sign*.05)
            self.assertEqual(a.why, "recover")
            self.assertAlmostEqual(a.risk, .45)
            self.assertAlmostEqual(a.p, .5+sign*.00045)
            self.assertAlmostEqual(a.gain, .0000147975)
        self.assertEqual(m.opportunities(context(3, 1), .4999), 0)
        self.assertEqual(m.opportunities(context(3, -1), .5001), 0)

    def test_net_threshold_and_fee_can_overrule_direction(self):
        # Gain = 2*mg*abs(bias) - mg**2 - fee with correct directional bias.
        margin = (.00045**2+.000030)/(.0009)
        for sign, p in ((1, .6), (-1, .4)):
            self.assertEqual(try_recovery(p, sign, sign*margin).why, "value")
            self.assertEqual(try_recovery(p, sign, sign*(margin+1e-7)).why, "recover")
        a = try_recovery(.99, 1, .10)
        self.assertEqual(a.why, "value")
        self.assertEqual(a.risk, 1.)
        self.assertAlmostEqual(a.gain, -.0000212025)

    def test_lag_not_current_response_opens_a_one_step_permission(self):
        model = constant(.6)
        model["recover"] = {"M|2|1": [.1, 5]}

        def path(values, selected=True, arm="adaptive"):
            r = sample("M", "x", values)
            cs = m.contexts(r, model, m.index([r], model["scale"]))
            return list(m.walk(cs, m.labels(r, model["scale"]), model, selected, arm))

        reference = path([1]*11)
        moves = [n for n, (p, a, _, _) in enumerate(reference, 1) if a.p != p]
        self.assertEqual(moves, [1, 3, 5, 7, 9])
        # Changing the label of forecast 3 cannot change forecast 3 itself.
        changed = path([1, 1, 1]+[0]*8)
        self.assertEqual([z[1] for z in reference[:3]], [z[1] for z in changed[:3]])
        self.assertEqual(changed[4][1].why, "off")
        self.assertEqual(path([1, 1, 0]+[1]*8)[2][1].why, "off")
        for p, a, _, fee in path([1]*11, False):
            self.assertEqual((a.p, a.why, fee), (p, "outside", 0.))
        stop = path([1]*11, arm="first_stop")
        self.assertEqual(stop[0], reference[0])
        self.assertTrue(all(p == a.p and f == 0 for p, a, _, f in stop[1:]))

    def test_both_accounts_and_nonbinding_single_step_limit(self):
        # Even p=1 in the positive-direction worst-case formula stays below .0011.
        self.assertLess(2*.00045+.00045**2+.00003, .0011)
        for k in (0, 1):
            for offset, why in ((-1e-8, "recover"), (1e-8, "cap")):
                spent = [0., 0.]
                spent[k] = .0035-.0004802025+offset
                self.assertEqual(try_recovery(spent=spent).why, why)

    def test_recovery_harms_even_with_modeled_zero_risk(self):
        model = constant(.95)
        model["recover"] = {"M|3|1": [.10, 5]}
        row = sample("M", "x", [1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        cs = list(m.contexts(row, model, m.index([row], model["scale"])))
        ys = m.labels(row, model["scale"])
        path = list(m.walk(cs, ys, model, True))
        stop = list(m.walk(cs, ys, model, True, "first_stop"))
        extra = [(a.p-y)**2+fee-(p-y)**2 for p, a, y, fee in path[1:]]
        self.assertAlmostEqual(sum(extra), 3*.0008852025)
        self.assertEqual(path[8][1].why, "cap")
        self.assertTrue(all(path[n][1].risk == 0 for n in (2, 4, 6)))
        refs = {k: [.95]*len(cs) for k in ("base", "logit", "window")}
        refs["base"] = [p for p, _, _, _ in path]
        self.assertEqual(evaluate.audit(path, stop, refs, True)["recover"], 3)
        # An additional adverse reservation would exceed both accounts.
        bad = path.copy()
        bad[8] = bad[2]
        with self.assertRaises(ValueError):
            evaluate.audit(bad, stop, refs, True)

    def test_favorable_updates_do_not_refill_used_capacity(self):
        model = constant(.82)
        model["recover"] = {"M|3|1": [.10, 5]}
        # First and seventh forecasts lose; third and fifth help. The ninth
        # could pass a signed-only test but must fail the positive ledger.
        row = sample("M", "x", [1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1])
        path = list(m.walk(m.contexts(row, model, m.index([row], model["scale"])),
                           m.labels(row, model["scale"]), model, True))
        costs = [(a.p-y)**2+fee-(p-y)**2 for p, a, y, fee in path[:8]]
        self.assertEqual([path[i][1].why for i in (0, 2, 4, 6, 8)],
                         ["first", "recover", "recover", "recover", "cap"])
        self.assertAlmostEqual(sum(max(0., d) for d in costs)+.0007682025, .003535845)
        self.assertLess(sum(costs)+.0007682025, .0035)
        self.assertEqual(path[8][3], 0.)

    def test_jsp_observes_one_target_and_cannot_claim_protection(self):
        model = constant()
        rows = [sample("J", str(i), [.5, i/8], 2+i%2) for i in range(8)]
        self.assertEqual(m.labels(rows[4], model["scale"]), [1])
        self.assertEqual(m.labels(rows[3], model["scale"]), [0])
        result, risks, _ = evaluate.results(rows, model, dict.fromkeys(m.ARMS[1:], True))
        p = result["panels"]["jsp"]
        self.assertEqual(p["counts"]["forecasts"], 8)
        self.assertEqual(p["counts"]["reached"], 2)
        self.assertEqual(p["arms"]["adaptive"]["charged"], p["arms"]["first_stop"]["charged"])
        self.assertEqual(p["individual"]["first_stop"]["maximum_increment"], 0.)
        self.assertFalse(p["protection"])
        self.assertFalse(risks["jsp"]["protection"])
        self.assertFalse(any(g["joint"] for g in p["gates"].values()))
