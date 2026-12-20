"""Small invented item exchanges. No public dialogue text or personal data."""

import copy
import json
import unittest
from unittest.mock import patch

try:
    import numpy as np
    from scipy.special import expit
except ModuleNotFoundError:
    np = None
else:
    from dmpm import market as m


def chat(title="item", response="accept", price=75, who=0):
    item = {"Title": title, "Price": 100, "Category": "misc"}
    kbs = [{"item": dict(item), "personal": {"Role": role, "Target": 17}}
           for role in ("buyer", "seller")]
    return {"scenario": {"kbs": kbs}, "events": [
        {"action": "message", "agent": 1, "data": "No"},
        {"action": "message", "agent": 0, "data": "okay 75?"},
        {"action": "message", "agent": 1, "data": "Yes"},
        {"action": "offer", "agent": who, "data": {"price": price}},
        {"action": response, "agent": 1-who, "data": None}]}


def dataset():
    return [m.extract([chat(f"{j} thing {i}", response=act, who=i % 2, price=70+2*i)
                       for i in range(12) for act in ("accept", "reject")])
            for j in range(3)]


def campsite():
    return [(i*2, i*2+1, i % 2, [1, 2, 1], [2, 1, 2], [3, 4, 5], [5, 4, 3],
             [(0, 3, 1), (1, 2, 2 if i % 2 else 4)]) for i in range(90)]


@unittest.skipIf(np is None, "requires numpy and scipy")
class MarketTests(unittest.TestCase):
    def test_sale_and_purchase(self):
        key, sale = m.extract_one(chat())
        self.assertNotIn("item", key)
        self.assertEqual(sale[:3], (1, .75, "accept"))
        self.assertEqual(m.features((key, *sale))["base"], [1, 1, -.25])
        key, purchase = m.extract_one(chat(who=1))
        self.assertEqual(m.features((key, *purchase))["base"], [1, 0, .25])
        key, extreme = m.extract_one(chat(price=1e60))
        self.assertEqual(m.features((key, *extreme))["base"], [1, 1, 1])

    def test_response_does_not_enter_features(self):
        a, b = chat(), chat(response="reject")
        b["events"].extend(copy.deepcopy(a["events"]))
        b["scenario"]["kbs"][0]["personal"]["Target"] = 1e10
        b["outcome"] = "unknown"
        x, y = m.extract([a, b])["records"]
        self.assertNotEqual(x[3], y[3])
        self.assertEqual(m.features(x), m.features(y))
        self.assertEqual(m.features(x)["last"][-1], 1)
        self.assertEqual(m.features(x)["trim_two"][-1], -1)

    def test_first_followup_only(self):
        a = chat()
        a["events"].insert(-1, {"action": "message", "agent": 1, "data": "OK"})
        self.assertEqual(m.extract_one(a)[1], "other_followup")
        a = chat()
        a["events"][-1]["agent"] = 0
        self.assertEqual(m.extract_one(a)[1], "same_agent")
        a["events"].pop()
        self.assertEqual(m.extract_one(a)[1], "missing_reply")
        a["events"].pop()
        self.assertEqual(m.extract_one(a)[1], "no_offer")
        for price in (None, float("inf"), -1):
            self.assertTrue(m.extract_one(chat(price=price))[1].startswith("price_"))

    def test_block_all_later_items_even_without_valid_choices(self):
        skipped = chat("EXTRA   Item ")
        skipped["events"] = []
        split = [m.extract([chat("old"), chat("extra item"), chat("same")]),
                 m.extract([chat("dev"), chat("sAMe")]), m.extract([chat("same"), skipped])]
        result, n = m.isolate(split)
        self.assertEqual([len(z) for z in result], [1, 1, 1])
        self.assertEqual(n["train"]["overlap"], 2)
        self.assertEqual(n["validation"]["overlap"], 1)
        self.assertEqual(len(set(r[0][0] for r in result)), 3)

    def test_extreme_sensitivity(self):
        data = dataset()
        data[1] = m.extract([chat("a", price=0), chat("b", price=1000), chat("c")])
        self.assertEqual(m.isolate(data)[1]["validation"]["invalid"], 2)
        cleaned, counts = m.isolate(data, True)
        self.assertEqual(counts["validation"]["kept"], 1)
        self.assertEqual(cleaned[1][0][2], .75)

    def test_clocks_and_polarity(self):
        # The seller spoke twice. Additional buyer turns leave the seller's clock unchanged.
        a, b = chat(), chat()
        b["events"][1:1] = [copy.deepcopy(b["events"][1])]*5
        for ex in (a, b):
            key, rec = m.extract_one(ex)
            row = m.features((key, *rec))
            w = (.5+2**(-1/6))/2
            self.assertAlmostEqual(row["neutral"][-1], (1-w)/(1+w))
            self.assertEqual(row["mean"][-1], 0.)
            self.assertEqual(len(row["all"]), 23)
        np.testing.assert_equal(m.profile([], 0, "neutral"), 0)
        self.assertEqual(m.profile([(0, 1, 1), (0, 1, 0)], 0, "last")[0], 0)

    def test_draw_preserves_clusters(self):
        group = np.array([0, 1, 2, 0, 1, 1])
        rng = np.random.default_rng(55)
        for _ in range(20):
            draw = m.cluster_draw(group, rng)
            counts = np.bincount(draw, minlength=len(group))
            self.assertEqual(counts[0], counts[3])
            self.assertEqual(counts[1], counts[4])
            self.assertEqual(counts[1], counts[5])

    def test_balanced_mirrors(self):
        data = dataset()
        summary = m.study(data, 3)
        json.dumps(summary, allow_nan=False)
        for name in ("test", "validation"):
            report = summary["primary"][name]
            self.assertAlmostEqual(report["loss"]["neutral"], np.log(2))
            self.assertAlmostEqual(report["brier"]["all"], .25)
            self.assertAlmostEqual(report["gain"], 0.)
            np.testing.assert_allclose(report["intervals"]["all"], 0., atol=1e-12)
        pairs = m.diagnostics(m.isolate(data)[0], 2)
        self.assertAlmostEqual(pairs["ablation"]["test"]["all_last"], np.log(2))

    def test_bad_inputs(self):
        with patch("pathlib.Path.read_bytes", return_value=b"[]"):
            with self.assertRaisesRegex(ValueError, "original train"):
                m.release(["a", "b", "c"])
        with self.assertRaises(ValueError):
            m.release(["a"])
        with self.assertRaises(ValueError):
            m.isolate([])
        for k in (-1, 1, True, .4):
            with self.assertRaises(ValueError):
                m.study([], k)

    def test_transfer_uses_training_only(self):
        parts = m.isolate(dataset())[0]
        ca = campsite()
        one = m.transfer(ca, parts)
        other = copy.deepcopy(parts)
        other[1].clear()
        self.assertEqual(one.pop("validation")["strata"]["both"]["n"], 24)
        self.assertEqual(one, m.transfer(ca, other))
        other[2] = [(key, flag, price, "accept" if flag else "reject", seq)
                    for key, flag, price, act, seq in parts[2]]
        changed = m.transfer(ca, other)
        other[2] = [(key, flag, price, "reject" if flag else "accept", seq)
                    for key, flag, price, act, seq in parts[2]]
        mirror = m.transfer(ca, other)
        for name in ("neutral", "polarity", "last"):
            self.assertEqual(one[name]["to_casino"], changed[name]["to_casino"])
            if name == "last":
                # All speakers finish with agreement in the paired examples.
                np.testing.assert_allclose(changed[name]["to_market"]["losses"], np.log(2))
            else:
                self.assertNotEqual(one[name]["to_market"], changed[name]["to_market"])
            for key in ("losses", "brier"):
                a, b, c = [np.asarray(d[name]["to_market"][key]) for d in (one, changed, mirror)]
                np.testing.assert_allclose(a, (b+c)/2, rtol=1e-11)
        self.assertEqual(one["neutral"]["to_market"]["n"], 24)
        self.assertEqual(one["neutral"]["to_casino"]["n"], 90)

    def test_swapping_transferred_coefficients(self):
        parts = m.isolate(dataset())[0]
        ca = campsite()
        # Otherwise the mirrored buyer/seller pairs can have identical mean losses.
        parts[2] = [(key, flag, price, "accept" if flag else "reject", seq)
                    for key, flag, price, act, seq in parts[2]]
        for name in ("neutral", "polarity"):
            a, b, who, item = m.domains(ca, parts, name)
            w, u = np.ones(len(who)), np.ones(len(item))
            scores = m.bridge(a, b, w, u)
            x, h, y, cuts = b
            rev = h[:, np.r_[np.arange(h.shape[1]//2, h.shape[1]), :h.shape[1]//2]]
            swapped = m.bridge(a, (x, rev, y, cuts), w, u)
            np.testing.assert_allclose(scores["losses"], np.array(swapped["losses"])[[0, 2, 1, 3]])
            self.assertGreater(abs(scores["gains"][1]), 1e-4)

    def test_order_mapping(self):
        rows = [(seq,) for seq in [[], [(0, 3, 1)], [(0, 3, 2), (1, 2, 4)], [(1, 1, 2)]]]
        order = m.speaker_order(rows)
        np.testing.assert_equal(order, [[-1, 0, 0], [0, 1, 0], [1, 1, 1], [1, 0, 1]])
        h = m.language(rows, "polarity")
        data = np.ones((4, 1)), h, None, None
        base, r, _, _ = m.align(data, order, "recency")
        np.testing.assert_equal(r, [[0, 0], [0, 0], [-1, 1], [1, 0]])
        np.testing.assert_equal(base[:, 1:3], [[0, 1], [0, 0], [1, 0], [1, 0]])
        _, v, _, _ = m.align(data, order, "symmetric")
        np.testing.assert_equal(v[:, 0], v[:, 1])
        np.testing.assert_equal(v[:, 0], np.mean(h, axis=1))
        with self.assertRaises(ValueError):
            m.align(data, order, "any")

    def test_role_strata_and_reweight(self):
        parts = m.isolate(dataset())[0]
        output = m.transfer(campsite(), parts, 3)
        self.assertEqual(output, m.transfer(campsite(), parts, 3))
        json.dumps(output, allow_nan=False)
        for domain in ("to_market", "to_casino"):
            role, summary = output["roles"][domain], output["neutral"][domain]
            self.assertEqual(summary["draws"], 3)
            self.assertEqual(len(role["order_check"]["span"]), 4)
            self.assertEqual(len(summary["span"]), 3)
            self.assertEqual(role["strata"]["both"]["n"], summary["n"])
            self.assertAlmostEqual(role["symmetric"][1], role["symmetric"][2])
            np.testing.assert_allclose(role["strata"]["both"]["losses"], summary["losses"])
        for bad in (-1, 1, 2.5, True):
            with self.assertRaises(ValueError):
                m.transfer(campsite(), parts, bad)

    def test_conditional_scoring_and_silence(self):
        split = m.isolate(dataset())[0]
        rows = []
        for i, (key, role, price, act, seq) in enumerate(split[2]):
            rows.append((key, role, price, act, ([], seq[:1], seq)[i % 3]))
        split[2] = rows
        z = m.transfer(campsite(), split)["roles"]["to_market"]
        groups = z["strata"]
        for key in ("both", "one", "silent"):
            self.assertEqual(groups[key]["n"], 8)
        for keys in (("both", "one", "silent"), ("proposer", "responder", "silent")):
            subtotal = sum(groups[k]["n"]*np.asarray(groups[k]["losses"]) for k in keys)
            np.testing.assert_allclose(subtotal/len(rows), z["unadjusted"])
        # Empty rows make zero contribution to the frozen component under any role mapping.
        np.testing.assert_equal(m.language([rows[0]]), np.zeros((1, 20)))
        for mode in ("role", "recency", "symmetric"):
            self.assertAlmostEqual(z[mode][0], np.log(2))
        np.testing.assert_allclose(z["by_last"]["silent"]["losses"][0], np.log(2))

    def test_transfer_rejects_overlap(self):
        parts = m.isolate(dataset())[0]
        ca, ma, who, item = m.domains(campsite(), parts, "neutral")
        tr, te = ma[-1][0]
        for cuts in ([(tr, te), (tr, te)], [(tr, tr)]):
            with self.assertRaisesRegex(ValueError, "test reuse"):
                m.bridge(ca, (*ma[:-1], cuts), np.ones(len(who)), np.ones(len(item)))
        parts[0].append(parts[2][0])
        with self.assertRaisesRegex(ValueError, "listing"):
            m.domains(campsite(), parts, "neutral")


if __name__ == "__main__":
    unittest.main()
