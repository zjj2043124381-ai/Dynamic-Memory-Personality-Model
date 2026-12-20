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


if __name__ == "__main__":
    unittest.main()
