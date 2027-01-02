import unittest

from research.round75.release import hide, publish


class TableRelease(unittest.TestCase):
    def test_suppression_and_secondary_cell(self):
        data = dict(status="PARTIAL", release="BLOCKED",
                    panels={"x": dict(joint=False, short_pass=False, subgroups={
                        "short": dict(n=7, y=1), "longer": dict(n=300, y=0), "cold": {"n": 0}})})
        redacted = publish(data)
        table = redacted["panels"]["x"]["subgroups"]
        self.assertEqual(table["short"], dict(n=7, suppressed=True))
        self.assertNotIn("y", table["longer"])
        self.assertEqual(table["cold"], {"n": 0})
        self.assertFalse(redacted["panels"]["x"]["short_pass"])
        self.assertEqual(data["panels"]["x"]["subgroups"]["short"]["y"], 1)
        self.assertEqual(publish(redacted), redacted)

    def test_key_support_and_floor(self):
        cells = dict(a=dict(people=1, queries=7, val=1), b=dict(people=10, val=1))
        hide(cells, ["b"], "people")
        self.assertIn("val", cells["b"])
        hide(cells, ["a", "b"], "people")
        self.assertEqual(cells["a"], dict(people=1, queries=7, suppressed=True))
        self.assertNotIn("val", cells["b"])
        with self.assertRaises(ValueError):
            hide({"a": dict(n=-1)}, ["a"], "n")
        with self.assertRaises(ValueError):
            publish(dict(status="PASS", release="BLOCKED", panels={}))
