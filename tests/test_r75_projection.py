"""R75 transfer projection, preregistration and support checks."""
import unittest
from unittest.mock import patch

from research.round75 import source as s, reader, study, student


class CrossBank(unittest.TestCase):
    def test_families(self):
        for i in range(60, 193):
            self.assertEqual(s.role(f"SE{i}A"), s.role(f"SP{i}B"))
            self.assertEqual(s.role(f"ME{i}"), s.role(f"MLE{i}D"))
        with self.assertRaises(ValueError):
            s.role("missing")

    def test_crosswave_overlap(self):
        k = [0, 1, -1, 0]
        rows = [("A"+str(i),s.role("A"+str(i)),k,1) for i in range(87)]
        with self.assertRaises(ValueError):
            s.verify_map(rows, set(), {"2"}, 87)

    def test_locked_grid(self):
        self.assertEqual(set(s.PINS), set(study.SEEDS))
        self.assertEqual(study.SHORT, ("logit", "pooled", "logit_center"))
        self.assertEqual(student.ARMS[0], "known")
        self.assertEqual(len(student.ARMS), 11)
        self.assertEqual(len(set(study.SEEDS.values())), 3)

    def test_country_not_selected_by_score(self):
        with self.assertRaises(ValueError):
            study.aggregate({"FIN": {"joint":True}, "CHL":{"joint":True}})
        self.assertFalse(study.aggregate({x: {"joint": x != "CHL"} for x in s.PINS})["joint"])

    def test_toy_projection(self):
        import pandas as pd
        keys = [[0,0,-1,1],[1,1,-1,2]]
        fields = s.FIELDS+["old", "new"]
        table = pd.DataFrame([[42,10,6,1,0,2.,2,4],[42,11,5,1,1,1.,None,3],
                              [42,11,7,1,1,1.,2,9]], columns=fields)
        specs = (42,3,2,1,"e",None)
        items = [("old",0,keys[0],2), ("new",1,keys[1],4)]
        roster, rows = s.project(table, "AA", specs, items)
        self.assertEqual((len(roster), len(rows)), (3,2))
        self.assertEqual(rows[0][3:], [[[keys[0],1]],[[keys[1],1]]])
        self.assertEqual(rows[1][3:], [[],[[keys[1],0]]])
        with patch.object(reader,"column_map",return_value=items):
            self.assertEqual(reader.rebuild(table,None,"e","AA"), rows)
        table.loc[1, "IDCNTRY"] = 2
        with self.assertRaises(ValueError):
            s.project(table, "AA", specs, items)

    def test_no_country_guess(self):
        with self.assertRaises(ValueError):
            s.build(None, None, "not-a-country")
        with self.assertRaises(ValueError):
            s.mapping(None, "unrecognized")

    def test_equal_person_within_support(self):
        # All scoring code must cope with unequal lengths and cold users.
        from research.round66 import anonymous as m
        a, b = [0,0,-1,1], [1,2,-1,1]
        rows = [[i, str(i), "fit", [[a, i%2],[b, (i//2)%2]], [[a, i%2],[b, (i//2)%2]]]
                for i in range(32)]
        model = student.fit(dict(schema=m.SCHEMA,stage="dev",rows=rows))
        x = [1,100,-1,1]
        panel = [[1,"a","test",[],[[a,1],[x,1],[x,0]]],
                 [2,"b","test",[[a,0]],[[x,1]]]]
        part = study.strata(dict(rows=panel,counts={"forecasts":4}), model)
        self.assertEqual(part["panels"]["unseen"]["people"],2)
        self.assertEqual(part["panels"]["unseen"]["queries"],3)
        self.assertEqual(part["changed_vs_student"]["unseen"],0)
        self.assertEqual(part["panels"]["opposite_only"]["people"],1)
        for table in part["panels"].values():
            c = table["centering_gain"]
            self.assertAlmostEqual(c["query"]+c["history"],c["total"])
