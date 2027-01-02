"""R63 release checks with no student records."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import unittest

from dmpm import transfer_memory as m
from research.round63 import decompose, evaluate as e, verify as v


HERE = v.HERE


def fixture():
    catalog = [[0,0,0,0],[1,1,2,0],[0,1,2,1]]
    seq = list(product(range(2),repeat=5))
    rows = [[i%10, str(i).zfill(4), split,
            [[1,y[0]],[2,y[1]]][:i%3], [[j%3,z] for j,z in enumerate(y)]]
            for i,y in enumerate(seq) for split in ["fit" if i<18 else "first" if i<24 else "recover"]]
    return dict(items=catalog,rows=rows)


class Estimation(unittest.TestCase):
    def test_joint_vs_separate_training(self):
        data = fixture()
        for frozen in (False,True):
            model = m.fit(data,frozen=frozen)
            for arm in (m.STATIC if frozen else m.ARMS):
                new = m.fit(data,arm,frozen=frozen)
                self.assertEqual(new,m.subset(model,arm))
                self.assertEqual(m.losses(data,new,arm),m.losses(data,model,arm))

    def test_first_pricing_and_capacity(self):
        p = .5
        model = {"first":{"1":[100,50,80]},"capacity":{}}
        key = m.room_key(p,1,12)
        for n,r,d in [(19,19,m.SMALL),(30,3,m.FIRST),(30,2,m.SMALL)]:
            model["capacity"] = {key:[n,r]}
            a,_,q,_ = m.action(model,p,1,12,0.,0.)
            self.assertAlmostEqual(a-p,d)
            self.assertEqual(q.sign,1)
            self.assertAlmostEqual(max((a-y)**2+m.FEE-(p-y)**2 for y in [0,1]),q.worst)

    def test_reserve_and_value_are_separate(self):
        q = m.Quote(-1,20,.0001,.3,.0004,.0005)
        self.assertEqual(m.admissible(q,.0008,.0029),"repair")
        self.assertEqual(m.admissible(q,.00101,.002),"safety")
        self.assertEqual(m.admissible(q,.0008,.00301),"safety")
        for revise in ({"support":19},{"gain":0},{"risk":.45001}):
            self.assertEqual(m.admissible(q._replace(**revise),.0003,0),"value")
        self.assertEqual(m.admissible(q,0.,0.),"no_debt")

    def test_replay_fee_can_hurt_both_outcomes(self):
        q = m.quote({"2":[80,76,77]},.99,m.SMALL,1)
        self.assertEqual(q.risk,1.)
        self.assertLess(q.gain,0.)

    def test_counterparts_different_people_same_school(self):
        rows = fixture()["rows"]+[[200,"only","test",[],[[0,1]]]]
        pairs = dict(e._counterparts(rows))
        self.assertEqual(set(pairs.values()),set(range(len(rows)-1)))
        for i,j in pairs.items():
            self.assertNotEqual(i,j)
            self.assertEqual(rows[i][0],rows[j][0])

    def test_seat_permutation_does_not_read_target(self):
        d = fixture()
        model = m.fit(d)
        items = m.indexed(d["items"])
        rows = d["rows"]
        chosen = m.roster(rows)
        left,right = e._doses(rows,items,model,chosen)
        self.assertEqual(Counter(left.values()),Counter(right.values()))
        for r in rows:
            r[4] = [[0,1-r[4][0][1]]]
        self.assertEqual((left,right),e._doses(rows,items,model,chosen))

    def test_faulty_panel_rejected(self):
        d = fixture()
        with self.assertRaises(ValueError):
            e._validate(d,{"frozen":False},False)
        for row in d["rows"]:
            row[2] = "test"
        with self.assertRaises(ValueError):
            e._validate(d,{"frozen":True},False)
        d["rows"][0][1] = d["rows"][1][1]
        with self.assertRaises(ValueError):
            e._validate(d,{"frozen":False},False)

    def test_offline_metrics(self):
        d = fixture()
        models = {k:m.fit(d,frozen=k=="wave") for k in v.FITS}
        for row in d["rows"]:
            row[2] = "test"
        passes = {"seq":dict.fromkeys(m.ARMS[1:],True),"wave":dict.fromkeys(m.STATIC[1:],True)}
        report,scores = e.results(d,models,passes)
        self.assertFalse(report["joint"])
        self.assertEqual(report["release"],"BLOCKED")
        self.assertEqual(report["seq"]["primary"]["counts"]["reached"],8)
        self.assertEqual(set(scores["wave"]),set(m.STATIC))

    def test_historical_decision_cannot_turn_green(self):
        x = json.loads((HERE/"results.json").read_bytes())
        self.assertFalse(x["joint"])
        self.assertFalse(any(x["seq"]["final_gates"].values()))
        self.assertFalse(any(g["joint"] for g in x["wave"]["gates"].values()))
        self.assertEqual(x["seq"]["primary"]["people"],4646)
        self.assertEqual(x["seq"]["primary"]["counts"]["forecasts"],91165)
        self.assertEqual(x["seq"]["diagnostics"]["crossed"],34)
        self.assertFalse(x["seq"]["protection"]["protection"])
        self.assertEqual((x["status"],x["release"]),("PARTIAL","BLOCKED"))

    def test_transparency_of_the_two_bills(self):
        n = 0
        for key in v.BILLS:
            x = json.loads((HERE/(key+".json")).read_bytes())
            self.assertEqual(x["lock"],v.cost.REG)
            for phase in ("serve","full"):
                for arm in x[phase]["arms"].values():
                    self.assertEqual(len(arm["runs"]),3)
                    n += len(arm["runs"])
        self.assertEqual(n,78)
        with self.assertRaises(ValueError):
            v.compare("results",{"release":"unlocked"})

    def test_tail_membership_preserves_ties(self):
        gaps = [3.,2.,2.]+[0.]*27
        a = decompose.members(gaps)
        self.assertAlmostEqual(sum(a),1)
        self.assertAlmostEqual(a[0],2/3)
        self.assertAlmostEqual(a[1],1/6)
        self.assertEqual(a[1],a[2])
        self.assertEqual(sum(a[3:]),0)
        with self.assertRaises(ValueError):
            decompose.members([])

    def test_moving_the_worst_people_is_not_a_fixed_cohort(self):
        traces = [(1.,0.,0.,1),(0.,2.,0.,1)]+[(0.,0.,0.,0)]*18
        x = decompose._parts(traces)
        self.assertEqual(x["within_initial"],-1.)
        self.assertEqual(x["tail_change"],1.)
        self.assertEqual(x["sorting_cost"],2.)
        self.assertAlmostEqual(x["within_final"]+x["composition"],x["tail_change"])

    def test_raw_and_paid_repair_signs_can_differ(self):
        x = decompose._parts([(1.e-5,2.e-5,3.e-5,1)]*4)
        self.assertGreater(x["increment"]["gap"],0.)
        self.assertLess(x["raw_increment"],0.)
        self.assertAlmostEqual(x["break_even_fee"],2.e-5)
