from unittest import TestCase
from copy import deepcopy
from research.round83 import study, model, replay


def records(fold, start):
    return [[s, str((s,i)), fold, float(i*(s % 3-1)+i*.2+s%4), int((s+i)%4 < 2)]
            for s in range(start,start+8) for i in range(1 if s==start else 7)]


class Independent(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = records("fit",1)+records("cal",9)
        cls.test = records("test",17)
        cls.table = model.fit(cls.dev)
        cls.scores = {k:model.losses(cls.test,h,k) for k,h in cls.table.items()}

    def test_scalar_replay_and_caps(self):
        audit = study.diagnostic(self.test,self.table,self.scores)
        self.assertEqual(audit["replay"]["comparisons"], len(self.test)*12)
        d = audit["decisions"]["dual"]
        self.assertEqual(d["prospective"]["logit"],0)
        self.assertEqual(d["prospective"]["joint"],audit["infeasible"])
        self.assertEqual(d["harmed"]+d["helped"]+d["neutral"],len(self.test))

    def test_wrong_person(self):
        a = deepcopy(self.scores)
        a["prior"][1] += .001
        with self.assertRaises(ValueError):
            study.diagnostic(self.test,self.table,a)

    def test_double_corruption(self):
        h = deepcopy(self.table)
        h["joint"]["joint"][1] += .05
        a = {k:model.losses(self.test,t,k) for k,t in h.items()}
        with self.assertRaises(ValueError):
            study.diagnostic(self.test,h,a)

    def test_invalid_aggregate(self):
        with self.assertRaises(ValueError):
            study.combine({"tutorial":{"joint":False}})

    def test_caps_not_derived_from_outcomes(self):
        f = [r[:4] for r in self.test]
        y = list(replay.reconstruct(f,self.table))
        pred = {k:[a[k] for a,_ in y] for k in model.ARMS}
        lim = [a for _,a in y]
        lim[0] += .005
        self.assertRaises(ValueError,replay.compare,f,self.table,pred,lim)
