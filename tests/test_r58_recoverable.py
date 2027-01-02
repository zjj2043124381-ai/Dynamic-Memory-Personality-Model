import unittest
from json import loads
from itertools import product

from dmpm import recoverable as m
from research.round58 import cost, source


def sample():
    return loads((cost.HERE/"lock.json").read_bytes())["models"]["1"]


def observed(events, arm="adaptive"):
    model = sample()
    return list(m.corrections(events, model, arm, {}, m.compile_menu(model["table"])))


class Recovery(unittest.TestCase):
    def test_no_future_label_in_action(self):
        seq = [(i%2,int(i%5<2)) for i in range(18)]
        for arm in ("adaptive", "hold", "full_only", "eager"):
            baseline = observed(seq,arm)
            for i in range(1,len(seq)):
                alt = seq[:i]+[(seq[i][0],1-seq[i][1])]
                x,y = baseline[i-1],observed(alt,arm)[-1]
                self.assertEqual((x.p,x.gains,x.fee,x.signed,x.reserve,x.reason),
                                 (y.p,y.gains,y.fee,y.signed,y.reserve,y.reason))

    def test_window_and_fast_paths(self):
        seq = [(i%2,int(i in (1,2,5))) for i in range(10)]
        model = sample()
        for arm in m.ARMS[1:]:
            sub = m.subset(model,arm)
            ps = list(m.static(seq,sub,arm,{}))
            self.assertEqual(m.losses([[0,seq]],sub,arm),
                             [m.fmean((p-y)**2 for p,(_,y) in zip(ps,seq[1:],strict=True))])

    def test_weak_entry_has_no_probe(self):
        seq = [(0,x) for x in (0,1,0,0)]
        model = sample()
        self.assertLess(abs(list(m.history(seq,model["prior"],{}))[-1][2]), .1)
        self.assertEqual(observed(seq)[-1].fee,0)
        self.assertEqual(observed(seq,"eager")[-1].fee,m.PROBE)

    def test_endpoints_and_residual_budget(self):
        for sign,p,dose in product((-1,1),(.01,.5,.99),m.DOSES):
            exact = max((p+sign*dose-y)**2-(p-y)**2 for y in (0,1))
            self.assertAlmostEqual(exact+m.MOVE,m.worst(p,sign,dose,m.MOVE))
        self.assertEqual(m.afford(.005,.5,1,m.PROBE),1)
        self.assertEqual(m.afford(.005,.5,1,m.PROBE,full_only=True),None)
        self.assertEqual(m.afford(.007,.5,-1,m.PROBE),2)
        self.assertIsNone(m.afford(.008,.5,-1,m.PROBE))

    def test_posterior_monotone(self):
        prior = sample()["prior"]
        for i in (1,3,8,38):
            v = [m.posterior(prior,i,j,0) for j in range(i+1)]
            self.assertEqual(v,sorted(v))

    def test_identical_first_action(self):
        for outcomes in product((0,1),repeat=5):
            seq = [(0,y) for y in outcomes]
            first = [observed(seq,arm)[2] for arm in m.BRANCHES]
            self.assertEqual(len({(x.p,x.fee,x.balance,x.reserve) for x in first}),1)
            self.assertEqual(observed(seq,"exit")[3].fee,0)

    def test_selection(self):
        def row(i,t,d,g,made):
            return dict(athlete_id=str(i),team_id=str(t),game_id=str(g),game_date=str(d),
                        minutes="2.0",did_not_play="false",home_away="home",
                        three_point_field_goals_made=str(made))
        school = next(t for t in range(99) if source.bucket(t)>2)
        rows = [row(1,school,d,d,0) for d in range(15)]
        rows += [row(2,school,d,d,1) for d in (4,7)]
        rows += [row(3,school,1,5,1),row(3,school,1,3,0),row(3,school,2,6,1)]
        rows.append(row(2,school+1,9,11,0))
        result, stats = source.select(rows,{1},False)
        self.assertEqual(result,[[0,[[1,0],[1,1]]]])
        self.assertEqual(stats["short"],1)

    def test_signed_reserve_cold_and_risk(self):
        model = sample()
        menu = m.compile_menu(model["table"])
        count = 0
        for bits in product((0,1),repeat=9):
            seq = [(i%2,y) for i,y in enumerate(bits)]
            prev = 0.
            for j,z in enumerate(m.corrections(seq,model,"adaptive",{},menu)):
                if j<2:
                    self.assertEqual((z.signed,z.fee),(0.,0.))
                cap = prev+max((z.p-y)**2-(z.base-y)**2 for y in (0,1))+z.fee
                self.assertAlmostEqual(z.reserve,cap)
                self.assertLessEqual(cap,m.LIMIT+m.EPS)
                self.assertLessEqual(z.balance,cap+m.EPS)
                prev = z.balance
                count += bool(z.signed)
        self.assertGreater(count,0)
