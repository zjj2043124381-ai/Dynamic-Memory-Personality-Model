"""R53 synthetic dynamics. Only generated days and fixed, illustrative logits."""
from collections import Counter
from io import StringIO
from random import Random
from statistics import fmean
from unittest import TestCase
from unittest.mock import patch

from dmpm import course_memory as m, signed_memory as r52
from research.round53 import cost, source


CLOCK = (21, 28, 35, 42)
MODEL = {'ridge': [i/50-.2 for i in range(25)], 'decay2': [-1., .1], 'decay7': [-1., .2]}


def cohort():
    rng = Random(42)
    return [[int(rng.random() < (i%10+1)*.028) for _ in range(49)] for i in range(48)]


def peers(ws, i):
    # Reference by re-enumeration. Never subtract from a shared frequency table.
    c = ws[i][-1]
    rest = [(b, int(k>0)) for j,(a,b,k) in enumerate(ws) if j != i and a+b]
    coarse = [y for b,y in rest if bool(b)==bool(c)]
    fine = [y for b,y in rest if min(3,b)==min(3,c)]
    prior = r52.clip((sum(coarse)+1)/(len(coarse)+2))
    return prior, r52.clip((sum(fine)+12*prior)/(len(fine)+12))


class Dynamics(TestCase):
    def test_midnight_rolls_into_next_prediction_only(self):
        rows = ['userId,moodleAction,course,dateTime']
        for c in 'ABCD':
            for i in range(10):
                rows.append(f'{c}{i},course_viewed,{c},86400')
            for day in range(21,49):
                rows.append(f'{c}late,course_viewed,{c},{(day+1)*86400}')
            # The end of day 27 and the beginning of day 28 are one second apart.
            for second in (29*86400-1, 29*86400, 43*86400):
                rows.append(f'{c}0,course_module_viewed,{c},{second}')
        blocks,_,_ = source.assemble(StringIO('\n'.join(rows)))
        for _,group in blocks:
            self.assertEqual(len(group),10)
            x,y = next(pair for pair in group if pair[0][27])
            self.assertEqual(y,[1,1,0,1])
            state = m.Forecaster({}, 'window')
            got = [state.predict([x[:n]])[0] for n in CLOCK]
            self.assertEqual(got, [1/3,1/3,2/3,2/3])
            expected = fmean((p-z)**2 for p,z in zip(got,y))
            self.assertEqual(cost.score([['C',[[x,y]]]],{},'window'),[expected])

    def test_no_changed_history_roster_or_clock(self):
        for arm in m.ARMS:
            state = m.Forecaster(MODEL,arm)
            xs = [[1]+[0]*20,[0]*20+[1]]
            for bad in ([], [[1]*22], [[0]*20+[2]], [[0]*28], [[0]*20]):
                with self.assertRaises(ValueError):
                    state.predict(bad)
            state.predict(xs)
            xs[0][0] = 0  # mutation of the caller's copy cannot revise the stored past
            more = [row+[1]*7 for row in xs]
            with self.assertRaises(ValueError):
                state.predict(more)
            more[0][0] = 1
            for bad in (more[:1],more[::-1], [r+[0] for r in more]):
                with self.assertRaises(ValueError):
                    state.predict(bad)
            for _ in range(3):
                state.predict(more)
                more = [r+[0]*7 for r in more]
            with self.assertRaises(ValueError):
                state.predict(more)

    def test_training_partitions_and_minimal_keys(self):
        rows = [[[1]+[0]*20,1], [[0]*21,0]]
        dev = [['cal',[[[1]*21,0]]],['fit',rows]]
        for arm in m.ARMS:
            with patch.object(r52,'logistic',return_value=[.5]) as train:
                out = m.fit(dev,arm)
            self.assertEqual(out,m.subset(dict.fromkeys(MODEL,[.5]),arm))
            for args,kw in train.call_args_list:
                self.assertEqual(args[0],rows)
                self.assertIn(args[1],out)
        for bad in ([], [['cal',rows]], [['A',rows]], [['fit',[[[0]*21,2]]]]):
            with self.assertRaises(ValueError):
                m.fit(bad,'peer')

    def test_rolled_r52_direct_and_independent_leave_one_out(self):
        full = cohort()
        states = {a:m.Forecaster(MODEL,a) for a in (*m.LEGACY,'base')}
        for n in CLOCK:
            xs = [x[:n] for x in full]
            window = [x[n-21:n] for x in full]
            ws = [r52.weeks(x) for x in window]
            pairs = [peers(ws,i) for i in range(len(ws))]
            self.assertEqual(list(m.local(ws)),pairs)
            expected = {a:r52.forecast(window,MODEL,a) for a in ('decay2','decay7','ridge')}
            expected['peer'] = [p for p,_ in pairs]
            expected['half'] = [p+.5*(r-p) for (p,_),r in zip(pairs,expected['ridge'])]
            rates = [sum(bool(v) for v in row)/3 for row in ws]
            expected['window'] = [r52.clip(v) for v in rates]
            expected['base'] = [p+.35*(r52.clip((u+r)/2)-p)
                                for (p,_),u,r in zip(pairs,rates,expected['decay7'])]
            for a,state in states.items():
                self.assertEqual(state.predict(xs),expected[a])
        self.assertEqual(list(m.local([(0,0,1),(1,1,1)])),[(2/3,9/13),(.5,.5)])

    def test_stratified_scarce_seats_and_ties(self):
        # Different recipients within each direction cell. Both movement and
        # coefficient signs must match. Neither variant can buy an extra seat.
        cells = [(g,s) for g in (.08,-.08) for s in (1,-1)]
        offers = [(g*k,s,.7,v) for k,v in ((1,1),(2,3),(4,2),(5,0)) for g,s in cells]
        for arm,start in [('persistent',4),('matched',0),('gap',8)]:
            chosen = m.allocate(offers,arm)
            self.assertEqual(chosen,set(range(start,start+4)))
            self.assertEqual(Counter((offers[i][0]>0,offers[i][1]) for i in chosen),
                             Counter((g>0,s) for g,s in cells))
        self.assertEqual(m.allocate(offers[:3],'persistent'),set())
        self.assertEqual(m.allocate([offers[0]]*8,'persistent'),{0,1})

    def test_proposal_price_margin_reliability_and_worst_label(self):
        for sign in (1,-1):
            b = .65 if sign>0 else .35
            cutoff = .02 + (.004**2+.000025)/.008
            for gap in (-.04,.04):
                self.assertEqual(m.proposal(b,gap,b+sign*cutoff)[2],0.)
                eta = b+sign*(cutoff+1e-6)
                s,q,score = m.proposal(b,gap,eta)
                self.assertEqual(s,sign)
                self.assertAlmostEqual(score,.008e-6*q)
                self.assertEqual(m.proposal(b,.039999,eta)[2],0.)
            self.assertEqual(m.proposal(.5,.2,.5+sign*.099)[2],0.)
            self.assertGreater(m.proposal(.5,.2,.5+sign*.10)[2],0.)
            for request in (.000999,.001,.002,.004,.05):
                for b in (.02,.5,.98):
                    d = m.step(b,sign*request)
                    self.assertEqual(d,0 if request<.001 else sign*min(request,.004))
                    for y in (0,1):
                        self.assertLess((b+d-y)**2-(b-y)**2+.000025*(d!=0),.008)
            with self.assertRaises(ValueError):
                m.step(.995 if sign>0 else .005, .004*sign)

    def test_momentum_reversal_and_saturation(self):
        # A contradictory observation sharply discounts the old weight.
        w,v = m.update(.04,.06,-.9,.20,'persistent')
        self.assertAlmostEqual(v,-.02)
        self.assertAlmostEqual(w,-.01)
        self.assertAlmostEqual(m.update(.04,.06,-.9,.20,'delta')[0],-.04)
        self.assertAlmostEqual(m.update(.04,.06,.9,.20,'persistent')[0],.1)
        self.assertEqual(m.update(.04,.06,-.9,.20,'frozen'),(.04,0.))
        self.assertEqual(m.update(.04,.06,-.9,.20,'reset'),(0.,0.))

    def test_closed_loop_replay_and_only_lagged_feedback(self):
        full = cohort()
        arms = {a:m.Forecaster(MODEL,a) for a in (*m.CORRECTIONS,'base')}
        previous, first = {},{}
        for t,n in enumerate(CLOCK):
            prefix = [x[:n] for x in full]
            outputs = {a:f.predict(prefix) for a,f in arms.items()}
            active = arms['persistent']
            if not t:
                self.assertTrue(active.selected)
                first = {a:set(f.selected) for a,f in arms.items()}
                self.assertNotEqual(first['persistent'],first['matched'])
                for a in set(m.CORRECTIONS)-{'matched','gap'}:
                    self.assertEqual(outputs[a],outputs['persistent'])
            else:
                self.assertEqual(outputs['reset'],outputs['base'])
            for a,f in arms.items():
                self.assertEqual(f.selected,first[a])
                for i,(b,p) in enumerate(zip(outputs['base'],outputs[a])):
                    if i not in f.selected:
                        self.assertEqual(p,b)
                    elif a in ('fixed_sign','fresh_sign'):
                        self.assertAlmostEqual(abs(p-b),.004)
            for i,b,d,eta,gap,w in active.trace:
                if t:
                    last,velocity,g,forecast = previous[i]
                    y = int(any(full[i][n-7:n]))
                    innovation = .5*g*max(-.5,min(.5,y-forecast))
                    velocity = .5*velocity+innovation
                    coef = (.25 if innovation*last<0 else .8)*last+velocity
                    coef = min(.10,max(-.10,coef))
                else:
                    coef = (.004 if eta>b else -.004)/gap
                    velocity = 0.
                self.assertAlmostEqual(w,coef)
                target = max(-.004,min(.004,coef*gap))
                self.assertAlmostEqual(d,target if abs(target)>=.001 else 0.)
                self.assertEqual(outputs['persistent'][i],b+d)
                previous[i] = coef,velocity,gap,b+d
            if t==1:
                self.assertEqual(outputs['persistent'],outputs['delta'])
            if t==2:
                self.assertNotEqual(outputs['persistent'],outputs['delta'])
