"""R52 decision checks with synthetic prefixes only."""
from collections import Counter
from importlib.util import find_spec
from itertools import product
from math import fsum
from unittest import TestCase, skipUnless

from dmpm import signed_memory as sm


def prefix(a, b, c):
    return sum(([1]*v+[0]*(7-v) for v in (a,b,c)), [])


def fixture():
    old, recent = prefix(3,0,0), prefix(0,0,3)
    both, mid = prefix(2,1,3), prefix(0,1,1)
    return [('fit', [(old,1), (recent,0), (both,1), (mid,0)]*20),
            ('cal', [(old,0), (recent,1), (both,0), (mid,1)]*5)]


class SignedValues(TestCase):
    def test_enumerate_both_labels_and_worst_probability(self):
        for b,h,eta,radius in product((.02,.2,.5,.7975,.98), (-.005,.005),
                                      (0.,.01,.4,.8,.99,1.), (0.,.02,1.)):
            deltas = [(b-y)**2-(b+h-y)**2 for y in (0,1)]
            gain,prob,harm,net = sm.value(b,h,eta,radius)
            self.assertAlmostEqual(gain, fsum(max(0.,d)*p for d,p in zip(deltas,(1-eta,eta))))
            self.assertAlmostEqual(prob, (1-eta,eta)[deltas[1]<0])
            self.assertAlmostEqual(harm, -min(deltas))
            endpoints = (max(0.,eta-radius),min(1.,eta+radius))
            lower = min((1-p)*deltas[0]+p*deltas[1] for p in endpoints)-.000025
            self.assertAlmostEqual(net, lower, delta=2e-15)
        self.assertEqual(sm.value(.5,0.,1.),(0.,)*4)

    def test_radius_and_floor_strict_abstention_then_signed_ties(self):
        # Residual must exceed .020 + (.005**2 + .000025)/(2*.005).
        for sign in (-1,1):
            for residual, expected in [(.0249,0),(.025,0),(.025+1e-13,0),(.0251,sign)]:
                offer = sm.offer(.7,.3,.5,sign*residual,.02)
                self.assertEqual(sm.choose([offer]*8), [expected]*2+[0]*6)
            nominal = sm.offer(.7,.3,.5,sign*.0249,0.)
            self.assertEqual(sm.choose([nominal]*3), [0]*3)
            self.assertEqual(sm.choose([nominal]*7), [sign]+[0]*6)

    def test_worst_label_and_probability_weight_bounds(self):
        for d in (-2e-12,0.,.5e-12,2e-12):
            b = .7975-d
            # At .7975 the upward risk equals .008. Reject also within 1e-14.
            o = sm.offer(b+.1,b-.1,.5,.1,.02)
            self.assertEqual(1 in o[2], d>1e-12)
            down = sm.offer(1-b+.1,1-b-.1,.5,-.1,.02)
            self.assertEqual(-1 in down[2], d>1e-12)
        self.assertEqual(sm.offer(.5499,.5,.5,.1,.02)[2], ())
        self.assertEqual(sm.offer(.55,.5,.5,.1,.02)[2], (-1,1))
        for a,b,w in product((.02,.16,.55,.76,.98), (.02,.5,.76,.98), (.1,.4,.9)):
            p,sign,valid,_,_ = sm.offer(a,b,w,.1,.02)
            for action in valid:
                shift = sign*action*.005
                updated = w+shift/(a-b)
                self.assertTrue(-1e-14 <= updated <= 1+1e-14)
                self.assertLessEqual(abs(updated-w),.1+1e-14)
                self.assertAlmostEqual(updated*a+(1-updated)*b,p+shift)
                for y in [0,1]:
                    self.assertLess((p+shift-y)**2-(p-y)**2,.008)

    def test_strengthening_can_reduce_the_probability(self):
        x = prefix(1,0,0)
        model = dict(weight=.5, scale=0., rate=.5, recent=[.7]*4,
                     old=[.3]*4, residual=[-.1]*27)
        trace = []
        pred = sm.forecast([x]*4,model,'robust',trace)
        self.assertEqual(trace[0][1],1)
        self.assertAlmostEqual(pred[0],.495)
        self.assertEqual(pred[1:],[.5]*3)
        self.assertEqual(pred, sm.forecast([x]*4,model,'robust'))

    def test_matched_hash_order_within_feasible_signed_strata(self):
        pairs = [(.7,.3),(.3,.7),(.9,.8),(.5,.5)]
        offers = [sm.offer(a,b,.5,.04,.02) for _ in range(4) for a,b in pairs]
        chosen = [0]*8+[-1,0,-1,0]+[1,1,0,0]
        out = sm.matched(offers,chosen)
        self.assertEqual(out, [1,1,-1,0,-1]+[0]*11)
        for ix in sm.strata(offers):
            self.assertEqual(Counter(chosen[j] for j in ix),Counter(out[j] for j in ix))
            self.assertEqual(len({offers[j][1:3] for j in ix}),1)
            for j in ix:
                self.assertIn(out[j],(0,*offers[j][2]))


class PrefixCalibration(TestCase):
    def test_shift_uses_only_first_two_week_viewers_and_clips(self):
        model = dict(rate=.4,scale=.5,old=[.4]*4,recent=[.97]*4)
        ws = [(1,0,1)]*30+[(0,1,0)]*10+[(0,0,1)]*60
        self.assertEqual(sm.transition(ws), (30,40))
        self.assertEqual(sm.endpoints(ws,model)[0], (.4+.5*14/80,.98))
        self.assertEqual(sm.endpoints([(1,0,1)]*120,model)[0],(.5,.98))
        self.assertEqual(sm.endpoints([(0,0,1)],model)[0],(.4,.97))

    def test_calibration_labels_cannot_change_training_tables(self):
        training, cal = fixture()
        flipped = ('cal', [(x,1-y) for x,y in cal[1]])
        m, n = (sm.fit([training,c],'robust') for c in [cal,flipped])
        for k in ('old','recent','rate'):
            self.assertEqual(m[k],n[k])
        self.assertNotEqual(m['residual'], n['residual'])
        self.assertEqual(m['rate'],2/3)
        self.assertEqual(m['old'][3],50/60)
        self.assertEqual(m['recent'][0],30/40)
        self.assertEqual(m['weight'],.1)
        self.assertEqual(n['weight'],.9)
        self.assertEqual(sm.fit([training,('cal',[(prefix(0,0,3),1)])],'robust')['scale'],0.)

    @skipUnless(find_spec('numpy'), 'ridge fitting requires NumPy')
    def test_training_replay_for_each_declared_method(self):
        groups = fixture()
        f = sm.fit(groups)
        xs = [x for x,y in groups[1][1]]
        for arm in sm.ARMS:
            with self.subTest(arm=arm):
                model = sm.fit(groups,arm)
                self.assertEqual(model, sm.subset(f,arm))
                slim = sm.forecast(xs,model,arm)
                self.assertEqual(slim,sm.forecast(xs,f,arm))
                self.assertEqual(len(slim),len(xs))
                self.assertTrue(all(0 <= p <= 1 for p in slim))

    def test_transfer_recomputes_shift_and_calibration_residuals(self):
        # Only third-week inactive learners in this calibration course.
        old = prefix(3,0,0)
        groups = [fixture()[0], ('cal', [(old,1)]*20)]
        anchored = sm.fit(groups,'robust')
        transfer = sm.fit(groups,'transfer_gate')
        self.assertEqual(anchored['scale'],0.)
        self.assertEqual(transfer['weight'],anchored['weight'])
        self.assertNotIn('scale',transfer)
        self.assertNotIn('residual',transfer)
        # r=0, n=20, fit rate=2/3. The full shift clips to -.2.
        p = transfer['weight']*(50/60)+(1-transfer['weight'])*(30/40)
        self.assertAlmostEqual(transfer['transfer_residual'][18], (1-p+.2)/2)
        self.assertAlmostEqual(anchored['residual'][18], (1-p)/2)
        self.assertAlmostEqual(sm.forecast([old]*20,transfer,'transfer')[0],p-.2)
        self.assertEqual(sm.forecast([old]*20,transfer,'transfer_gate'),
                         sm.forecast([old]*20,dict(transfer,scale=1.,
                            residual=transfer['transfer_residual']),'robust'))

    def test_cache_scoped_to_course_endpoints_and_cell(self):
        from unittest.mock import patch
        model = dict(scale=1.,rate=.25,weight=.5,
                     old=[.2,.3,.4,.8],recent=[.35,.45,.5,.7],
                     residual=[.15 if j%3 else -.12 for j in range(27)])
        # Weekly bins 2 and 3 can share the residual index but not the endpoint.
        for xs in ([prefix(2,0,0),prefix(3,0,0),prefix(0,3,0)]*8,
                   [prefix(2,0,0),prefix(3,0,0),prefix(1,2,1)]*4):
            ref,got = [],[]
            raw = sm.forecast(xs,model,'plain',ref)
            with patch.object(sm,'offer',wraps=sm.offer) as calls:
                cached = sm.forecast(xs,model,'robust',got)
                self.assertEqual(calls.call_count,3)
            self.assertEqual(raw,cached)
            self.assertEqual(got,ref)
            self.assertNotEqual(got[0][2],got[1][2])

    def test_invalid_inputs(self):
        x = prefix(1,0,1)
        for days in (x[:-1],x+[0],[2]+x[1:]):
            with self.assertRaises(ValueError):
                sm.weeks(days)
        for args in ((.4,.01,.5),(.4,.005,1.1),(.99,.005,.5),(.2,-.005,.3,-.1)):
            with self.assertRaises(ValueError):
                sm.value(*args)
        with self.assertRaises(ValueError):
            sm.forecast([x],{},'unregistered')
        for bad in [[], [('fit',[])], [('fit',[(x,.5)])], [fixture()[0],('cal',[(x,42)])]]:
            with self.assertRaises(ValueError):
                sm.fit(bad,'robust')
        with self.assertRaises(ValueError):
            sm.fit(fixture()+[('A',[(x,1)])],'robust')
        with self.assertRaises(ValueError):
            sm.fit(fixture()[:1],'robust')
        with self.assertRaises(ValueError):
            sm.fit([('fit',[(prefix(0,0,3),1)]),fixture()[1]],'robust')
