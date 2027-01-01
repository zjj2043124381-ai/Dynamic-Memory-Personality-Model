"""No learner data. Independent R51 binary-world and scarce-seat checks."""
from collections import Counter
from importlib.util import find_spec
from math import fsum, log1p, nan
from random import Random
from unittest import TestCase, skipUnless
from unittest.mock import patch

from dmpm import quota_memory as qm


FIXED = ('joint', 'random', 'prob', 'severity', 'gain', 'net', 'wide')


def worlds(b, h, eta):
    """Evaluate both outcomes directly, not via the policy value formula."""
    delta = [((b+h-y)**2-(b-y)**2, mass) for y, mass in enumerate((1-eta, eta))]
    gain = -sum(loss*p for loss,p in delta if loss < 0)
    harm = sum(loss*p for loss,p in delta if loss > 0)
    q = sum(p for loss,p in delta if loss > 0)
    severe = sum(loss*p for loss,p in delta if loss >= .008-1e-14)
    return gain, q, max(loss for loss,_ in delta), harm, severe


def mock_expert(x, model, arm):
    return x[arm]


def student(i):
    counts = [(i*7+j) % 5+1 for j in range(12)]
    return [counts, [1]*12, 2, i, 170000+i]


class SeatTests(TestCase):
    def test_signed_worlds_and_exact_threshold(self):
        self.assertEqual((qm.STEP, qm.PRICE, qm.LARGE), (.005, .000025, .008))
        for b in (.02, .2025, .48, .7975, .98):
            for h in (-.005, .005):
                for eta in (0., .05, .43, .95, 1.):
                    actual = qm.value(b,h,eta)
                    for x,y in zip(actual, worlds(b,h,eta), strict=True):
                        self.assertAlmostEqual(x, y, delta=1e-14)
                    gain, q, severity, harm, severe = actual
                    self.assertAlmostEqual(harm-gain, h*h+2*h*(b-eta), delta=1e-14)
                    self.assertAlmostEqual(q*severity, harm)
                    self.assertLessEqual(severity, .009825+1e-14)
                    self.assertLess(severity, .01)
                    self.assertAlmostEqual(qm.rank(actual,'joint'), gain-harm-.25*severe)
        # At exactly .008 the burden is included. Just outside tolerance it is not.
        for base, sign in [(.7975,1), (.2025,-1)]:
            for step, expect in [(0.,True), (-5e-13,True), (-2e-12,False)]:
                v = qm.value(base+sign*step, sign*.005, .5)
                self.assertEqual(v[-1] > 0, expect)

    def test_all_rankings_against_independent_worlds_by_batch(self):
        self.assertEqual(set(qm.QUOTA), set(FIXED))
        rng = Random(51001)
        for n in (1, 3, 4, 7, 8, 13, 23, 38):
            rows = [{k:rng.uniform(.02,.98) for k in ('long','short','compact','rich')}
                    for _ in range(n)]
            model = {'weight':.37}
            base = [.63*x['long']+.37*x['short'] for x in rows]
            shifts = [.005 if x['compact'] >= b else -.005 for x,b in zip(rows,base)]
            ranks = {k:[] for k in FIXED}
            for i,(x,b,h) in enumerate(zip(rows,base,shifts)):
                g,q,harm_if_wrong,harm,large = worlds(b,h,x['compact'])
                g2,_,_,harm2,large2 = worlds(b,h,x['rich'])
                for k,v in dict(joint=g-harm-.25*large, random=-i, prob=-q,
                                severity=-harm_if_wrong, gain=g, net=g-harm,
                                wide=g2-harm2-.25*large2).items():
                    ranks[k].append(v)
            with patch.object(qm, 'prob', side_effect=mock_expert):
                for arm in FIXED:
                    out = qm.forecast(rows,model,arm)
                    ids = sorted(range(n), key=lambda j:(-ranks[arm][j], j))[:n//4]
                    self.assertEqual(out,[b+(shifts[i] if i in ids else 0.)
                                          for i,b in enumerate(base)])
                    self.assertEqual(sum(v != b for v,b in zip(out,base)),n//4)
                    self.assertAlmostEqual(fsum(abs(v-b) for v,b in zip(out,base)),.005*(n//4))
                    self.assertAlmostEqual(fsum((v-b)**2 for v,b in zip(out,base)),.005**2*(n//4))

    def test_hash_order_ties_no_cross_batch_seats_and_wide_sign(self):
        x = dict(long=.5, short=.5, compact=.5, rich=.02)
        with patch.object(qm, 'prob', side_effect=mock_expert):
            for arm in FIXED:
                self.assertEqual(qm.forecast([x]*8, {'weight':.5},arm), [.505]*2+[.5]*6)
                for _ in range(2):
                    self.assertEqual(qm.forecast([x]*3, {'weight':.5},arm), [.5]*3)
            self.assertEqual(qm.forecast([x]*4, {'weight':.5},'optional'), [.5]*4)
            # Compact fixes signs for every method, even when rich disagrees.
            neg = dict(x, compact=.02, rich=.98)
            self.assertEqual(qm.forecast([x,neg], {'weight':.5},'all'), [.505,.495])

    def test_optional_can_exit_after_price_and_severe_penalty(self):
        def example(base, compact):
            return dict(long=base,short=base,compact=compact)
        rows = [example(.5,.9), example(.5,.504), example(.5,.50),
                example(.88,.90)]+[example(.5,.5)]*12
        with patch.object(qm,'prob',side_effect=mock_expert):
            out = qm.forecast(rows,{'weight':.5},'optional')
            self.assertEqual(out, [.505,.5,.5,.88]+[.5]*12)
            self.assertEqual(qm.forecast(rows,{'weight':.5},'joint')[:4],
                             [.505, .505, .505, .88])
            # Literal price ties abstain. The quota-only arm must still spend its seats.
            with patch.object(qm,'rank',return_value=.000025):
                self.assertEqual(qm.forecast(rows,{'weight':.5},'optional'),
                                 [v['long'] for v in rows])

    def test_counters_cover_every_candidate_not_just_winners(self):
        model = {'weight':.75,'prior':.4, **{k:None for k in qm.EXPERTS}}
        rows = [dict(long=.1,short=.3,compact=.5,rich=.2,decay=.25)]*11
        for arm in qm.ARMS:
            with patch.object(qm,'prob',side_effect=mock_expert) as prob:
                trace = []
                qm.forecast(rows,qm.subset(model,arm),arm,trace=trace)
                counts = Counter(c.args[2] for c in prob.call_args_list)
                self.assertEqual(counts['rich'], 11 if arm in ('rich','wide') else 0)
                self.assertEqual(set(counts),set(qm.needs(arm)) & set(qm.EXPERTS))
                self.assertTrue(all(v == len(rows) for v in counts.values()))
                if arm in ('joint','wide'):
                    self.assertEqual(len(trace),len(rows))
                    self.assertAlmostEqual(trace[0][1], .8 if arm == 'wide' else .5)

    def test_anchor_only_on_calibration_and_no_sealed_fit(self):
        # Every calibration forecast is .1 + .8*w. Half the outcomes are 1.
        rows = [[dict(long=.1,short=.9),y] for y in [0,1]]
        with patch.object(qm,'prob',side_effect=mock_expert), \
                patch.object(qm,'logistic',return_value=[]) as logistic:
            m = qm.fit([('fit',[rows[0]]),('cal',rows)], 'global')
            self.assertAlmostEqual(m['weight'], .5)
            self.assertTrue(all(c.args[0] == [rows[0]] for c in logistic.call_args_list))
            self.assertEqual(qm.fit([('fit',[rows[0]]),('cal',rows)],'prior'),dict(prior=1/3))
            for stage in ('A','B'):
                with self.assertRaises(ValueError):
                    qm.fit([('fit',rows),('cal',rows),(stage,rows)],'global')
            with self.assertRaises(ValueError):
                qm.fit([('fit',rows)],'global')

    def test_prefix_features_and_label_blind_inference(self):
        xs = [student(i) for i in range(11)]
        for row in xs:
            self.assertAlmostEqual(qm.features(row,'long')[1], log1p(sum(row[0])))
            self.assertAlmostEqual(qm.features(row,'short')[1], log1p(sum(row[0][6:])))
        model = {k:[.025]*len(qm.features(xs[0],k)) for k in qm.EXPERTS}
        model.update(weight=.7, prior=.68)
        for arm in qm.ARMS:
            def run(labels):
                batch = [[x,y] for x,y in zip(xs,labels)]
                return qm.forecast([r[0] for r in batch],model,arm)
            self.assertEqual(run([1]*11),run([0]*11))
        with self.assertRaises(ValueError):
            qm.features([*xs[0],1], 'compact')

    def test_invalid_batch_and_proposal(self):
        for args in [(.5,.01,.5), (.5,0.,.5), (.99,.005,.5), (.5,.005,nan), (.5,.005,1.01)]:
            with self.assertRaises(ValueError):
                qm.value(*args)
        with self.assertRaises(ValueError):
            qm.forecast([],{},'all')
        with self.assertRaises(ValueError):
            qm.forecast([student(0)],{},'unknown')

    @skipUnless(find_spec('numpy'), 'only fitting needs NumPy')
    def test_ridge_fit_does_not_use_calibration_labels(self):
        tr = [(student(i), i%2) for i in range(20)]
        ca = [(student(i), i%2) for i in range(20,30)]
        first = qm.fit([('fit',tr),('cal',ca)])
        second = qm.fit([('fit',tr),('cal',[(x,1-y) for x,y in ca])])
        for arm in (*qm.EXPERTS,'prior'):
            self.assertEqual(first[arm],second[arm])
