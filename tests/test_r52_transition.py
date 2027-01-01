"""R52 exploratory transition rules. Only synthetic prefixes and labels."""
from importlib.util import find_spec
from unittest import TestCase, skipUnless

if find_spec('numpy'):
    from research.round52 import transition as tr
else:
    tr = None


def days(a,b,c):
    return sum(([1]*n+[0]*(7-n) for n in (a,b,c)), [])


def reference(weeks, i, leave_one=False):
    # Fit week 2 -> week 3 on those visible by the end of week 2.
    # Apply that row to the same person's week 3 -> week 4 forecast.
    active = weeks[i][-1] > 0
    pool = [int(c>0) for j,(a,b,c) in enumerate(weeks)
            if (not leave_one or j!=i) and a+b>0 and (b>0)==active]
    return max(.02,min(.98,(1+sum(pool))/(2+len(pool))))


@skipUnless(tr, 'research module requires NumPy')
class TransitionTests(TestCase):
    def test_entry_cohort_and_leave_one_peer(self):
        ws = [(1,0,0),(2,0,2),(0,3,0),(1,2,1),(1,3,4),(0,0,4)]
        self.assertEqual(tr.counts(ws),[[1,2],[2,3]])
        xs = [days(*w) for w in ws]
        self.assertEqual(tr.predict(xs,{},'course'), [4/7]*6)
        for arm in ('course_personal','peer'):
            want = [reference(ws,i,arm=='peer') for i in range(len(xs))]
            self.assertEqual(tr.predict(xs,{},arm),want)
            self.assertEqual(tr.predict(xs[::-1],{},arm),want[::-1])
        # Switching from inactive to active (or vice versa) contributes to
        # a different transition row, so removing oneself cannot affect it.
        own,peer = (tr.predict(xs,{},arm) for arm in ('course_personal','peer'))
        self.assertEqual([j for j in range(6) if own[j]!=peer[j]], [0,3,4])

    def test_late_entry_is_predicted_but_does_not_train_transition(self):
        start = [days(0,1,0)]*3
        late = [days(0,0,1)]*8
        for arm in ('peer','course_personal','course'):
            self.assertEqual(tr.predict(late,{},arm),[.5]*8)
            self.assertEqual(tr.predict(start+late,{},arm)[:3],tr.predict(start,{},arm))
        self.assertEqual(tr.predict(start+late,{},'course_personal')[3:], [.2]*8)
        self.assertEqual(tr.predict(start,{},'course_personal'),[.5]*3)

    def test_singleton_and_extreme_clips(self):
        for x, expected in [(days(1,0,0),.02),(days(0,1,1),.98)]:
            self.assertEqual(tr.predict([x],{},'peer'),[.5])
            for arm in ('peer','course','course_personal'):
                self.assertEqual(tr.predict([x]*100,{},arm),[expected]*100)

    def test_transition_direction_need_not_be_persistent(self):
        # Same group sizes and same number of week-three returns. Reversing
        # which group returns inverts the order at identical query prefixes.
        probes = [days(1,0,0),days(0,1,1)]
        positive = probes*4
        negative = probes+[days(1,0,1),days(0,1,0)]*3
        for arm in ('course_personal','peer'):
            low,high = tr.predict(positive,{},arm)[:2]
            hi,lo = tr.predict(negative,{},arm)[:2]
            self.assertLess(low,high)
            self.assertGreater(hi,lo)
        for xs in (positive,negative):
            self.assertEqual(tr.predict(xs,{},'course'),[.5]*8)

    def test_only_fit_prefixes_set_shrink_prior(self):
        fits = [(days(1,0,1),1),(days(0,1,0),0),(days(0,0,1),0)]
        cal = [(days(1,0,0),0)]*30
        groups = [('fit',fits),('cal',cal)]
        x = [days(1,0,0),days(0,1,1)]
        for arm in tr.LOCAL:
            model = tr.fit(groups,arm)
            expected = {'prior':[2/3,1/3]} if arm=='shrink' else {}
            self.assertEqual(model,expected)
            changed = [('fit',[(z,1-y) for z,y in fits]),('cal',[(days(0,1,1),1)])]
            self.assertEqual(tr.fit(changed,arm),model)
            with self.assertRaises(ValueError):
                tr.fit(groups+[('A',fits)],arm)
        pred = tr.predict(x,{'prior':[2/3,1/3]},'shrink')
        self.assertAlmostEqual(pred[0],(10*2/3)/11)
        self.assertAlmostEqual(pred[1],(1+10/3)/11)

    def test_single_arm_matches_full_fit(self):
        sample = [(days(1,0,1),1),(days(0,1,0),0),(days(0,0,1),1),(days(2,2,1),0)]
        groups = [('fit',sample*4), ('cal',sample)]
        xs = [x for x,_ in sample]*3
        full = tr.fit(groups)
        for arm in tr.ARMS:
            with self.subTest(arm=arm):
                slim = tr.fit(groups,arm)
                self.assertEqual(tr.parameters(full,arm),slim)
                self.assertEqual(tr.predict(xs,slim,arm),tr.predict(xs,full,arm))

    def test_refuse_labels_in_the_forecast_prefix(self):
        x = days(1,2,3)
        for arm in tr.LOCAL:
            for invalid in (x+[1],(x,0),x[:-1],[2]+x[1:]):
                with self.assertRaises(ValueError):
                    tr.predict([invalid],{'prior':[.5,.5]},arm)
