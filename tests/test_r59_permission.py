"""Adversarial, synthetic tests for the R59 permission clock and accounting."""
from itertools import product
from math import log
import unittest
from unittest.mock import patch

from dmpm import school_memory as m
from research.round59 import evaluate


REFS = (.5, .5, .5)


def model(probabilities=(.5, .5, .5, .5), slope=0.):
    c = (1, 0., 0., 0., 0., .5, -.5)
    out = {}
    for k,p in zip(m.HEADS, probabilities, strict=True):
        weights = [0.]*len(m.features(c,k))
        weights[0], weights[1] = log(p/(1-p)), slope
        out[k] = weights
    out["cells"] = {}
    return out


def history(bits):
    return [[i, 50 if bit == "1" else 49] for i,bit in enumerate(bits,1)]


def positive(seq):
    out = model()
    out["cells"] = {m.cell(c,.5):.05 for c in m.contexts(seq)}
    return out


class PermissionTests(unittest.TestCase):
    def test_reentry_needs_a_completed_silent_observation(self):
        ref = m.State()
        start = m.decide(ref,REFS,.05,1,-1)
        self.assertEqual((start.why,start.dose,start.fee),("start",.002,m.FEE))
        active = m.settle(ref,REFS,start,0)
        # Previous y=0 supports the proposed down move but it predates stopping.
        stop = m.decide(active,REFS,-.05,2,-1)
        self.assertEqual((stop.why,stop.dose,stop.fee),("stop",0.,0.))
        inactive = m.settle(active,REFS,stop,1)
        self.assertEqual((inactive.active,inactive.ever),(0,True))
        wait = m.decide(inactive,REFS,-.05,3,1)
        self.assertEqual((wait.why,wait.fee),("wait",0.))
        ready = m.settle(inactive,REFS,wait,0)
        resume = m.decide(ready,REFS,-.05,4,-1)
        self.assertEqual((resume.why,resume.dose,resume.fee),("return",-.004,m.FEE))
        self.assertEqual(m.decide(ready,REFS,-.05,4,-1,"never_return").why,"wait")
        self.assertEqual(m.decide(active,REFS,-.05,2,-1,"reselect").dose,-.004)

    def test_clock_uses_latest_feedback_and_updates_while_inactive(self):
        seq = history("101010")
        table = positive(seq)
        # First move, mandatory unmodified forecast, then latest observation
        # determines re-entry. A score exactly 50 counts as positive.
        path = list(m.walk(seq,table,"one_step"))
        self.assertEqual([a.why for _,_,a,_ in path],["start","stop","return","stop","return"])
        seq[2][1] = 49
        rejected = list(m.walk(seq,table,"one_step"))
        self.assertEqual(path[1][2],rejected[1][2])
        self.assertEqual(rejected[2][2].why,"wait")
        self.assertEqual(rejected[3][2].why,"wait")
        self.assertEqual(rejected[4][2].why,"return")

    def test_value_and_risk_stops_have_no_fee(self):
        active = m.State(active=1,ever=True)
        poor = m.decide(active,REFS,.005,2,1)
        self.assertEqual((poor.why,poor.fee),("value",0.))
        state = m.State((.007,0.,0.),1,True)
        blocked = m.decide(state,REFS,.05,2,1)
        self.assertEqual((blocked.why,blocked.fee,blocked.p),("risk",0.,.5))
        silent = m.settle(state,REFS,blocked,1)
        self.assertEqual((silent.ever,silent.active),(True,0))
        self.assertEqual(m.decide(silent,REFS,.05,3,1).why,"risk")

    def test_first_dose_and_strict_gain_neighborhood(self):
        for sign in (-1,1):
            for n,dose in ((1,.002),(2,.004)):
                threshold = (dose*dose+m.FEE)/(2*dose)
                no = m.decide(m.State(),REFS,sign*(threshold-1e-8),n,sign)
                yes = m.decide(m.State(),REFS,sign*(threshold+1e-8),n,sign)
                self.assertEqual((no.dose,no.fee),(0.,0.))
                self.assertEqual(yes.dose,sign*dose)
                self.assertGreater(yes.estimate,0.)

    def test_any_anchor_can_force_half_quarter_or_no_action(self):
        for i,used,dose in product(range(3),(.004,.006,.007),(-1,1)):
            debts = tuple(used if j==i else 0. for j in range(3))
            state = m.State(debts)
            choice = m.decide(state,REFS,dose*.05,2,1)
            self.assertEqual(choice.dose,dose*{.004:.002,.006:.001,.007:0.}[used])
            if i:
                self.assertEqual(m.decide(state,REFS,dose*.05,2,1,"base_guard").dose,
                                 dose*.004)

    def test_reserve_both_outcomes_before_revelation(self):
        states = (m.State(), m.State((.001,.004,.006)), m.State((-.01,-.01,-.01)))
        for b,sign,s,n in product((.01,.49,.99),(-1,1),states,(1,3)):
            refs = (b,b-.0002,b+.0002)
            chosen = m.decide(s,refs,sign*.06,n,sign)
            candidates = [.002,.001] if n==1 else [.004,.002,.001]
            safe = [d for d in candidates if all(
                used+(b+sign*d-y)**2-(p-y)**2+.000030 <= .008+1e-14
                for used,p in zip(s.excess,refs,strict=True) for y in (0,1))]
            self.assertEqual(chosen.dose,sign*safe[0] if safe else 0.)
            for y in (0,1):
                after = m.settle(s,refs,chosen,y)
                for i,p in enumerate(refs):
                    self.assertAlmostEqual(after.excess[i], s.excess[i]+
                        (chosen.p-y)**2-(p-y)**2+chosen.fee)
                if chosen.dose:
                    self.assertLessEqual(max(after.excess),m.LIMIT+m.EPS)

    def test_unpaid_fallback_can_breach_other_anchors_then_recover(self):
        refs = (.5,.49,.51)
        state = m.State()
        off = m.decide(state,refs,.07,1,1)
        self.assertEqual((off.p,off.dose,off.why,off.fee),(.5,0.,"risk",0.))
        for y in (0,1):
            a = m.settle(state,refs,off,y)
            self.assertEqual(a.excess[0],0.)
            self.assertGreater(a.excess[1+y],m.LIMIT)
            self.assertAlmostEqual(a.excess[1+y],.0099)
            b = m.settle(a,refs,m.decide(a,refs,0.,2,1),1-y)
            self.assertLess(max(b.excess),m.LIMIT)
            self.assertFalse(b.ever)
            # Final safety may hide a real breach of the earlier prefix.
            self.assertGreater(max(max(a.excess),max(b.excess)),m.LIMIT)

    def test_inactive_first_attempt_is_not_reentry(self):
        none = m.State()
        low = m.decide(none,REFS,.001,1,-1)
        silent = m.settle(none,REFS,low,0)
        self.assertEqual(m.decide(silent,REFS,.05,2,-1).why,"start")
        self.assertEqual(m.decide(silent,REFS,.05,2,-1,"never_return").why,"start")

    def test_immediate_credit_changes_affordable_step(self):
        state = m.State((.005,)*3)
        first = m.decide(state,REFS,.03,2,1)
        self.assertEqual(first.dose,.002)
        hit = m.settle(state,REFS,first,1)
        miss = m.settle(state,REFS,first,0)
        self.assertAlmostEqual(hit.excess[0],.003034)
        self.assertAlmostEqual(miss.excess[0],.007034)
        self.assertEqual(m.decide(hit,REFS,.03,3,1).dose,.004)
        self.assertEqual(m.decide(miss,REFS,.03,3,1).why,"risk")

    def test_short_panel_cannot_have_reentry(self):
        for count in (2,3):
            for bits in product("01",repeat=count):
                seq = history(bits)
                params = positive(seq)
                path = list(m.walk(seq,params))
                self.assertEqual(list(m.walk(seq,params,"never_return")), path)
                self.assertNotIn("return",[a.why for _,_,a,_ in path])

    def test_all_arms_are_prefix_invariant_and_blind_to_current_score(self):
        seq = [[1,50],[2,55],[4,48],[6,80],[7,25]]
        params = model((.5,.5003,.4998,.49),slope=.02)
        for c in m.contexts(seq):
            params["cells"][m.cell(c,m.predict(c,params,"base"))] = .03
        for i in range(1,len(seq)):
            other = seq[:i]+[[seq[i][0],1 if seq[i][1]>=50 else 99]]
            for arm in m.ARMS[1:]:
                sub = m.subset(params,arm)
                self.assertEqual(list(m.static(seq,sub,arm))[:i], list(m.static(other,sub,arm)))
            for rule in ("adaptive",)+m.CONTROLS:
                a = list(m.walk(seq,params,rule))[:i]
                b = list(m.walk(other,params,rule))
                self.assertEqual(a[:-1],b[:-1])
                self.assertEqual((a[-1][0],a[-1][2]),(b[-1][0],b[-1][2]))
                self.assertNotEqual(a[-1][1],b[-1][1])

    def test_dynamic_expert_and_window_do_not_read_labels_early(self):
        p = model((.5,.9,.1,.7))
        a,b = m.static(history("110"),p,"dynamic_q")
        self.assertEqual(a,.5)
        self.assertAlmostEqual(b,.9)
        self.assertAlmostEqual(list(m.static(history("100"),p,"dynamic_q"))[1],.1)
        self.assertAlmostEqual(list(m.static(history("100"),p,"equal"))[1],.5)
        c = list(m.contexts([[1,70],[2,40],[4,50],[7,80]]))
        self.assertEqual([x[3] for x in c],[2.,.5,-.5])
        self.assertEqual([x[5] for x in c],[.5,1.,7.])

    def test_fit_and_calibration_roles_do_not_mix(self):
        # School 2 hashes to fit, 1 to calibration, 3 to test.
        rows = [(2,history("1100")),(1,history("101"))]
        sizes = []
        def fake_regress(cases,key):
            sizes.append((key,len(cases),sum(w for _,_,w in cases)))
            return model()[key]
        with patch.object(m,"regress",side_effect=fake_regress):
            fitted = m.fit(rows)
            self.assertEqual(sizes,[(k,3,1.) for k in m.HEADS])
            self.assertEqual(len(fitted["cells"]),2)
            self.assertAlmostEqual(sum(fitted["cells"].values()),0.)
            self.assertAlmostEqual(max(fitted["cells"].values()),.25/35.5)
            with self.assertRaises(ValueError):
                m.fit(rows+[(3,history("10"))])

    def test_exact_break_even_and_closed_risk_limit(self):
        for sign in (-1,1):
            zero = m.decide(m.State(),REFS,sign*.0085,1,sign)
            self.assertEqual((zero.dose,zero.fee,zero.why),(0.,0.,"value"))
            allowed = m.decide(m.State((.005966,)*3),REFS,sign*.05,1,sign)
            self.assertEqual(allowed.dose, sign*.002)
            denied = m.decide(m.State((.005966001,)*3),REFS,sign*.05,1,sign)
            self.assertEqual(denied.dose, sign*.001)

    def test_audit_retains_peak_breach_after_repayment(self):
        params = model((.5,.49,.51,.5))
        path = list(m.walk(history("101"),params))
        counts, peaks = evaluate.audit(path,"adaptive")
        self.assertEqual(counts["breach_base"],0)
        self.assertEqual(counts["breach_logit"],1)
        self.assertEqual(counts["breach_window"],0)
        self.assertGreater(peaks[1], m.LIMIT)
        self.assertLess(max(path[-1][-1].excess),m.LIMIT)
        self.assertGreaterEqual(counts["fallback_possible_breach"],1)
        self.assertEqual(counts["reached"],0)
        self.assertGreater(counts["empty_now"],0)
        envelope = evaluate.envelope([(1,history("101"))],params)
        self.assertEqual(envelope["all"]["unrestricted"]["empty_forecasts"],2)

    def test_audit_rejects_charges_debt_and_base_only_substitution(self):
        params = model((.5,.2,.9,.3))
        params["cells"] = positive(history("10"))["cells"]
        path = list(m.walk(history("10"),params,"base_guard"))
        refs,y,choice,state = path[0]
        self.assertTrue(choice.dose)
        evaluate.audit(path,"base_guard")
        with self.assertRaises(ValueError):
            evaluate.audit(path,"adaptive")
        with self.assertRaises(ValueError):
            evaluate.audit([(refs,y,choice._replace(fee=0.),state)],"base_guard")
        with self.assertRaises(ValueError):
            evaluate.audit([(refs,y,choice,m.State())],"base_guard")

    def test_one_step_and_never_return_have_distinct_roles(self):
        seq = history("1111111")
        params = positive(seq)
        raw, paid, main = evaluate.record(seq,params)
        self.assertEqual(len(main),6)
        for k in ("adaptive","never_return","reselect","base_guard"):
            self.assertEqual(paid[k],paid["adaptive"])
        self.assertNotEqual(paid["one_step"],paid["adaptive"])
        for i,(a,b) in enumerate(zip(raw["one_step"],paid["one_step"],strict=True)):
            self.assertAlmostEqual(b-a,0. if i%2 else m.FEE)
        counts, _ = evaluate.audit(list(m.walk(seq,params,"one_step")),"one_step")
        self.assertEqual((counts["return"],counts["returned"],counts["could_return"]), (2,1,1))
