"""R71 correction, reconnection and shared-account counterexamples."""
from fractions import Fraction as F
from math import ceil
from random import Random
from unittest import TestCase

from research.round71 import lifecycle as l
from research.round68 import reserve as r


A,B = l.KEYS[:2]


def start(person=1):
    return [l.Notice(person,i,1,0,0,(A,i%2)) for i in range(6)]


class LifecycleTests(TestCase):
    def test_all_arms_same_predictions_and_accounts(self):
        wire,truth = l.fixture(71001,"high",2)
        self.assertEqual(len(truth),96)
        for arm in l.f.ARMS:
            reference = l.reference(wire,arm)
            for mode in l.MODES:
                run = l.play(wire,arm,mode)
                self.assertEqual(run.responses,reference)
                self.assertEqual(run.operations["queries"],96)
                self.assertEqual(run.operations["offers"]+run.operations["memo_hits"],96)
                self.assertEqual(run.operations["logged_over"],0)
                self.assertFalse(run.operations["accepted_stale"])

    def test_corrections_cannot_look_back_or_read_targets(self):
        before = start()+[l.Query(1,A,10)]
        later = [l.Notice(1,0,2,0,11,(A,1)),l.Query(1,A,11)]
        for mode in l.MODES:
            partial = l.play(iter(before),"memory",mode)
            full = l.play(iter(before+later),"memory",mode)
            self.assertEqual(full.responses[:1],partial.responses)
            self.assertNotEqual(full.responses[1],partial.responses[0])
        self.assertEqual(l.Query._fields,("person","key","at"))

    def test_withdrawal_ties_replay_replacement_and_alias_migration(self):
        actor = l.Engine("reserve","indexed")
        for w in start():
            actor.event(w)
        self.assertEqual(actor.index[1],{A:[6,3]})
        actor.event(l.Notice(1,0,1,0,1,None))
        actor.event(l.Notice(1,0,1,0,2,(A,1)))
        self.assertEqual(actor.index[1],{A:[5,3]})
        self.assertIsNone(actor.sources[1][0][1])
        actor.event(l.Notice(1,0,2,0,3,(B,1)))
        actor.event(l.Notice(1,0,2,0,4,(B,1)))
        self.assertEqual(actor.index[1],{A:[5,3],B:[1,1]})
        actor.event(l.Notice(1,0,3,0,5,None))
        self.assertEqual(actor.index[1],{A:[5,3]})
        self.assertEqual(actor.ops["rejected"],2)

    def test_source_is_scoped_by_person_even_when_device_reconnects(self):
        seq = start(1)+start(2)+[l.Query(1,A,0)]*8+[l.Reconnect(1,1)]
        seq += [l.Query(i,A,2) for i in (1,2)]
        for mode in l.MODES:
            out = l.play(seq,"reserve",mode)
            self.assertEqual(out.responses[0],out.responses[-1])
            self.assertNotEqual(out.responses[-1],out.responses[-2])
            self.assertLessEqual(out.responses[-2].balance,out.responses[7].balance)

    def test_reset_appears_locally_safe_but_doubles_the_spend(self):
        wire = start()+[l.Query(1,A,1)]*10+[l.Reconnect(1,2)]+[l.Query(1,A,2)]*10
        anchor = l.reference(wire,"memory")
        for mode in (*l.MODES,"reset"):
            result = l.play(wire,"reserve",mode)
            ticks = actual = 0
            for p,q in zip(result.responses,anchor,strict=True):
                increment = max((F(p.p)-y)**2-(F(q.p)-y)**2 for y in (0,1))
                ticks += ceil(increment*r.SCALE)
                actual += F(p.p)**2-F(q.p)**2
                self.assertGreaterEqual(p.balance,0)
                if mode!="reset":
                    self.assertEqual(ticks+p.balance,r.BUDGET)
                    self.assertLessEqual(actual,F(1,125))
            self.assertEqual(result.operations["logged_over"],int(mode=="reset"))
            self.assertEqual(ticks>r.BUDGET, mode=="reset")
            self.assertEqual(actual>F(1,125), mode=="reset")

    def test_stale_caches_and_old_replay_are_different_errors(self):
        seq = start()+[l.Query(1,A,1),l.Notice(1,0,2,0,2,None),l.Query(1,A,3)]
        seq += [l.Notice(1,0,1,0,4,(A,0)),l.Query(1,A,5)]
        correct = l.play(seq,"memory")
        backfill = l.play(seq,"memory","backfill")
        stale = l.play(seq,"memory","stale")
        self.assertEqual(correct.responses[1],correct.responses[2])
        self.assertEqual(stale.responses[0],stale.responses[1])
        self.assertEqual(backfill.responses[1],correct.responses[1])
        self.assertEqual(backfill.responses[2],correct.responses[0])
        self.assertEqual(backfill.operations["resurrected"],1)
        self.assertEqual(stale.operations["resurrected"],0)

    def test_source_correction_changes_short_eligibility(self):
        seq = start()[:5]+[l.Query(1,A,1),l.Notice(1,2,2,0,2,None),l.Query(1,A,2)]
        for arm in ("reserve","fixed"):
            run = l.play(seq,arm)
            self.assertEqual(run.responses[-1].p,l.reference(seq,"memory")[-1].p)
            self.assertEqual(run.responses[-1].balance,run.responses[-2].balance)

    def test_random_version_ties_and_provenance(self):
        rng = Random(71003)
        commands = []
        for tick in range(120):
            i = rng.randrange(3)
            v = rng.randrange(8)
            value = (rng.choice((A,B,l.UNSEEN)),rng.randrange(2)) if rng.randrange(3) else None
            commands.append(l.Notice(i,rng.randrange(10),v,tick//2,tick,value))
            if not tick%11:
                commands.append(l.Reconnect(i,tick))
            commands.append(l.Query(i,A,tick))
        for arm in l.f.ARMS:
            x = l.reference(commands,arm)
            for mode in l.MODES:
                self.assertEqual(x,l.play(commands,arm,mode).responses)

    def test_matched_inputs_and_group_sizes(self):
        short,t1 = l.fixture(71001,"high",2)
        long,t2 = l.fixture(71001,"low",24)
        keep = [j for j in range(len(t2)) if j%(24*8)<16]
        self.assertEqual(tuple(t2[j] for j in keep),t1)
        q1 = [v for v in short if isinstance(v,l.Query)]
        q2 = [v for v in long if isinstance(v,l.Query)]
        self.assertEqual(q1,[q2[i] for i in keep])
        data = l.report((71002,))
        self.assertEqual(data["release"],"BLOCKED")
        for case in data["cases"].values():
            self.assertEqual(case["queries"],2*case["initially_short_queries"])
            self.assertEqual(case["reserve_stress"]["indexed"]["over"],0)
            self.assertGreater(case["reserve_stress"]["reset"]["over"],0)
            self.assertEqual(case["common"]["per_read"]["builds"],case["queries"])
            self.assertGreater(case["common"]["indexed"]["index_edits"],0)

    def test_reject_invalid_events(self):
        w = l.Engine("memory","indexed")
        w.event(l.Reconnect(1,5))
        for z in (l.Query(1,A,1), l.Notice(1,0,2,8,6,(B,0)), l.Notice(1,-1,2,3,6,None),
                  l.Notice(1,0,2,2,7,(A,True)), l.Reconnect(True,9)):
            with self.assertRaises(ValueError):
                w.event(z)
        with self.assertRaises(ValueError):
            l.Engine("reserve","bad")
        with self.assertRaises(ValueError):
            l.fixture(1,"foo",2)
        with self.assertRaises(ValueError):
            l.report((71001,71001))
