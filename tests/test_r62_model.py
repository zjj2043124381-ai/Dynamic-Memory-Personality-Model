"""No external data or network required."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from dmpm import keyed_repair as m
from research.round62 import backing, evaluate, replay, source, verify


def events():
    return [[j*10,j,j*10+1,k,str(j),int(j%3>0)] for j,k in enumerate("ABABBCABA")]


class KeyTests(unittest.TestCase):
    def setUp(self):
        self.rows = [[part,str(j),events()] for j,part in enumerate(["fit","first","recover"]*6)]
        self.model = m.fit(self.rows)

    def test_mature_only(self):
        ev = events()
        ev[0][2] = ev[2][0]
        q = list(m.queries(ev))[1]
        self.assertFalse(q.aba)
        self.assertEqual(q.pending,1)
        ev[0][2] -= 1
        q = list(m.queries(ev))[1]
        self.assertTrue(q.aba)
        self.assertEqual(q.matches(),[0])

    def test_clock(self):
        self.assertEqual(source.clock("2006-11-14 10:18:05.1")-
                         source.clock("2006-11-14 10:18:05.0"),100000)

    def test_future_and_pending_labels(self):
        ev = events()
        ev[1][2] = 40
        alt = deepcopy(ev)
        for row in (alt[1],*alt[4:]):
            row[5] = 1-row[5]
        for a in m.ARMS:
            def first(seq):
                return list(m.play(seq,self.model,a,True))[:4]
            self.assertEqual(first(ev),first(alt),a)

    def test_latest_event_wins_after_delayed_release(self):
        ev = events()
        ev[0][2] = 52
        q = list(m.queries(ev))[5]
        self.assertEqual(q.matches(),[0,2])
        self.assertEqual(q.history[q.matches()[-1]][1],2)

    def test_repair_quote(self):
        gain,risk,bound = m.value(.5,1,m.RETURN,.7)
        self.assertAlmostEqual(bound,.0004802025)
        self.assertAlmostEqual(gain,.0001497975)
        self.assertAlmostEqual(risk,.3)
        self.assertEqual(m.allow(.0005,0,(1,6,gain,risk,bound)),"return")
        self.assertEqual(m.allow(.0013,0,(1,6,gain,risk,bound)),"risk")
        self.assertEqual(m.allow(.0005,.0034,(1,6,gain,risk,bound)),"risk")
        self.assertEqual(m.allow(.0005,0,(1,4,gain,risk,bound)),"value")

    def test_unseen_key_and_no_permission(self):
        ev = events()
        ev[2][3] = "new"
        self.assertFalse(list(m.queries(ev))[1].aba)
        self.assertEqual(list(m.play(ev,self.model,"adaptive")),list(m.play(ev,self.model,"first_stop")))

    def test_split_and_subset(self):
        for arm in m.ARMS:
            self.assertEqual(m.fit(self.rows,arm),m.subset(self.model,arm))
        with self.assertRaises(ValueError):
            m.fit([["A","x",events()]])

    def test_independent_calibration(self):
        x = deepcopy(self.rows)
        for part,_,ev in x:
            if part=="recover":
                for r in ev:
                    r[5] = 1-r[5]
        fit = m.fit(x)
        self.assertEqual(m.subset(fit,"first_stop"),m.subset(self.model,"first_stop"))
        self.assertNotEqual(fit["recover"],self.model["recover"])

    def test_retrieval_charge(self):
        q = list(m.queries(events()))[1]
        st,_,prev = evaluate.retrieve(q,.5,1,self.model)
        self.assertAlmostEqual(st["old"]-st["latest"],.0009)
        self.assertIsNone(prev)

    def test_first_equal_then_stop(self):
        a,b = (list(m.play(events(),self.model,k,True)) for k in ("adaptive","first_stop"))
        self.assertEqual(a[:2],b[:2])
        self.assertEqual(sum(row[1] for row in b),m.FEE)
        self.assertEqual(len(m.roster(self.rows)),4)

    def test_disk_restart(self):
        from research.round62 import storage
        for cap in (0,128):
            row = backing.trial(storage.fixture(256),cap)
            expected = storage._run("scan",storage.fixture(256))[0]
            self.assertEqual(row["answer_sha256"],storage._digest(expected))
            self.assertEqual(row["sql_reads"]["repeat"],128-min(cap,112))

    def test_archived_limits(self):
        verify.check()
        r = json.loads((verify.HERE/"results.json").read_bytes())
        self.assertEqual((r["status"],r["release"]),("PARTIAL","BLOCKED"))
        self.assertFalse(any(r["final_gates"].values()))
        self.assertEqual(r["aba"]["conflict"]["events"],773)
        self.assertEqual(r["diagnostics"]["unreachable_in_one"],6)
        self.assertFalse(r["protection"]["protection"])
