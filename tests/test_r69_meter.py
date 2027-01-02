"""Tamper, count and gate checks. No actual fresh-seed activity."""
from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import patch

from research.round69 import meter as m


LOCK = "a"*40


def seal(x):
    x["receipt"] = m._digest(m._encode({k:v for k,v in x.items() if k!="receipt"}))
    return x


class DesignTests(TestCase):
    def test_schedule_counts_and_pairing_without_materializing_test_inputs(self):
        rows = list(m.schedule(m.r.LOADS))
        self.assertEqual(len(rows),54)
        self.assertEqual([x["serial"] for _,_,x in rows],list(range(54)))
        self.assertEqual(len({x["id"] for _,_,x in rows}),54)
        for load in m.r.LOADS:
            for arm in m.ARMS:
                runs = [slot for n,a,slot in rows if n == load and a == arm]
                self.assertEqual([v["trial"] for v in runs],[0,1,2])
                self.assertEqual(len({v["position"] for v in runs}),3)
        self.assertEqual([rows[i][0] for i in (0,18,36)],list(m.r.LOADS))

    def test_no_outcome_or_query_truth_on_the_wire(self):
        wire, labels = m.r.fixture(m.r.DEV[0],0,1)
        line = m._line(wire)
        self.assertEqual(m._unpack(line),wire)
        self.assertNotIn(b"hidden_substitute",line)
        with self.assertRaises(ValueError):
            m._unpack(m._line([wire,labels]))
        with self.assertRaises(ValueError):
            m._unpack(m._line([wire.capacity,wire.initial,wire.events,labels]))

    def test_formal_run_needs_explicit_outfile_and_no_overwrite(self):
        with patch.object(m,"_replay",side_effect=AssertionError("read inputs")):
            with self.assertRaises(ValueError):
                m.measure(LOCK,fresh=True)
            with self.assertRaises(FileExistsError):
                m.measure(LOCK,Path(__file__),fresh=True)
            with self.assertRaises(ValueError):
                m.measure("invalid")
            with self.assertRaises(ValueError):
                m.measure(LOCK,fresh=0)


@skipUnless(find_spec("psutil"),"psutil is needed for R41-compatible prices")
class MeterTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = m._identity(LOCK,False)
        cls.env = m._environment()
        cls.payloads, cls.refs = m._replay(cls.design)
        cls.rows = []
        for load, arm, slot in m.schedule(cls.design["loads"]):
            ref = cls.refs[str(load)]
            s = ref["arms"][arm]
            stages = {k:dict(calls=n,zero_wall=0,zero_cpu=n,wall_ns=n*100,cpu_ns=0)
                      for k,n in ref["calls"].items()}
            cls.rows.append(dict(slot, source=ref["source"], payload_bytes=ref["payload_bytes"],
                                 outcome=s["outcome"], persisted_bytes=s["persisted_bytes"],
                                 stages=stages, cpu_ns=32000000, boot_cpu_ns=32000000,
                                 stream_cpu_ns=0, stream_wall_ns=1000000, elapsed_ns=2000000,
                                 outside_stream_wall_ns=1000000, peak_rss_bytes=2**25,
                                 read_bytes=10000, write_bytes=8000))
        cls.bill = m._pack(cls.design, cls.refs, cls.rows, cls.env)

    def test_price_gate_and_coarse_clocks_are_not_rounded_up(self):
        self.assertTrue(m.verify(json.loads(m._line(self.bill)),LOCK))
        self.assertTrue(self.bill["all_loads_and_cpu_pairs"])
        x = self.bill["clock_check"]
        self.assertEqual(x["observed_cpu_gcd_ns"],32000000)
        self.assertEqual(x["stage_calls"], x["zero_cpu"])
        row = self.bill["costs"]["0"]["arms"]["three"]["runs"][0]
        self.assertAlmostEqual(row["units"],.002*(1+2**25/2**30)+8000/2**30)
        self.assertEqual(row["stream_cpu_ns"],0)

    def test_single_expensive_trial_cannot_be_hidden_in_median(self):
        rows = deepcopy(self.rows)
        rows[0]["elapsed_ns"] += 1
        rows[0]["outside_stream_wall_ns"] += 1
        ledger = m._pack(self.design,self.refs,rows,self.env)
        self.assertTrue(m.verify(ledger,LOCK))
        self.assertFalse(ledger["all_loads_pass"])
        self.assertFalse(any(ledger["costs"]["0"]["paired_cost_pass"].values()))

    def test_every_pair_cpu_is_additional_to_original_median_rule(self):
        rows = deepcopy(self.rows)
        rows[0]["cpu_ns"] *= 2
        ledger = m._pack(self.design,self.refs,rows,self.env)
        self.assertTrue(ledger["all_loads_pass"])
        self.assertFalse(ledger["all_loads_and_cpu_pairs"])

    def test_zero_missing_and_excessive_process_budgets_block(self):
        for name, value in (("peak_rss_bytes",513<<20),("read_bytes",None),("write_bytes",0),
                            ("peak_rss_bytes",None),("write_bytes",65<<20)):
            rows = deepcopy(self.rows)
            rows[2][name] = value
            bill = m._pack(self.design,self.refs,rows,self.env)
            self.assertFalse(bill["all_loads_pass"])
            self.assertTrue(m.verify(bill,LOCK))

    def test_strict_replay_rejects_forged_ledger_even_with_new_receipt(self):
        def row(b):
            return b["costs"]["0"]["arms"]["three"]["runs"][0]
        for mutate in (
            lambda b: row(b).update(position=1),
            lambda b: row(b).update(serial=True),
            lambda b: row(b).update(source="x"),
            lambda b: row(b).update(outcome="x"),
            lambda b: row(b).update(id="duplicate"),
            lambda b: row(b).update(units=0),
            lambda b: row(b).update(elapsed_ns=-1),
            lambda b: row(b).update(outside_stream_wall_ns=0),
            lambda b: row(b).update(boot_cpu_ns=40000000),
            lambda b: row(b)["stages"]["write"].update(calls=1),
            lambda b: row(b)["stages"]["build"].update(cpu_ns=1),
            lambda b: row(b)["stages"]["lookup"].update(zero_cpu=-1),
            lambda b: row(b)["stages"]["decide"].update(wall_ns=2000000),
            lambda b: b["costs"]["0"]["arms"]["fast"]["runs"].pop(),
            lambda b: b["inputs_and_outputs"]["0"]["arms"]["three"]["work"].update(payloads=0),
            lambda b: b["clock_check"].update(stage_calls=0),
            lambda b: b["costs"]["0"].update(strict_cost=False),
            lambda b: b["environment"].update(threads=8),
            lambda b: b.update(status="PASS"),
            lambda b: b.update(forged=True),
        ):
            bill = deepcopy(self.bill)
            mutate(bill)
            with self.assertRaises(ValueError):
                m.verify(seal(bill),LOCK)
        with self.assertRaises(ValueError):
            m.verify(self.bill,"b"*40)
        with self.assertRaises(ValueError):
            m.verify(self.bill,LOCK,fresh=True)

    def test_real_development_child_accumulates_repeated_calls(self):
        _, arm, slot = next(m.schedule([0]))
        row = m._spawn(self.payloads[0],arm,slot["id"])
        m._validate(dict(row,**slot),slot,self.refs["0"],arm)
        self.assertEqual(row["stages"]["build"]["calls"],2)
        self.assertEqual(row["stages"]["lookup"]["calls"],34)
        self.assertEqual(row["stages"]["write"]["calls"],104)
        self.assertEqual(row["stages"]["withdraw"]["calls"],4)
