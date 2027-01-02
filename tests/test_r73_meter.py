"""R73 pilot receipts and three synthetic withdrawal boundary tests."""
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless
from unittest.mock import patch

from research.round73 import meter as m, store as s


LOCK = "a"*40


@skipUnless(find_spec("psutil"),"R73 subprocess accounting requires psutil")
class MeterTests(TestCase):
    @classmethod
    def setUpClass(cls):
        # The formal panel is never run by this suite.
        cls.bill = m.measure(LOCK)

    def test_one_run_per_development_seed_and_oracle_verification(self):
        b = json.loads(m._encode(self.bill))
        self.assertEqual([row["seed"] for row in b["rows"]],list(s.DEV))
        self.assertEqual(b["all_process_cost"],"BLOCKED")
        with patch.object(m,"_spawn",side_effect=AssertionError),\
             patch.object(s,"run",side_effect=AssertionError),\
             patch.object(s,"Store",side_effect=AssertionError):
            self.assertTrue(m.verify(b,LOCK))
        with patch.object(s,"run",side_effect=[row["result"] for row in b["rows"]]) as only:
            expected = s.report()
            self.assertEqual([x.args[0] for x in only.call_args_list],list(s.DEV))
        self.assertEqual(b["report"],expected)
        self.assertEqual(b["report_sha256"],sha256(m._encode(expected)+b"\n").hexdigest())

    def test_operation_boundaries_counts_and_footprint(self):
        sums = self.bill["summary"]
        parts = sums["stage_totals"]
        self.assertEqual(parts["rejected"]["raised"],9)
        self.assertEqual(parts["retry"]["calls"],6)
        self.assertEqual(parts["withdraw"]["calls"],3)
        self.assertEqual(parts["crash_before"]["calls"],3)
        self.assertEqual(parts["crash_after"]["calls"],3)
        self.assertEqual(parts["checkpoint"]["calls"],6)
        sizes = [c[4] for row in self.bill["rows"] for c in row["calls"]]
        peak = max(sum(y or 0 for y in x) for x in sizes)
        self.assertEqual(peak,sums["largest_coexisting_sum"])
        self.assertLessEqual(peak,sum(sums["largest_sampled_files"].values()))
        for i,name in enumerate(m.FILES):
            self.assertEqual(sums["largest_sampled_files"][name],max(x[i] or 0 for x in sizes))

    def reject(self,fn):
        b = deepcopy(self.bill)
        fn(b,b["rows"][0])
        b["receipt"] = m._hash({k:v for k,v in b.items() if k!="receipt"})
        with self.assertRaises(ValueError):
            m.verify(b,LOCK)

    def test_resealed_selection_and_clock_corruption(self):
        self.reject(lambda b,r:b["rows"].pop())
        self.reject(lambda b,r:b["rows"].__setitem__(1,r))
        self.reject(lambda b,r:r.update(seed=73002))
        self.reject(lambda b,r:r.update(id="reindexed"))
        self.reject(lambda b,r:r.update(read_bytes=False))
        self.reject(lambda b,r:r.update(peak_rss_bytes=-1))
        self.reject(lambda b,r:r.update(elapsed_ns=r["run_wall_ns"]-1))
        self.reject(lambda b,r:r.update(worker_cpu_ns=-1))
        self.reject(lambda b,r:r["calls"][0].__setitem__(1,r["run_wall_ns"]+1))
        self.reject(lambda b,r:r["calls"].reverse())
        self.reject(lambda b,r:r["calls"].pop())
        self.reject(lambda b,r:r["calls"][0].__setitem__(3,True))
        self.reject(lambda b,r:r["calls"][0][4].__setitem__(3,8192))
        self.reject(lambda b,r:r["calls"][0][4].__setitem__(0,None))

    def test_resealed_oracle_and_report_corruption(self):
        def edit(r,key):
            if key=="withdraw":
                r["result"]["committed"][key] += 1
            elif key=="marker":
                r["result"]["visibility"]["checkpoint"]["old"] = 0
            else:
                r["result"][key] = 1
            r["result_sha256"] = m._hash(r["result"])
        for field in ("withdraw","marker","squared_loss","cleaned","max_ticks"):
            self.reject(lambda b,r:edit(r,field))
        self.reject(lambda b,r:r.update(input="b"*64))
        self.reject(lambda b,r:r.update(answers="b"*64))
        self.reject(lambda b,r:b["summary"]["worker_totals"].update(write_count=0))
        self.reject(lambda b,r:b["environment"].update(wall_resolution_ns=0))
        self.reject(lambda b,r:b["design"].update(workers_per_seed=2))
        self.reject(lambda b,r:b.update(all_process_cost="PASS"))
        self.reject(lambda b,r:b["report"].update(status="PASS"))
        with self.assertRaises(ValueError):
            m.verify(self.bill,"b"*40)
        with self.assertRaises(ValueError):
            m.verify(self.bill,LOCK,fresh=True)

    def test_missing_counters_and_unresolved_durations(self):
        for value in (None,0):
            b = deepcopy(self.bill)
            b["rows"][0].update(read_bytes=value)
            for row in b["rows"]:
                for sample in row["calls"]:
                    sample[2] = 0
            amended = m._pack(b["design"],b["rows"],b["environment"])
            sums = amended["summary"]
            self.assertFalse(sums["required_worker_counters"])
            if value is None:
                self.assertIsNone(sums["worker_totals"]["read_bytes"])
            for totals in sums["stage_totals"].values():
                self.assertEqual(totals["calls"],totals["zero_cpu"])
            self.assertEqual(amended["all_process_cost"],"BLOCKED")

    def test_exclusive_abort_and_no_replacement(self):
        with TemporaryDirectory(prefix="r73-test-") as temp,\
             patch.object(m,"_spawn",side_effect=RuntimeError("no trial")) as worker:
            p = Path(temp)/"audit.json"
            with self.assertRaises(ValueError):
                m.measure(LOCK,fresh=True)
            for lock in ("a"*39,"A"*40,"?"*40):
                with self.assertRaises(ValueError):
                    m.measure(lock,p)
            worker.assert_not_called()
            with self.assertRaises(RuntimeError):
                m.measure(LOCK,p)
            worker.assert_called_once_with("r73-00-73001",73001)
            before = p.read_bytes()
            self.assertTrue(json.loads(before)["aborted"])
            with self.assertRaises(ValueError):
                m.verify(json.loads(before),LOCK)
            with self.assertRaises(FileExistsError):
                m.measure(LOCK,p)
            self.assertEqual(before,p.read_bytes())
            self.assertEqual(worker.call_count,1)

    def test_write_reuses_no_existing_file(self):
        with TemporaryDirectory(prefix="r73-test-") as temp,\
             patch.object(m,"_spawn",side_effect=deepcopy(self.bill["rows"])):
            p = Path(temp)/"receipt.json"
            b = m.measure(LOCK,p)
            self.assertEqual(p.read_bytes(),m._encode(b)+b"\n")
            self.assertTrue(m.verify(json.loads(p.read_bytes()),LOCK))


def twin(bit,prior_queries):
    """All evidence other than the withdrawn bit is identical."""
    with s.Store() as db:
        for j in range(6):
            db.apply(s.Event(0,j+1,0,"put",j,1,s.K,bit if j==0 else j%2))
        reads = [db.apply(s.Event(0,7+h,1+h*s.TTL,"query",key=s.K))
                 for h in range(prior_queries)]
        revoke = db.apply(s.Event(0,7+prior_queries,8,"withdraw",0,2))
        db.reopen()
        after = db.apply(s.Event(0,8+prior_queries,9,"query",key=s.K))
        _,sources,_,cache = db.state()
        return reads,revoke,after,sources,cache


class DependencyTests(TestCase):
    def test_ttl_drops_cached_offer_not_authority_to_use_the_source(self):
        a,b = (twin(bit,2) for bit in (0,1))
        for prior,_,after,_,_ in (a,b):
            self.assertEqual([x.access for x in prior],["cold","expired"])
            self.assertEqual(after.access,"cold")
        self.assertNotEqual(a[0][-1].p,b[0][-1].p)
        self.assertEqual(a[-2:],b[-2:])

    def test_matched_balance_invariance_and_realized_path_dependence(self):
        # With no pre-withdrawal reads neither twin paid different prices.
        self.assertEqual(twin(0,0),twin(1,0))
        a,b = (twin(bit,2) for bit in (0,1))
        self.assertEqual(a[-2:],b[-2:])  # sources, reference and offer
        self.assertNotEqual(a[1].remaining,b[1].remaining)
        self.assertNotEqual(a[2].p,b[2].p)
        q,offer = a[-1][0][-2:]
        for _,revoke,after,_,_ in (a,b):
            self.assertEqual((after.p,after.remaining),s.r.admit(q,offer,revoke.remaining))
        self.assertAlmostEqual(a[2].p-b[2].p,.00360081103700477,places=12)

    def test_old_wal_reader_survives_revocation_until_read_transaction_ends(self):
        with s.Store() as db:
            db.apply(s.Event(0,1,0,"put",0,1,s.K,1))
            reader = s._connect(db.live)
            try:
                sql = "SELECT y FROM source WHERE i=0 AND s=0"
                reader.execute("BEGIN")
                self.assertEqual(reader.execute(sql).fetchone(),(1,))
                db.apply(s.Event(0,2,1,"withdraw",0,2))
                self.assertEqual(db.db.execute(sql).fetchone(),(None,))
                self.assertEqual(reader.execute(sql).fetchone(),(1,))
                reader.execute("COMMIT")
                self.assertEqual(reader.execute(sql).fetchone(),(None,))
            finally:
                reader.close()
