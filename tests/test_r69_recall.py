"""R69 development checks. No fresh seeds or private input."""
from collections import Counter
from random import Random
from unittest import TestCase

from research.round69 import recall as r


A = (11, 8, 6)
B = (11, 8, 9)
C = (11, 7, 5)


def query(store, key=A, at=0):
    return store.decide(store.authorize(store.lookup(r.Query(key, at))))


class RecallTests(TestCase):
    def test_repetitions_are_one_vote_and_ties_abstain(self):
        for arm in r.ARMS:
            store = r.Store(arm, 4)
            one = r.Write(10, 1, A, 1)
            self.assertTrue(store.write(one))
            for _ in range(5):
                self.assertFalse(store.write(one))
            self.assertIsNone(query(store).bit)
            self.assertEqual(store.work["payloads"], 0)
            store.write(r.Write(11, 1, A, 0))
            self.assertEqual(query(store).reason, "tie")
            store.write(r.Write(12, 1, A, 1))
            self.assertEqual(query(store).bit, 1)
            self.assertEqual(store.work["payloads"], 5)
            store.write(r.Write(13, 1, A, 0))
            self.assertEqual(query(store).reason, "tie")

    def test_equal_version_tombstone_wins_and_later_correction_reenters(self):
        for arm in r.ARMS:
            store = r.Store(arm, 2)
            for i in range(2):
                store.write(r.Write(i, 1, A, 0))
            self.assertEqual(query(store).bit, 0)
            self.assertTrue(store.withdraw(r.Withdraw(0, 1)))
            self.assertFalse(store.write(r.Write(0, 1, A, 1)))
            self.assertFalse(store.write(r.Write(0, 0, B, 1)))
            self.assertIsNone(query(store).bit)
            self.assertFalse(store.write(r.Write(2, 2, A, 1)))
            self.assertEqual(store.work["over_capacity"], 1)
            for i in range(2):
                self.assertTrue(store.write(r.Write(i, 2, B, 1)))
            self.assertIsNone(query(store).bit)
            self.assertEqual(query(store, B).bit, None if arm == "frequency" else 1)
            self.assertEqual(store.nrefs, 0 if arm == "scan" else 2)

    def test_ttl_is_exclusive_and_denied_payloads_remain_unread(self):
        for arm in r.ARMS:
            store = r.Store(arm, 4)
            for i in range(4):
                store.write(r.Write(i, 1, A, int(i < 2), expires=2, allowed=i < 2))
            self.assertEqual(query(store, at=1).bit, 1)
            self.assertIsNone(query(store, at=2).bit)
            self.assertEqual(store.work["payloads"], 2)
            self.assertEqual(store.work["expired"], 2)
            self.assertEqual(store.work["denied"], 4)
            with self.assertRaises(ValueError):
                query(store, at=1)

    def test_interleaved_withdrawal_and_grant_replay(self):
        s = r.Store("three", 3)
        for i in range(3):
            s.write(r.Write(i, 1, A, 1))
        batch = s.lookup(r.Query(A, 1))
        grant = s.authorize(batch)
        s.withdraw(r.Withdraw(0, 2))
        with self.assertRaises(ValueError):
            s.decide(grant)
        with self.assertRaises(ValueError):
            s.authorize(batch)
        grant = s.authorize(s.lookup(r.Query(A, 2)))
        with self.assertRaises(ValueError):
            s.decide(grant._replace(refs=((1,1),(1,1))))
        self.assertEqual(s.decide(grant).bit, 1)
        with self.assertRaises(ValueError):
            s.decide(grant)
        self.assertEqual(s.work["payloads"], 2)

    def test_alias_crowding_limits_and_head_counts(self):
        initial = tuple(r.Write(i, 1, key, int(key == A))
                        for i,key in enumerate((A,)*3+(B,)*3+(C,)*3))
        wire = r.Wire(9, initial, (r.Query(A, 1),))
        for arm, checks, bit in (("fast",8,1),("one",0,None),("two",6,1),
                                  ("three",3,1),("scan",3,1),("frequency",3,1)):
            trial = r.play(wire, arm)
            self.assertEqual(trial.replies[0].bit, bit)
            self.assertEqual(trial.work.get("checks",0), checks)
            self.assertEqual(trial.work.get("query_heads",0), r.DEPTH[arm])
            self.assertEqual(trial.work.get("scanned_headers",0), 9 if arm=="scan" else 0)
            self.assertEqual(trial.work.get("payloads",0), 0 if arm=="one" else 2 if arm=="fast" else 3)
            self.assertTrue(r.audit(wire, trial))

    def test_recurrent_truncation_can_invert_an_overfull_majority(self):
        initial = tuple(r.Write(i,1,A,int(i<6)) for i in range(11))
        wire = r.Wire(11,initial,(r.Query(A,1),))
        trial = r.play(wire,"fast")
        self.assertEqual(trial.replies[0].bit, 0)
        self.assertEqual(trial.work["evictions"],3)
        self.assertEqual(trial.storage["peak_postings"],8)
        for arm in set(r.ARMS)-{"fast"}:
            full = r.play(wire,arm)
            self.assertEqual(full.replies[0].reason,"overflow")
            self.assertEqual(full.work.get("payloads",0),0)

    def test_invalid_controls(self):
        with self.assertRaises(ValueError):
            r.Store("oracle", 10)
        s = r.Store("scan", 10)
        for item in (r.Write(0,0,A,True),r.Write(0,0,(2,1),1),r.Write(0,-1,A,0),
                     r.Write(0,0,A,1,expires=-1), r.Write(0,0,A,1,allowed=1)):
            with self.assertRaises(ValueError):
                s.write(item)
        for dims in ((0,-1,1), (2,3000,1), (1,0,0)):
            with self.assertRaises(ValueError):
                r.fixture(*dims)
        with self.assertRaises(ValueError):
            r.report(seeds=(69001,69001))

    def test_causal_prefix_and_readout_only(self):
        wire, gold = r.fixture(69001, 64, 2)
        self.assertEqual(len(gold),34)
        self.assertEqual(r.Query._fields,("key","at"))
        stop = len(wire.events)//2
        for arm in r.ARMS:
            r0 = r.play(wire._replace(events=wire.events[:stop]),arm)
            r1 = r.play(wire,arm)
            self.assertEqual(r1.replies[:len(r0.replies)],r0.replies)
            self.assertTrue(r.audit(wire,r1))
        self.assertEqual(wire.initial,r.fixture(69001,0,2)[0].initial)
        self.assertEqual(gold,r.fixture(69001,256,2)[1])

    def test_observer_sees_every_stage_without_truth(self):
        wire,_ = r.fixture(69002,0,1)
        calls = Counter()

        def probe(stage,fn,*args):
            calls[stage] += 1
            return fn(*args)

        self.assertEqual(r.play(wire,"three",probe),r.play(wire,"three"))
        self.assertEqual(set(calls),set(r.STAGES))
        self.assertEqual(calls["build"],1)
        self.assertEqual(calls["withdraw"],2)
        for stage in ("lookup","authorize","decide"):
            self.assertEqual(calls[stage],17)

    def test_independent_audit_rejects_illegal_duplicate_and_tampering(self):
        wire = r.Wire(2,(r.Write(0,1,A,0),r.Write(1,1,A,0)),(r.Query(A,1),))
        run = r.play(wire,"three")
        for refs in (((0,1),(0,1)), ((0,1),(1,2)), ((0,1),(2,1))):
            with self.assertRaises(ValueError):
                r.audit(wire,run._replace(replies=(r.Answer(0,refs,"use"),)))
        with self.assertRaises(ValueError):
            r.audit(wire,run._replace(replies=(run.replies[0]._replace(bit=1),)))
        with self.assertRaises(ValueError):
            r.audit(wire,run._replace(work=dict(run.work,payloads=0)))

    def test_scan_equivalence_under_key_migration_and_tombstones(self):
        rng = Random(69001)
        store = r.Store("three",10)
        scan = r.Store("scan",10)
        for t in range(250):
            source = rng.randrange(10)
            key = rng.choice((A,B,C))
            if rng.randrange(4):
                w = r.Write(source,t,key,rng.randrange(2),t+13)
                self.assertEqual(store.write(w),scan.write(w))
            else:
                drop = r.Withdraw(source,t)
                self.assertEqual(store.withdraw(drop),scan.withdraw(drop))
            a,b = query(store,key,t),query(scan,key,t)
            self.assertEqual((a.bit,a.reason,set(a.voters)), (b.bit,b.reason,set(b.voters)))
            self.assertLessEqual(store.nrefs,len(store.bits))

    def test_rename_sources_and_flip_bits(self):
        wire,_ = r.fixture(69002,16,3)
        def rename(item):
            if isinstance(item,r.Query):
                return item
            other = item._replace(source=item.source ^ 213)
            return other._replace(bit=1-item.bit) if isinstance(item,r.Write) else other
        flipped = r.Wire(wire.capacity,tuple(map(rename,wire.initial)),tuple(map(rename,wire.events)))
        for arm in r.ARMS:
            a = r.play(wire,arm)
            b = r.play(flipped,arm)
            self.assertEqual(a.work,b.work)
            self.assertEqual([x.reason for x in a.replies],[x.reason for x in b.replies])
            self.assertEqual([None if x.bit is None else 1-x.bit for x in a.replies],
                             [x.bit for x in b.replies])

    def test_hand_scoring_and_open_set_boundary(self):
        result = r.report((69001,), (0, 256), profiles=1)
        self.assertEqual(result["release"],"BLOCKED")
        for cell in result["panels"].values():
            x = cell["three"]
            self.assertEqual(x["counts"]["queries"],17)
            self.assertEqual(x["counts"]["correct"],8)
            self.assertEqual(x["counts"]["wrong"],1)
            self.assertEqual(x["counts"]["substitution"],1)
            self.assertEqual(x["counts"]["miss"],1)
            self.assertEqual(x["counts"]["safe_refusal"],6)
            self.assertEqual(x["correct_use_rate"],.8)
            self.assertEqual(x["error_per_use"],.2)
            self.assertAlmostEqual(x["excess_tail5"],x["brier"]-.25)
            self.assertEqual(x["operations"]["payloads"],33)
            self.assertEqual(x["cases"]["aba"],{"correct":1})
            self.assertEqual(x["cases"]["withdrawn"],{"safe_refusal":1})
            self.assertEqual(x["cases"]["corrected"],{"correct":1})
            self.assertEqual(x["cases"]["hidden_substitute"],{"substitution":1})
            self.assertEqual(x["cases"]["crowded"],{"miss":1})
