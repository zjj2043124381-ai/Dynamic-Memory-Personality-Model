"""SQLite fault injection in isolated ephemeral synthetic stores only."""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from math import ceil
from threading import Barrier
from unittest import TestCase

from research.round73 import store as s


def start(store):
    for i in range(6):
        store.apply(s.Event(0,i+1,0,"put",i,1,s.K,i%2))


Q = s.Event(0,7,1,"query",key=s.K)


class StoreTests(TestCase):
    def test_real_writer_death_on_both_sides_of_commit(self):
        calls = []
        def observe(stage,fn,*args):
            calls.append(stage)
            return fn(*args)
        out = s.run(73001,observe)
        self.assertTrue(out["cleaned"])
        for stage in ("crash_before","crash_after","withdraw","snapshot"):
            self.assertEqual(calls.count(stage),1)
        self.assertEqual(out["commands"],sum(out["committed"].values()))
        self.assertEqual(out["queries"],9)
        self.assertEqual(out["committed"]["query"],9)
        self.assertEqual(out["committed"]["ignored"],4)
        self.assertEqual(out["operations"]["retry"],2)
        self.assertEqual(out["operations"]["rejected"],3)
        self.assertEqual(out["visibility"]["checkpoint"]["old"],1)
        self.assertLessEqual(out["max_ticks"],s.r.BUDGET)

    def test_simultaneous_identical_delivery_debits_once(self):
        with s.Store() as store:
            start(store)
            barrier = Barrier(2)
            def process(_):
                conn = s._connect(store.live)
                try:
                    barrier.wait(timeout=15)
                    return s._transaction(conn,Q)
                finally:
                    conn.close()
            with ThreadPoolExecutor(max_workers=2) as pool:
                one,two = sorted(pool.map(process,[0,1]),key=lambda x:x.status)
            self.assertEqual((one.status,two.status),("query","retry"))
            self.assertEqual(one.p,two.p)
            self.assertGreater(one.debit,0)
            self.assertEqual(two.debit,0)
            self.assertEqual(one.remaining,two.remaining)
            store.reopen()
            self.assertEqual(len(store.state()[2]),7)
            self.assertEqual(store.apply(Q),two)

    def test_atomic_rollback_of_query_and_reference_change(self):
        with s.Store() as store:
            start(store)
            def fault(point):
                if point=="before":
                    raise RuntimeError("injected pre-commit fault")
            for event in (Q,s.Event(0,8,2,"reference",version=2)):
                before = store.state()
                with self.assertRaises(RuntimeError):
                    s._transaction(store.db,event,fault)
                store.reopen()
                self.assertEqual(before,store.state())
                store.apply(event)
            self.assertIsNone(store.apply(Q).p)

    def test_missing_sequence_clock_reversal_conflict_are_noops(self):
        with s.Store() as store:
            start(store)
            store.apply(Q)
            before = store.state()
            for e in (Q._replace(seq=9),Q._replace(tick=2),Q._replace(seq=8,tick=0),
                      Q._replace(key=s.life.UNSEEN),Q._replace(person=True),Q._replace(seq=0),
                      Q._replace(kind="invalid"),Q._replace(key=(1,2,1,3))):
                with self.assertRaises(ValueError):
                    store.apply(e)
                self.assertEqual(before,store.state())

    def test_nonce_scope_and_targeted_withdrawal(self):
        with s.Store() as store:
            for i in (0,1):
                store.apply(s.Event(i,1,0,"put",1,1,s.K,1))
                store.apply(Q._replace(person=i,seq=2))
            store.apply(s.Event(0,3,2,"withdraw",1,1))
            store.reopen()
            self.assertIsNone(store.apply(Q._replace(seq=2)).p)
            self.assertIsNotNone(store.apply(Q._replace(person=1,seq=2)).p)
            self.assertEqual(store.apply(s.Event(0,4,3,"put",1,1,s.K,1)).status,"ignored")
            self.assertEqual(store.apply(s.Event(0,5,4,"put",1,2,s.K,1)).status,"put")
            self.assertIsNone(store.apply(Q._replace(seq=2)).p)

    def test_cache_expiry_unknown_keys_and_generation_checks(self):
        with s.Store() as store:
            start(store)
            self.assertEqual(store.apply(Q).access,"cold")
            store.reopen()
            self.assertEqual(store.apply(Q._replace(seq=8,tick=3)).access,"hit")
            self.assertEqual(store.apply(Q._replace(seq=9,tick=4)).access,"expired")
            self.assertIsNone(store.apply(Q).p)
            store.db.execute("UPDATE cache SET generation=0,offer=.9")
            self.assertEqual(store.apply(Q._replace(seq=10,tick=4)).access,"miss")
            a = store.apply(Q._replace(seq=11,tick=5,key=s.life.UNSEEN))
            self.assertEqual(a.debit,0)
            self.assertEqual(a.access,"miss")

    def test_balance_survives_refresh_and_price_is_rounded_up(self):
        with s.Store() as store:
            start(store)
            budget = s.r.BUDGET
            for seq in range(7,31):
                if seq%3==0:
                    a = store.apply(s.Event(0,seq,seq,"reference",version=seq))
                    self.assertEqual(a.remaining,budget)
                else:
                    a = store.apply(Q._replace(seq=seq,tick=seq))
                    q = store.state()[3][0][5]
                    gap = max((Fraction(a.p)-y)**2-(Fraction(q)-y)**2 for y in (0,1))
                    self.assertEqual(a.debit,ceil(gap*s.r.SCALE))
                    budget -= a.debit
                    self.assertEqual(a.remaining,budget)
                store.reopen()
                self.assertGreaterEqual(budget,0)
            self.assertLessEqual(budget,1)

    def test_snapshot_has_no_authority_or_budget_reset(self):
        with s.Store() as store:
            start(store)
            store.apply(Q)
            store.save_old()
            a = store.apply(s.Event(0,8,2,"withdraw",0,2))
            old = store.old_event(0,0,9,3)
            for n,e in enumerate((old,old._replace(kind="put"),old._replace(version=6)),9):
                restored = store.apply(e._replace(seq=n))
                self.assertEqual(restored.status,"ignored")
                self.assertEqual(restored.remaining,a.remaining)
                self.assertEqual(store.state()[1][0],(0,0,2,None,None))
            store.reopen()
            marker = s.Event(0,1,0,"put",0,1,s.K,0)
            self.assertEqual(store.visible(marker)["old"],1)
        self.assertFalse(store.root.exists())

    def test_marker_observation_distinct_from_logical_availability(self):
        with s.Store() as store:
            item = s.Event(0,1,0,"put",9,1,s.K,0)
            store.apply(item)
            store.checkpoint()
            self.assertTrue(store.visible(item)["main"])
            store.apply(s.Event(0,2,1,"withdraw",9,2))
            self.assertEqual(store.state()[1],[(0,9,2,None,None)])
            self.assertIsNone(store.db.execute("SELECT token FROM source").fetchone()[0])
            # No universal claim about whether an older WAL page survives.
            self.assertEqual(set(store.visible(item)),{"main","wal","shm","old"})

    def test_cleanup_when_observer_or_experiment_fails(self):
        with self.assertRaises(RuntimeError):
            with s.Store() as store:
                start(store)
                root = store.root
                raise RuntimeError("injected outside transaction")
        self.assertFalse(root.exists())
        for seeds in ((),(73001,73001),(True,)):
            with self.assertRaises(ValueError):
                s.report(seeds)
