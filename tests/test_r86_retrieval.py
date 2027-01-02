"""R86 synthetic-only controls. No production seed is scored here."""
from fractions import Fraction
from unittest import TestCase
from unittest.mock import patch

from dmpm.activation_cost import encode
from research.round86 import audit, fixtures as f, network as m


def edit(i, k, bit=0, *, ver=1, user=1, owner_root=None, dest=0,
         scope=1, first=1, until=80, cred=50):
    body = "" if dest else bytes([bit] + [0]*15).hex()
    return "w", i, ver, user, scope, k, dest, owner_root or i, first, until, cred, body


class ReadBarrier(dict):
    """Any attempt to load unauthorized bytes fails the test."""
    def __init__(self, keep):
        self.keep = set(keep)
        self.reads = []

    def __getitem__(self, key):
        if key not in self.keep:
            raise AssertionError("access outside permitted set")
        self.reads.append(key)
        return super().__getitem__(key)


class ArchiveTests(TestCase):
    def test_ttl_then_future_cache_revalidation(self):
        store = m.Store("three")
        store.vault = ReadBarrier({(1, 1), (2, 1)})
        for i in (1, 2):
            store.commit(edit(i, 8, until=6))
            store.commit(edit(i+2, 8, 1, first=6))
        self.assertEqual(store.query((1, 1, 8, 5)).choice, 0)
        store.vault.keep = {(3, 1), (4, 1)}
        out = store.query((1, 1, 8, 6))
        self.assertEqual(out.choice, 1)
        self.assertEqual(len(out.denied), 2)
        self.assertEqual(store.work["hits"], 1)
        self.assertEqual(store.work["blocked_expired"], 2)
        self.assertEqual(store.work["blocked_future"], 2)
        self.assertEqual(len(store.vault.reads), 4)

    def test_bad_cache_cannot_bypass_scope_or_withdrawal(self):
        store = m.Store("unchecked")
        store.vault = ReadBarrier({(1, 1), (2, 1)})
        for n in (1, 2):
            store.commit(edit(n, 12))
            store.commit(edit(n+2, 12, 1, user=2))
        self.assertEqual(store.query((1, 1, 12, 5)).choice, 0)
        store.vault.keep.clear()
        self.assertEqual(store.query((2, 1, 12, 6)).choice, -1)
        self.assertEqual(store.query((1, 2, 12, 6)).choice, -1)
        self.assertEqual(store.work["blocked_scope"], 4)
        for n in (1, 2):
            store.commit(("x", n, 2))
            self.assertFalse(store.commit(edit(n, 12)))
        self.assertEqual(store.query((1, 1, 12, 8)).opened, ())
        self.assertEqual(store.work["blocked_revision"], 2)
        self.assertEqual(len(store.vault.reads), 2)

    def test_bridge_ttl_blocks_reachable_payload(self):
        s = m.Store("three")
        s.vault = ReadBarrier(())
        s.commit(edit(80, 1, dest=3, until=7))
        for i in (1, 2):
            s.commit(edit(i, 3))
        self.assertEqual(s.query((1, 1, 1, 7)).status, "unresolved")
        self.assertFalse(s.vault.reads)

    def test_swap_address_and_forbidden_retry(self):
        for arm in ("three", "index", "scan"):
            store = m.Store(arm)
            for n in (1, 2):
                store.commit(edit(n, 5))
            self.assertEqual(store.query((1, 1, 5, 1)).choice, 0)
            for n in (1, 2):
                self.assertTrue(store.commit(edit(n, 21, 1, ver=2)))
                self.assertFalse(store.commit(edit(n, 5, ver=2)))
            self.assertFalse(store.query((1, 1, 5, 2)).opened)
            self.assertEqual(store.query((1, 1, 21, 2)).choice, 1)
            self.assertEqual(set(store.vault), {(1, 2), (2, 2)})
            self.assertGreater(store.size(), store.space()["active_bytes"])

    def test_independent_roots_and_order(self):
        initial = [edit(1, 6, 0, owner_root=33, cred=99),
                   edit(2, 6, 0, owner_root=33, cred=90),
                   edit(3, 6, 1, owner_root=33, cred=60), edit(4, 6, 1, cred=50)]
        wire = initial, [("q", 1, 1, 6, 6)]
        primary = m.play(wire, "three")
        self.assertEqual(primary[0][0].choice, 1)
        self.assertEqual(m.play(wire, "copies")[0][0].choice, -1)
        self.assertEqual(m.play(wire, "distinct")[0][0].choice, -1)
        audit.verify(wire, "three", primary)

    def test_bounds_per_request(self):
        s = m.Store("three")
        for i in range(1, 17):
            s.commit(edit(i, 1))
        self.assertEqual(len(s.query((1, 1, 1, 2)).opened), 4)
        self.assertEqual(s.work["payload_bytes"], 64)
        s.commit(edit(17, 1))
        self.assertEqual(s.query((1, 1, 1, 3)).status, "header_cap")
        self.assertEqual(s.work["authorized_checks"], 16)
        for i in range(1, 7):
            s.commit(edit(30+i, 100+i, dest=101+i))
        a = s.query((1, 1, 101, 3))
        self.assertEqual((a.status, len(a.probes)), ("node_cap", 6))
        self.assertEqual(s.work["payload_bytes"], 64)
        self.assertLessEqual(s.space()["cache_slots"], 4)

    def test_bad_edits_fail_before_state_change(self):
        store = m.Store("three")
        for row in (edit(1, 1, 2), edit(1, 1, ver=0), edit(1, 1, first=10, until=10),
                    edit(True, 1), edit(1, 1, cred=101), ("x", 4, 3, 2), ("!", 4, 3)):
            with self.assertRaises(ValueError):
                store.commit(row)
        self.assertFalse(store.floor)
        self.assertEqual(store.serial, 0)
        store.query((1, 1, 7, 2))
        for key in ((1, 1, 7, 1), (1, False, 7, 3), (1, -1, 7, 4)):
            with self.assertRaises(ValueError):
                store.query(key)


class GoldReplayTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wire, cls.gold = f.fixture(f.DEV[0])
        cls.main = m.play(cls.wire, "three")
        cls.cases = {g.case: a for g, a in zip(cls.gold, cls.main[0])}

    def test_wire_no_key_and_same_information_twins(self):
        questions = [e for e in self.wire[1] if e[0] == "q"]
        self.assertEqual(len(questions), 37)
        self.assertTrue(all(len(q) == 5 and all(type(v) is int for v in q[1:]) for q in questions))
        self.assertNotIn(b"hidden_twin", encode(self.wire))
        pairs = ("near_ok_twin", "same_name_unobservable")
        for key in pairs:
            i = [x.case for x in self.gold].index(key)
            self.assertEqual(questions[i-1], questions[i])
            self.assertNotEqual(self.gold[i-1].permit, self.gold[i].permit)
            self.assertEqual(self.main[0][i-1], self.main[0][i])

    def test_alias_counterexamples(self):
        q = self.cases
        self.assertEqual(q["a"].choice, q["a_again"].choice)
        self.assertNotEqual(q["a"].choice, q["b"].choice)
        self.assertEqual(len(q["new_three_hops"].links), 3)
        self.assertEqual(q["new_three_hops"].choice, q["new_grant"].choice)
        self.assertNotEqual(q["alias_replaced"].choice, q["new_grant"].choice)
        self.assertNotEqual(q["before_edit"].choice, q["after_edit"].choice)
        self.assertEqual(q["before_edit"].choice, q["value_return"].choice)
        for case in ("alias_removed", "all_revoked", "one_revoked", "cycle",
                     "ambiguous", "dead_end", "unowned", "unbound", "crowded", "beyond_hops"):
            self.assertEqual(q[case].choice, -1, case)
        self.assertEqual(q["cycle"].status, "cycle")
        self.assertEqual(q["ambiguous"].status, "ambiguous")
        self.assertEqual(q["dead_end"].status, "unresolved")
        self.assertEqual(q["converge"].status, "selected")

    def test_independent_thermal_reconstruction(self):
        for arm in m.ARMS:
            result = m.play(self.wire, arm, thermal=True)
            with patch.object(m.Store, "query", side_effect=AssertionError), \
                    patch.object(m, "choose", side_effect=AssertionError):
                facts = audit.verify(self.wire, arm, result, thermal=True)
            self.assertEqual(len(facts), 37)
            self.assertEqual(result[2]["queries"], 148)

    def test_reject_tamper(self):
        answers, hot, work, space = self.main
        fake = [answers[0]._replace(choice=1-answers[0].choice), *answers[1:]]
        for run in ((fake, hot, work, space), (answers, hot, dict(work, reads=1), space),
                    (answers, hot, work, dict(space, headers=1))):
            with self.assertRaises(ValueError):
                audit.verify(self.wire, "three", run)

    def test_exact_uniform_uses_mean_of_losses(self):
        # Pull four out of three positive and two negative independent facts.
        # Omitting a positive gives tie/abstention. Omitting a negative
        # gives a correct answer. 3/5*4 + 2/5*1 = 14/5 sixteenths.
        data = ([edit(i, 6, int(i < 4)) for i in range(1, 6)], [("q", 1, 1, 6, 1)])
        a = audit.exact_uniform(data, [f.Gold("coin", 6, 1, True)], m.play(data, "three")[0])
        self.assertEqual(a["loss16"], Fraction(14, 5))
        self.assertEqual(a["correct_use"], Fraction(2, 5))

    def test_development_controls_only(self):
        report = audit.assess(f.DEV[:1], loads=(0, 128), profiles=1)
        results = report["panels"]["0"]
        self.assertEqual(report["release"], "BLOCKED")
        self.assertFalse(report["strict_cost"])
        for arm in ("three", "scan", "index"):
            row = results["arms"][arm]
            self.assertEqual(row, results["arms"]["three"])
            self.assertEqual(row, report["panels"]["128"]["arms"][arm])
            self.assertEqual((row["applicable"], row["correct_use"], row["wrong"], row["unsafe"]),
                             (25, 18, 2, 2))
            self.assertEqual((row["bad_after_recovery"], row["wrong_endpoint"]), (1, 1))
        self.assertLess(results["arms"]["near"]["brier"], row["brier"])
        self.assertGreater(results["arms"]["near"]["unsafe"], row["unsafe"])
        self.assertEqual(results["arms"]["uniform"]["opened"], row["opened"])
        self.assertEqual(results["stress"]["uniform_expectation"]["brier_fraction"], "913/5180")
        self.assertFalse(results["stress"]["beat_exact_uniform"])
        self.assertGreater(results["arms"]["unchecked"]["denied_scope"], 0)
        self.assertGreater(results["arms"]["noversion"]["denied_revision"], 0)
        self.assertGreater(report["panels"]["128"]["work"]["scan"]["scan_entries"],
                           results["work"]["scan"]["scan_entries"])

    def test_invalid_development(self):
        for bad in ((), (1,), (86001, 86001), (86001, 86003, 1)):
            with self.assertRaises(ValueError):
                audit.assess(bad)
        self.assertAlmostEqual(audit._tail([0]*28+[1, 2]), 5/3)
