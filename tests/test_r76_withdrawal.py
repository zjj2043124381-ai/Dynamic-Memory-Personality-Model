"""R76. Synthetic-only checks. No registered stress-seed run."""
from fractions import Fraction
from itertools import product
from math import ceil
from unittest import TestCase
from unittest.mock import patch

from research.round73 import store as sql
from research.round76 import policy as p, replay, evaluate as e, develop


def challenge(n=2):
    h = tuple((p.K, y) for y in (1, 0, 1, 0, 1))
    return p.Case(h, (p.K,)*n, (p.K,)*8, 1, (0, 1)*4)


def play(case, arm):
    return p.execute(arm, *p.prepare(case), len(case.history))


class ExpenditureTests(TestCase):
    def test_all_small_headroom_triples_and_max_common_release(self):
        # Model-independent exhaustive proof check on a 0...8 toy ledger.
        for paid in product(range(9), repeat=3):
            left = [8-x for x in paid]
            legal = [a for a in range(9) if all(x+a <= 8 for x in paid)]
            self.assertEqual(max(legal), min(left))
            self.assertEqual(all(x+max(legal) == 8 for x in paid), len(set(paid)) == 1)
            self.assertEqual(left[0] in legal, paid[0] == max(paid))

    def test_first_response_and_later_behavior_not_equivalent(self):
        case = challenge()._replace(history=tuple((p.K, y) for y in (1, 0, 0, 0, 0)))
        paths = play(case, "spend")
        self.assertEqual(len(set(a.future[0].p for a in paths)), 1)
        self.assertGreater(len(set(tuple(x.p for x in a.future) for a in paths)), 1)
        balances = [x.release for x in paths]
        self.assertGreater(balances[1], balances[0])
        self.assertGreater(balances[0], balances[2])
        repaired = play(case, "repair")
        self.assertEqual([x.release for x in repaired], [balances[0], balances[0], balances[2]])
        self.assertEqual({x.release for x in play(case, "common")}, {min(balances)})

    def test_no_refund_versus_overwriting_with_clean_balance(self):
        c = challenge()
        raw = play(c, "spend")
        self.assertAlmostEqual(raw[1].future[0].p-raw[2].future[0].p,
                               .00360081103700477, places=12)
        for arm in ("common", "repair", "refund"):
            self.assertEqual([x.prefix for x in raw], [x.prefix for x in play(c, arm)])
        self.assertTrue(any(z.future[-1].paid > p.B for z in play(c, "refund")))
        for arm in set(p.ARMS)-{"refund"}:
            for z in play(c, arm):
                self.assertLessEqual(z.release, p.end(z.prefix)[0])
                self.assertLessEqual(z.future[-1].paid, p.B)

    def test_independent_prices_and_replay_no_original_gate(self):
        c = challenge()
        paths = play(c, "personal")
        with patch.object(p.r, "admit", side_effect=AssertionError),\
             patch.object(p.r, "charge", side_effect=AssertionError),\
             patch.object(p, "prepare", side_effect=AssertionError),\
             patch.object(p, "execute", side_effect=AssertionError):
            self.assertTrue(replay.check(c, "personal", paths))
        for x, q in product((0., .27, .999, 1.), repeat=2):
            exact = max((Fraction(x)-y)**2 - (Fraction(q)-y)**2 for y in (0, 1))
            self.assertEqual(replay.price(x, q), ceil(p.r.SCALE*exact))

    def test_replay_rejects_tampering(self):
        c = challenge()
        paths = play(c, "escrow")
        a, b, d = paths
        z = b.future[0]
        for fake in (z._replace(p=.99), z._replace(debit=True), z._replace(paid=0),
                     z._replace(balance=z.balance+1), z._replace(cap=z.cap-1)):
            amended = b._replace(future=(fake,)+b.future[1:])
            with self.assertRaises(ValueError):
                replay.check(c, "escrow", (a, amended, d))
        with self.assertRaises(ValueError):
            replay.check(c, "escrow", (a, b._replace(release=b.release+1), d))

    def test_independent_arm_replay_and_tiny_sparse_prior(self):
        for case in p.panel(76001):
            for arm in p.ARMS:
                x = play(case, arm)
                self.assertTrue(replay.check(case, arm, x))
                for b in range(3):
                    self.assertEqual(develop.single(arm, case, b), x[b])
                if arm in ("fixed", "appointment", "personal", "common", "escrow", "renew"):
                    for b in (1, 2):
                        self.assertEqual(x[0].release, x[b].release)
                        self.assertEqual([q[:4] for q in x[0].future], [q[:4] for q in x[b].future])

    def test_no_label_or_length_lookahead(self):
        c = challenge()
        for arm in p.ARMS:
            a, b, d = play(c, arm)
            self.assertEqual((a, b, d), play(c._replace(labels=()), arm))
            other = c._replace(future=c.future+(p.life.UNSEEN,)*8, reauthorize=0)
            for one, two in zip((a, b, d), play(other, arm), strict=True):
                self.assertEqual(one.prefix, two.prefix)
                self.assertEqual(one.release, two.release)
                self.assertEqual(one.future[:4], two.future[:4])

    def test_unknown_key_cost_and_adaptive_clock_counterexample(self):
        c = challenge(4)._replace(prefix=(p.life.UNSEEN,)*4)
        a = play(c, "fixed")[0]
        self.assertEqual((a.release, a.prefix[-1].paid), (0, 0))
        self.assertEqual(play(c, "appointment")[0].release, p.B)
        # If prior outputs determine the next key, the shared-clock
        # assumption fails even when the clock rule uses public keys only.
        z = challenge(1)
        a, b = play(z, "personal")[1:]
        self.assertNotEqual(a.prefix[0].p, b.prefix[0].p)
        gate = (a.prefix[0].p+b.prefix[0].p)/2
        def respond(x):
            next_key = p.K if x.prefix[0].p > gate else p.life.UNSEEN
            return z._replace(prefix=z.prefix+(next_key,))
        self.assertNotEqual(play(respond(a), "personal")[1].release,
                            play(respond(b), "personal")[2].release)

    def test_exhaustive_old_bit_curve_and_recovery(self):
        b = e.evaluate(p.lattice())
        self.assertEqual(b["blocks"], 160)
        self.assertEqual([r["spend"][3] for r in b["by_prior_reads"].values()],
                         [0, 6, 16, 20, 10])
        self.assertEqual([r["spend"][1] for r in b["by_prior_reads"].values()],
                         [0, 31, 31, 25, 15])
        c = b["counts"]
        self.assertEqual(c["spend"]["people"], 320)
        self.assertEqual(c["spend"]["any_prediction_diff"], 193)
        self.assertEqual(c["repair"]["any_prediction_diff"], 91)
        self.assertEqual(c["refund"]["any_excess"], 91)
        self.assertEqual(c["common"]["any_prediction_diff"], 0)
        self.assertGreater(c["common"]["true_remaining_diff"], 0)
        self.assertLess(c["common"]["acted"], c["spend"]["acted"])

    def test_truncated_support_and_private_history_are_not_public(self):
        # Removing a feasible high-debit branch from the certificate
        # can produce an illegal common release.
        z = challenge()
        paths = play(z, "spend")
        truncated = min(t.release for t in paths[:2])
        self.assertGreater(truncated, paths[2].release)
        # Crossing the short-history boundary with the restricted bit
        # would leak source membership into the reservation rule.
        c = z._replace(history=z.history[:4])
        x, y = p.prepare(c)
        expected = p.execute("personal", x, y, 4)
        contaminated = p.execute("personal", x, y, 5)
        self.assertNotEqual(expected[0].release, contaminated[1].release)

    def test_monotone_revision_cannot_reload_risk(self):
        c = challenge(7)
        x, y = p.prepare(c)
        for z in p.execute("renew", x, y, len(c.history)):
            self.assertEqual(z.release, 3*p.B//4)
            self.assertLessEqual(sum(a.debit for a in z.prefix), p.B//4)
            for epoch in (1, 2, 3):
                group = [a for a, row in zip(z.future, y) if row.epoch == epoch]
                self.assertEqual(group[0].cap, p.B//4)
                self.assertLessEqual(sum(a.debit for a in group), p.B//4)
                self.assertLessEqual(group[-1].balance, group[0].balance)
        for invalid in (y[:-1]+(y[0],), (y[0]._replace(epoch=4),), (y[0]._replace(epoch=0),)):
            with self.assertRaises(ValueError):
                p.execute("renew", x, invalid, len(c.history))

    def test_bad_inputs_and_unsupported_seed(self):
        with self.assertRaises(ValueError):
            list(p.panel(77001))
        with self.assertRaises(ValueError):
            e.report(fresh=1)
        with self.assertRaises(ValueError):
            e.evaluate([])
        with self.assertRaises(ValueError):
            play(challenge(), "unsupported")
        with self.assertRaises(ValueError):
            e.evaluate([challenge()._replace(labels=(1,))])


class SQLiteBoundaries(TestCase):
    def test_expiry_withdrawal_old_reader_reauthorization_and_backup(self):
        # Only the existing ephemeral R73 synthetic database is used.
        # This is the R73 spend path, not persistence evidence for all arms.
        with sql.Store() as db:
            c = challenge()
            for j, (key, bit) in enumerate(p.before(c, p.ONE)):
                db.apply(sql.Event(0, j+1, 0, "put", j, 1, key, bit))
            ask = sql.Event(0, 7, 1, "query", key=p.K)
            initial = db.apply(ask)
            later = db.apply(ask._replace(seq=8, tick=4))
            self.assertEqual((initial.access, later.access), ("cold", "expired"))
            db.save_old()
            reader = sql._connect(db.live)
            try:
                query = "SELECT y FROM source WHERE i=0 AND s=0"
                reader.execute("BEGIN")
                self.assertEqual(reader.execute(query).fetchone(), (1,))
                w = db.apply(sql.Event(0, 9, 5, "withdraw", 0, 2))
                self.assertEqual(reader.execute(query).fetchone(), (1,))
                self.assertEqual(db.db.execute(query).fetchone(), (None,))
                reader.execute("COMMIT")
                self.assertEqual(reader.execute(query).fetchone(), (None,))
            finally:
                reader.close()
            self.assertEqual(w.remaining, later.remaining)
            self.assertIsNone(db.apply(ask).p)
            db.reopen()
            original = play(c, "spend")[p.ONE]
            self.assertEqual(w.remaining, original.release)
            self.assertEqual(db.apply(ask._replace(seq=10, tick=6)).p, original.future[0].p)
            stale = db.old_event(0, 0, 11, 7)
            self.assertEqual(db.apply(stale).status, "ignored")
            self.assertEqual(db.apply(stale._replace(seq=12, kind="put")).status, "ignored")
            new = db.apply(sql.Event(0, 13, 8, "put", 0, 3, p.K, 0))
            self.assertEqual(new.status, "put")
            db.reopen()
            self.assertEqual(db.apply(stale._replace(seq=14, tick=9)).status, "ignored")
            self.assertEqual(db.state()[1][0], (0, 0, 3, p.K, 0))
            self.assertEqual(db.apply(ask._replace(seq=15, tick=10)).access, "cold")
        self.assertFalse(db.root.exists())
