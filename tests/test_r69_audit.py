"""Ordered, synthetic and developer-only fixtures for the independent proof."""
from unittest import TestCase

from research.round69 import audit as a, recall as r


A = (7, 2, 1)
B = (7, 2, 3)


def wire(events, n=20):
    return r.Wire(n, (r.Write(1, 1, A, 1), r.Write(2, 1, A, 1)), tuple(events))


class ProofTests(TestCase):
    def test_same_version_tombstone_dominates_until_new_permission(self):
        x = wire([r.Query(A, 1), r.Withdraw(1, 1), r.Write(1, 1, A, 1),
                  r.Query(A, 1), r.Write(1, 2, A, 1, allowed=False),
                  r.Query(A, 2), r.Write(1, 3, A, 1, expires=4),
                  r.Query(A, 3), r.Query(A, 4)])
        self.assertEqual([p.decision for p in a.proofs(x, "three")], [1, None, None, 1, None])
        for arm in r.ARMS:
            a.verify(x, arm, r.play(x, arm))

    def test_prefix_only_future_replacement_cannot_leak(self):
        class Poison:
            def __iter__(self):
                yield r.Query(A, 1)
                raise AssertionError("future consumed")
        prefix = wire([])._replace(events=Poison())
        self.assertEqual(next(a.proofs(prefix, "three")).decision, 1)
        x = wire([r.Query(A, 1), r.Write(1, 2, A, 1), r.Query(A, 2)])
        valid = r.play(x, "three")
        # The future version is a correct value from the right source,
        # but could not have supported the first answer.
        wrong = valid._replace(replies=(valid.replies[1],)*2)
        with self.assertRaisesRegex(ValueError, "provenance"):
            a.verify(x, "three", wrong)

    def test_last_writes_and_replays_do_not_multiply_origins(self):
        x = wire([r.Write(1, 2, B, 0), r.Write(1, 1, A, 1)]*3+
                 [r.Query(A, 1), r.Query(B, 2)])
        for arm in r.ARMS:
            self.assertEqual(a.verify(x, arm, r.play(x, arm))["payloads"], 0)

    def test_recurrence_preserves_earlier_evidence_vs_recent_contradiction(self):
        x = wire([r.Query(A, 1), r.Write(3, 1, B, 0), r.Write(4, 1, B, 0),
                  r.Query(B, 2), *[r.Write(5+i, 1, (7, 2, 100+i), 0) for i in range(7)],
                  r.Query(A, 3)])
        for arm in r.ARMS:
            checks = a.verify(x, arm, r.play(x, arm))
            self.assertEqual(checks["aba"], 1)
            self.assertEqual(checks["aba_correct"], int(arm in ("three", "frequency", "scan")))

    def test_reauthorization_is_not_unchanged_aba(self):
        x = wire([r.Query(A, 1), r.Write(3, 1, B, 0), r.Write(4, 1, B, 0),
                  r.Query(B, 2), r.Write(1, 2, A, 1), r.Query(A, 3)])
        self.assertEqual(a.verify(x, "three", r.play(x, "three"))["aba"], 0)

    def test_identical_value_never_substitutes_for_provenance(self):
        self.assertEqual(a._substitution()["requested_source_backed"], 1)
        x = wire([r.Write(4, 1, A, 1), r.Query(A, 1)])
        trial = r.play(x, "three")
        forged = trial.replies[0]._replace(voters=((1, 1), (2, 1)))
        with self.assertRaises(ValueError):
            a.verify(x, "three", trial._replace(replies=(forged,)))

    def test_reasons_work_and_clock_checked(self):
        self.assertEqual(a._overflow()["missed_majorities"], 1)
        x = wire([r.Query(A, 1)])
        run = r.play(x, "three")
        with self.assertRaises(ValueError):
            a.verify(x, "three", run._replace(work=dict(run.work, checks=1)))
        y = wire([r.Query(A, 1), r.Query(A, 0)])
        with self.assertRaises(ValueError):
            list(a.proofs(y, "three"))

    def test_capacity_is_distinct_origins_including_withdrawals(self):
        x = wire([r.Withdraw(1, 3), r.Write(3, 1, A, 1), r.Query(A, 1)], 2)
        for arm in r.ARMS:
            self.assertEqual(a.verify(x, arm, r.play(x, arm))["full_majority"], 0)

    def test_uniform_recalculation_on_dev_only(self):
        proof = a.report((69001,), (0,), 2)
        original = r.report((69001,), (0,), 2)
        for arm in r.ARMS:
            x = proof["panels"]["0"][arm]
            y = original["panels"]["0"][arm]
            self.assertEqual(x["loss16"], y["counts"]["loss16"])
            self.assertEqual(x["queries"], y["counts"]["queries"])
