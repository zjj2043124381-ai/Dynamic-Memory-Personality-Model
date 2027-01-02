"""Development-only counterfactual tests. Never use formal R99 seeds here."""
from dataclasses import replace
from itertools import product
from statistics import fmean
import unittest

from research.round99 import engine as m, replay, study as s


def example(arm, receipt=1, cue=1, hidden=False, late=False, root=1, echo=-1):
    trial = m.fixture(99001, 0, "loop", "hidden" if hidden else "repeat")
    def fill(v):
        return (v,)*12
    obs = m.Offer(fill(root), fill(echo), fill(cue), tuple(range(12)))
    tape = replace(trial.tape, offer=obs,
                   copies=tuple((*x[:3], echo) for x in trial.tape.copies),
                   retries=tuple((*x[:3], echo) for x in trial.tape.retries))
    data = replace(trial, tape=tape, receipts=fill(receipt), after=int(late))
    run = m.run(data, arm)
    replay.check(data, arm, run)
    return run


class Sequence(unittest.TestCase):
    def test_only_first_read_cannot_change_ledger(self):
        for person in range(4):
            for world in m.WORLDS:
                pairs = [m.fixture(99004, person, fault, world) for fault in m.FAULTS]
                clean, write, read, loop = pairs
                self.assertEqual(clean.tape, read.tape)
                self.assertEqual(loop.first, read.first)
                self.assertEqual(loop.first, write.first)
                self.assertEqual(sum(a != c for a, c in zip(clean.first, read.first)), 1)
                self.assertEqual(loop.tape.offer.initial, clean.tape.offer.initial)
                self.assertEqual(write.tape.offer.echo, loop.tape.offer.echo)
                self.assertEqual(clean.receipts, loop.receipts)
                self.assertNotEqual(write.tape.offer.initial, loop.tape.offer.initial)

    def test_no_truth_and_no_focal(self):
        t = m.fixture(99003, 2)
        other = replace(t, answers=tuple(-a for a in t.answers),
                        focal=(t.focal+4)%12, first=())
        for arm in m.ARMS:
            self.assertEqual(m.run(t, arm), m.run(other, arm))
        with self.assertRaises(ValueError):
            m.nominate(t, "trace")

    def test_unpaid_receipts_hidden(self):
        t = m.fixture(99006, 3)
        for arm in m.ARMS:
            slots = m.nominate(t.tape.offer, arm)
            masked = replace(t, receipts=tuple(v if j in slots else "invisible"
                                               for j, v in enumerate(t.receipts)))
            self.assertEqual(m.run(t, arm), m.run(masked, arm))

    def test_malformed_clock(self):
        t = m.fixture(99001, 0)
        seats = m.nominate(t.tape.offer, "guard")
        for bad in (lambda t: None, lambda t: dict.fromkeys(seats, 1),
                    lambda t: {seats[0]: 1} if not t else None):
            with self.assertRaises(ValueError):
                m.execute(t.tape, seats, bad, "guard")

    def test_aligned_nomination(self):
        for seed in m.DEV:
            t = m.fixture(seed, 0)
            ranked = {m.nominate(t.tape.offer, a) for a in m.ARMS if a != "random_trace"}
            self.assertEqual(len(ranked), 1)
            self.assertEqual(len(set(next(iter(ranked)))), 2)

    def test_missing_receipt_and_delayed_clock(self):
        for arm in ("reset", "local", "trace", "guard", "append"):
            self.assertEqual(example(arm, None)[1], example("hold")[1])
            delayed = example(arm, late=True)[1]
            for name in m.MEMORY:
                self.assertEqual(delayed[name][:12], example("hold")[1][name][:12])
                self.assertEqual(delayed[name][12:], example(arm)[1][name][12:])

    def test_counterfactual_veto_no_receipt_needed(self):
        correct = example("veto", receipt=1)
        for receipt in (-1, None):
            self.assertEqual(correct, example("veto", receipt=receipt, late=True))
        self.assertEqual(correct[2], ((0, "veto", None), (1, "veto", None)))
        self.assertEqual(example("veto", cue=-1)[2], ())

    def test_hand_checked_readouts_and_return(self):
        def first(arm, **opts):
            return example(arm, **opts)[1]["sparse"][::12]
        self.assertAlmostEqual(first("hold")[0], .5-.45*2/7)
        self.assertAlmostEqual(first("local")[0], .5)
        self.assertAlmostEqual(first("trace")[0], .5+.45*2/3)
        self.assertAlmostEqual(first("veto")[0], .5+.45*2/3)
        self.assertAlmostEqual(first("trace")[1], first("trace")[0])
        self.assertAlmostEqual(first("reset")[1], .5)
        self.assertLess(first("trace", hidden=True)[1], .5)
        self.assertEqual(example("trace")[3]["sparse"]["blocked"], 2)
        self.assertEqual(example("trace", hidden=True)[3]["sparse"]["blocked"], 0)

    def test_no_intervention_can_win(self):
        # The reply is wrong, the echo right and a dependent cue confirms the error.
        damaged = example("guard", receipt=-1, cue=-1, root=1, echo=1)
        base = example("hold", receipt=-1, cue=-1, root=1, echo=1)
        self.assertLess(damaged[1]["sparse"][0], .5)
        self.assertGreater(base[1]["sparse"][0], .5)
        self.assertEqual(example("guard", receipt=-1, cue=1, root=1, echo=1)[2], ())

    def test_distractors_and_quotas(self):
        for arm in m.ARMS:
            clean = m.run(m.fixture(99004, 1), arm)
            long_ = m.run(m.fixture(99004, 1, world="long"), arm)
            self.assertEqual(clean[0], long_[0])
            self.assertEqual(clean[2], long_[2])
            for name in ("sparse", "dual"):
                self.assertEqual(clean[1][name], long_[1][name])
            self.assertNotEqual(clean[1]["shared"], long_[1]["shared"])
            self.assertEqual(long_[3]["sparse"]["steps"]-clean[3]["sparse"]["steps"], 120)

    def test_shared_bucket_rebuild_preserves_unrelated_key(self):
        bank = m.Memory("shared")
        clean = m.Memory("shared")
        for key in (0, 6, 12):
            bank.put((key, 0, "root", -1))
            if key != 0:
                clean.put((key, 0, "root", -1))
        bank.fix(0, "trace", 1)
        clean.put((0, 2, "audit", 1))
        self.assertEqual(bank.states, clean.states)
        self.assertEqual(bank.count["replayed"], 2)
        self.assertEqual(bank.live, 3)

    def test_all_edges_independent_replay(self):
        for arm, fault, world in product(m.ARMS, m.FAULTS, m.WORLDS):
            stream = m.fixture(99005, 3, fault, world)
            replay.check(stream, arm, m.run(stream, arm))

    def test_replay_rejects_score_and_work_tampering(self):
        t = m.fixture(99005, 3)
        observed = m.run(t, "guard")
        observed[1]["sparse"][8] = float("nan")
        with self.assertRaises(ValueError):
            replay.check(t, "guard", observed)
        observed = m.run(t, "guard")
        observed[3]["dual"]["steps"] += 1
        with self.assertRaises(ValueError):
            replay.check(t, "guard", observed)

    def test_charges_and_leave_seed(self):
        v = [0., 1., 2., 3., .1, .2, .3, .4]
        self.assertEqual(s.deletion_worst(v), fmean(v[:4]))
        report = s.panel("missing", (99001, 99002))
        for a in ("guard", "append", "reset"):
            self.assertEqual(report["selected"][a]["received"], 0)
            self.assertAlmostEqual(report["loop"]["sparse"][a]["net_gap"], .02/36)
            self.assertEqual(report["loop"]["sparse"][a]["harmed"], 0)
        with self.assertRaises(ValueError):
            s.report((99001,))
        with self.assertRaises(ValueError):
            s.run(False, True)
