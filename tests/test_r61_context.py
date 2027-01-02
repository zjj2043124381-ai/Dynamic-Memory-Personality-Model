"""R61 replay visibility and fixed admissions. Synthetic responses only."""
from hashlib import sha256
import unittest

from dmpm import permission_memory as m


COUNTS = {"M": 11, "R": 12, "J": 2}


def pupil(i, subject="M", school=4, bit=1):
    n = COUNTS[subject]
    key = sha256(f"seat61|{subject}|{i}".encode()).hexdigest()
    scores = [bit]*n if subject != "J" else [40+20*bit, 32+4*bit]
    groups = [j % 3 for j in range(n)]
    return subject, school, key, "test", scores, groups


def toy():
    scales = {k: [(.5, .5)]*n for k, n in COUNTS.items()}
    scales["J"] = [(50., 10.), (34., 2.)]
    # Nonconstant heads, including a nonzero school term on logit and base.
    widths = {"window": 1, "ema": 1, "logit": 5, "base": 13}
    model = {arm: {k: [0.]*(n-1)+[.08]*d for k, n in COUNTS.items()}
             for arm, d in widths.items()}
    model.update(scale=scales, first={}, recover={
        f"{k}|{bucket}|{sign}": (.2*sign, 8)
        for k in COUNTS for bucket in range(4) for sign in (-1, 1)})
    return model


def history(rows, mode="gate", other=None):
    model = toy()
    memory = m.index(rows, model["scale"])
    return list(m.contexts(rows[0], model, memory, mode, other))


def forecasts(rows):
    """Return only information observable before each target response."""
    model = toy()
    cs = history(rows)
    ys = m.labels(rows[0], model["scale"])
    paths = {}
    for arm in m.ARMS:
        if arm in ("adaptive", "first_stop"):
            paths[arm] = [(p, a, fee) for p, a, _, fee in
                          m.walk(cs, ys, model, True, arm)]
        else:
            paths[arm] = list(m.static(cs, ys, model, arm))
    return paths


class VisibilityTests(unittest.TestCase):
    def test_only_previous_slot_in_same_school_and_subject(self):
        rows = [pupil(i) for i in range(4)]
        rows += [pupil(i, "R", bit=0) for i in range(8)]
        rows += [pupil(i, "J", bit=0) for i in range(5)]
        rows += [pupil(i, school=7, bit=0) for i in range(4, 8)]
        rows[1][4][1] = 0
        cs = history(rows)
        self.assertEqual([c.size for c in cs], [3]*10)
        self.assertEqual([c.peer for c in cs], [3/13, 1/13]+[3/13]*8)
        self.assertEqual(history(rows, other=4), cs)
        self.assertEqual(history(rows[:4]), cs)
        self.assertEqual(forecasts(rows), forecasts(rows[:4]))
        wrong = history(rows, "always", other=7)[0]
        self.assertEqual((wrong.size, wrong.peer), (4, -4/14))
        self.assertFalse(history(rows, other=7)[0].permitted)
        self.assertNotEqual(m.predict(wrong, toy()), m.predict(cs[0], toy()))

    def test_threshold_agreement_and_excluding_self(self):
        group = [pupil(i) for i in range(4)]
        for count in (0, 1, 2, 3):
            c = history(group[:count+1])[0]
            self.assertEqual((c.size, c.permitted), (count, count >= 3))
            self.assertEqual(c.peer, 3/13 if count == 3 else 0.)
        group[0][4][0] = 0
        self.assertEqual(history(group, "always")[0].peer, 3/13)
        self.assertFalse(history(group)[0].permitted)
        # Previous total is now zero. Agreement uses a non-strict threshold.
        self.assertTrue(history(group)[1].permitted)
        self.assertEqual(history(group, "none")[1].peer, 0.)
        self.assertFalse(history(group, "always", other=999)[1].permitted)

    def test_individual_testlet_history_uses_only_preceding_answers(self):
        row = pupil(0)
        row[4][:4] = [1, 0, 0, 1]
        row[5][:5] = ["a", "b", "a", "a", "a"]
        cs = history([row])
        self.assertEqual([c.same for c in cs[:4]], [0, 1, 2, 3])
        self.assertEqual([c.related for c in cs[:4]], [0., 1., 0., 1/3])
        self.assertEqual([c.recent for c in cs[:4]], [1., 0., -1., 0.])
        self.assertAlmostEqual(cs[2].ema, -.68)
        for c, blind in zip(cs, history([row], "blind"), strict=True):
            self.assertEqual(blind, c._replace(related=0., same=0))
        alternate = pupil(1)
        alternate[4][:] = row[4]
        alternate[5][:] = [f"foreign-{i}" for i in range(11)]
        self.assertEqual(history([row, alternate], "none")[3].related, 1/3)

    def test_current_and_future_responses_do_not_change_any_prefix(self):
        for subject, size in COUNTS.items():
            records = [pupil(i, subject) for i in range(4)]
            baseline = forecasts(records)
            for target in range(1, size):
                with self.subTest(subject=subject, target=target):
                    changed = [pupil(i, subject) for i in range(4)]
                    for i, row in enumerate(changed):
                        row[4][target:] = pupil(i, subject, bit=0)[4][target:]
                    altered = forecasts(changed)
                    for arm in m.ARMS:
                        self.assertEqual(baseline[arm][:target], altered[arm][:target], arm)
                    if target < size-1:
                        self.assertNotEqual(baseline["base"][target], altered["base"][target])

    def test_target_and_peer_changes_cannot_cancel_each_other(self):
        for who in ((0,), (1, 2, 3)):
            rows = [pupil(i) for i in range(4)]
            before = forecasts(rows)
            for i in who:
                rows[i][4][3] = 0
            after = forecasts(rows)
            for arm in m.ARMS:
                self.assertEqual(before[arm][:3], after[arm][:3], arm)
            self.assertNotEqual(before["base"][3], after["base"][3])
            if 0 not in who:
                for arm in ("window", "ema"):
                    self.assertEqual(before[arm], after[arm])

    def test_duplicate_source_rejected_before_indexing_or_training(self):
        a = pupil(1)
        b = pupil(1, school=5, bit=0)
        for duplicate in (a, b):
            with self.assertRaisesRegex(ValueError, "repeated source"):
                m.index([a, duplicate], toy()["scale"])
        with self.assertRaisesRegex(ValueError, "training leakage"):
            m.fit([a])


class SubjectRosterTests(unittest.TestCase):
    def test_seats_floor_by_subject_not_school_or_total(self):
        rows, expected = [], set()
        for subject, count in (("M", 7), ("R", 11), ("J", 5)):
            group = [pupil(i, subject, school=1+i%3, bit=i%2) for i in range(count)]
            rows.extend(group)
            keys = [sha256(f"seat61|{subject}|{i}".encode()).digest() for i in range(count)]
            expected.update(x.hex() for x in sorted(keys)[:count//4])
        self.assertEqual(len(expected), 4)
        self.assertEqual(m.roster(rows), expected)
        self.assertEqual(m.roster(list(reversed(rows))), expected)
        for r in rows:
            r[4].reverse()
        self.assertEqual(m.roster(rows), expected)

    def test_school_permission_cannot_fill_empty_seats_or_veto_admission(self):
        rows = [pupil(i) for i in range(4)]
        chosen = m.roster(rows)
        model = toy()
        for row in rows:
            selected = row[2] in chosen
            for items in ([row], rows):
                memory = m.index(items, model["scale"])
                cs = list(m.contexts(row, model, memory))
                ys = m.labels(row, model["scale"])
                self.assertEqual(cs[0].permitted, len(items) == 4)
                a = list(m.walk(cs, ys, model, selected, "adaptive"))
                b = list(m.walk(cs, ys, model, selected, "first_stop"))
                self.assertEqual(a[0], b[0])
                self.assertEqual(a[0][1].why, "first" if selected else "outside")
                if not selected:
                    self.assertTrue(all(p == act.p and fee == 0 for p, act, _, fee in a))


if __name__ == "__main__":
    unittest.main()
