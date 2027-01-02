"""Synthetic challenge cases. No real archives or external dependencies needed."""
from hashlib import sha256
from pathlib import Path
from unittest import TestCase, mock

from research.round63 import replay as r


def item(a="old", b="new", key="B", subject="M"):
    row = [None]*22
    row[0], row[1], row[4] = a, b, subject
    row[16:21] = [1, "MC", 4, key, "Yes"]
    return tuple(row)


class ReplayTests(TestCase):
    def test_metadata_filters_and_order(self):
        rows = [(), (None,)*22, item("z", "n", "D", "S")]
        for i, wrong in ((4, "X"), (16, 2), (17, "CR"), (18, 5), (20, "No")):
            record = list(item())
            record[i] = wrong
            rows.append(tuple(record))
        rows.append(item("a", "m", "A"))
        self.assertEqual(r._keys(rows), [("z", "n", 4), ("a", "m", 1)])
        with self.assertRaises(ValueError):
            r._keys([item(key="E")])
        with self.assertRaises(ValueError):
            r._keys([item(b="")])

    def test_response_support_includes_empty_histories(self):
        invalid = [None, float("nan"), 6, 9, 96, 99, 0, 2.5, 5, True, "1"]
        n = len(invalid)
        table = dict(IDSCHOOL=[3.]*(n+1), IDSTUD=list(range(1, n+2)),
                     old=invalid+[2], new=[1]*n+[9])
        panel = r._project(table, r._keys([item()]), "SWE")
        self.assertEqual(len(panel), n)
        self.assertTrue(all(a[2:] == ["test", [], [[0, 0]]] for a in panel))

    def test_column_access_is_allowlisted(self):
        class Guard(dict):
            def __getitem__(self, name):
                if name not in ("IDSCHOOL", "IDSTUD", "old", "new"):
                    raise AssertionError("unapproved field")
                return super().__getitem__(name)
        control = dict(IDSCHOOL=[3, 3], IDSTUD=[12, 14], old=[2, 2], new=[2, 1])
        clean = r._project(control, r._keys([item()]), "ITA")
        for noise in ([0, 1], [1, 0]):
            # Achievement, change, response support, timing and duplicate outcome.
            challenged = Guard(control, ASMMAT21=noise, ASMCHG01=noise, TIME=noise,
                               FUTURE_COUNT=noise, new_copy=noise, OVERLAP=noise)
            self.assertEqual(r._project(challenged, r._keys([item()]), "ITA"), clean)

    def test_same_item_kept_in_both_years_and_ids_namespaced(self):
        tbl = dict(IDSCHOOL=[21], IDSTUD=[31.], old=[4], new=[1.])
        keys = r._keys([item(key="D")])
        for country in ("ITA", "SWE"):
            record, = r._project(tbl, keys, country)
            self.assertEqual(record[:2], [21, sha256(f"R63|{country}|31".encode()).hexdigest()])
            self.assertEqual(record[3:], [[[0, 1]], [[0, 0]]])

    def test_all_schools_define_the_split_not_just_scored_ones(self):
        schools = list(range(1, 8))
        ranked = sorted(schools, key=lambda n: sha256(b"R63|school|ITA|%d" % n).hexdigest())
        self.assertEqual([r._folds(schools, "ITA")[i] for i in ranked],
                         ["fit"]*4+["first"]+["recover"]*2)
        table = dict(IDSCHOOL=schools[::-1], IDSTUD=schools, old=[1]*7,
                     new=[6 if s == ranked[0] else 3 for s in schools[::-1]])
        rows = r._project(table, r._keys([item()]), "ITA")
        self.assertEqual([a[0] for a in rows], sorted(set(schools)-{ranked[0]}))
        self.assertEqual({a[0]: a[2] for a in rows}[ranked[4]], "first")
        self.assertEqual(sum(a[2] == "recover" for a in rows), 2)

    def test_bad_identifiers_and_alignment_fail_closed(self):
        for ids in ([1, 1], [5, 0], [True, 2], [1, 2.1], [3, None],
                    [4, float("nan")], [9]):
            with self.assertRaises(ValueError):
                r._project(dict(IDSCHOOL=[1, 1], IDSTUD=ids), [], "ITA")
        with self.assertRaises(ValueError):
            r._project(dict(IDSCHOOL=[1], IDSTUD=[1], old=[], new=[1]),
                       r._keys([item()]), "ITA")

    def test_stage_fencing_before_decode(self):
        with mock.patch.object(Path, "read_bytes", return_value=b"wrong") as read:
            with self.assertRaises(ValueError):
                r.rows(".", "all")
            read.assert_not_called()
            with self.assertRaisesRegex(ValueError, "unregistered"):
                r.rows(".", "dev")
            read.assert_called_once()
        for stage, country in (("dev", "asaitam8l.rdata"), ("test", "asaswem8l.rdata")):
            with mock.patch.object(r, "_verified", side_effect=[None, ValueError]) as check:
                with self.assertRaises(ValueError):
                    r.rows("fake", stage)
                self.assertEqual(check.call_args_list,
                                 [mock.call("fake", r.ITEMS), mock.call("fake", country)])

    def test_future_support_and_sibling_leakage_counterexamples(self):
        # Two indistinguishable prefixes. An end-of-booklet missingness code
        # reveals whether another item was answered, not a prediction-time cue.
        keys = r._keys([item(), item("old2", "new2", key="C", subject="S")])
        table = dict(IDSCHOOL=[1, 1], IDSTUD=[11, 22], old=[2, 2], old2=[6, 9],
                     new=[2, 1], new2=[3, 6])
        panel = r._project(table, keys, "SWE")
        self.assertEqual(panel[0][3], panel[1][3])
        self.assertTrue(all(p[4][0][0] == 0 for p in panel))
        self.assertEqual(sum((.5-p[4][0][1])**2 for p in panel)/2, .25)
        self.assertEqual(sum((int(len(p[4]) > 1)-p[4][0][1])**2 for p in panel), 0)
        # Splitting the same target into two knowledge tags, then releasing
        # tag 1 before predicting tag 2, creates a second impossible perfect score.
        doubled = [(p[4][0][1],)*2 for p in panel]
        self.assertEqual(sum((tag1-tag2)**2 for tag1, tag2 in doubled), 0)
        self.assertEqual(len({p[4][0][1] for p in panel}), 2)
