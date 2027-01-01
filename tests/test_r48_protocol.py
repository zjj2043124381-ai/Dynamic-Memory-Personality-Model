"""Negative controls for Junyi import, forward predictions and repair accounting."""
from collections import Counter
from copy import deepcopy
from datetime import date
from hashlib import sha256
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from dmpm.safe_strength import ARMS, GATE, State, predict
from research.round48 import correction, source

ROOT = Path(__file__).resolve().parents[1] / "research" / "round48"
WARM = [[4, 0, 1], [8, 1, 1], [9, 0, 1]]
HISTORY = [[[], WARM], [[[0, 1], [1, 0]], [[7, 0, 0]]], [[[1, 1]], []]]
FIT = [.4, .76]


class ImportTests(unittest.TestCase):
    def test_global_roles(self):
        for j, expected in ((0, "A"), (63, "A"), (64, "B"), (127, "B"), (128, "C"), (255, "C")):
            with patch.object(source, "bucket", return_value=j):
                self.assertEqual(source.exercise(b"abc"), expected)
                self.assertEqual(source.exercise(b"abc", True), "C" if expected == "C" else "-")
        for j in range(500):
            key = str(j).encode("ascii")
            b = sha256(b"r48|exercise|"+key).digest()[0]
            main = source.exercise(key)
            self.assertEqual(main, "A" if b < 64 else "B" if b < 128 else "C")
            self.assertEqual(source.exercise(key, True) == "-", main != "C")

    def test_ties_exclude_even_matching_labels_and_are_order_independent(self):
        from itertools import permutations
        for raw in ([(1, 1), (1, 1), (2, 0)], [(1, 0), (1, 1), (2, 1)],
                    [(0, 0), (1, 1), (1, 1)]):
            for rows in permutations(raw):
                seen = {}
                for stamp, y in rows:
                    source.admit(seen, 23, stamp, y)
                self.assertEqual(seen[23], (0, 0) if (0, 0) in raw else (1, None))

    def test_history_requires_three_prior_day_sources(self):
        labels = [(3, 0, "C"), (3, 0, "C"), (4, 0, "C"), (5, 1, "A"),
                  (6, 1, "C"), (7, 1, "A")]
        events = [(b"2019-01-01", j, 1) for j in range(3)]
        events += [(b"2019-01-02", j, 0) for j in (4, 3)]
        events += [(b"2019-01-03", 5, 1)]
        dropped = Counter()
        h, calendar = source.days(reversed(events), labels, dropped)
        self.assertEqual(calendar, [date(2019, 1, 3).toordinal()])
        self.assertEqual([t for t, _ in h], [[], [], [[1, 1]]])
        self.assertEqual(dropped["early"], 1)

    def test_sealed_answers_and_wrong_dates_never_decoded(self):
        class Archive:
            def open(self, name):
                def row(u, d, q, y):
                    return b",".join((d, u, b"s", q, b"0", b"0", y, b"0\n"))
                return io.BytesIO(source.HEAD+b"\n"+
                    row(b"u", b"2019-01-01", b"a", b"True")+
                    row(b"u", b"2019-01-01", b"b", b"HIDDEN")+
                    row(b"v", b"2018-12-31", b"a", b"HIDDEN")+
                    row(b"v", b"2019-01-01", b"c", b"HIDDEN")+
                    row(b"v", b"2018-12-31", b"c", b"0")+
                    row(b"u", b"2019-01-01", b"d", b"HIDDEN"))
        dropped = Counter()
        with patch.object(source, "bucket", return_value=0):
            sides, histories = source.stream(Archive(), {b"u": source.CUT, b"v": b"2018-01-01"},
                {b"a": 0, b"b": 1, b"c": 2}, [(0, 0, b) for b in "ABC"], False, dropped)
        self.assertEqual(sides, {b"u": "A", b"v": "fit"})
        self.assertEqual(histories, {b"u": {0: (source.CUT, 1)}, b"v": {2: (b"2018-12-31", 0)}})
        self.assertEqual(dropped, {"sealed": 2, "outside_time": 1, "ambiguous": 1})

    def test_row_balance_and_suppressed_participant_data(self):
        arrival = json.loads((ROOT / "arrival.json").read_bytes())
        for obj in [arrival, json.loads((ROOT / "pilot.json").read_bytes())["manifest"]]:
            self.assertEqual(sum(obj["flow"].values()), obj["accounts"])
            count = sum(v["steps"]+v["context"] for v in obj["support"].values())
            self.assertEqual(count+sum(obj["dropped"].values())+obj["fit_rows"], source.N)
            self.assertEqual(obj["removed_problems"], 787)
        self.assertEqual(arrival["all"]["within_bucket"]["covered"], 934)
        self.assertEqual(arrival["all"]["daily"]["eligible"], 11143)


class LockedForecastTests(unittest.TestCase):
    def test_target_values_do_not_affect_predictions_anywhere(self):
        other = deepcopy(HISTORY)
        for ts, _ in other:
            for t in ts:
                t[1] = 1-t[1]
        for arm in ARMS:
            left, right = [], []
            predict(HISTORY, arm, FIT, trace=left)
            predict(other, arm, FIT, trace=right)
            self.assertEqual(left, right, arm)
            late = deepcopy(HISTORY)
            late[1][1][0][-1] ^= 1
            trace = []
            predict(late, arm, FIT, trace=trace)
            self.assertEqual(left[0], trace[0], arm)

    def test_fixed_w_and_both_label_bounds(self):
        state = State()
        state.update(WARM, FIT)
        for _ in range(60):
            self.assertEqual(state.w, .72)
            for k in range(2):
                p = state.forecast(k, FIT)
                i, a, _, _ = state.components(k, FIT)
                for y in (0, 1):
                    self.assertLessEqual((p-y)**2, .28*(i-y)**2+.72*(a-y)**2+1e-14)
            state.update([[13, 1, 0]], FIT)

    def test_repair_inversion_blinding_and_quota_diagnostics(self):
        def trial(h, genuine, ticket=0):
            return correction.trial(h, FIT, "A", 17, ticket, genuine)
        before, after = trial(HISTORY, True), trial(HISTORY, False)
        for a, b in zip(before["losses"], after["losses"], strict=True):
            self.assertEqual(a, b[::-1])
        self.assertAlmostEqual(before["score"]+after["score"], -2*correction.COST)
        changed = deepcopy(HISTORY)
        changed[1][0][0][1] ^= 1
        changed[1][1][0][2] ^= 1
        self.assertEqual(trial(changed[:2], True)["score"], before["score"])
        rows = [trial(HISTORY, True, i) for i in range(5)]
        result = correction.evaluate(rows)  # _allocate returns four items.
        self.assertEqual((result["cells"], result["slots"], result["no_opportunity"]), (1, 1, 0))
        self.assertEqual(result["diagnostics"]["cutoff_ties"], {"cut_cells": 1, "slots_in_tie": 1})
        self.assertEqual(result["diagnostics"]["overlap_with_ticket"], 1)
        self.assertEqual(result["policies"]["ranked"]["accepted"], 1)
        self.assertEqual(result["policies"]["ranked"]["horizon"]["fee"], correction.COST/5)

    def test_published_primary_contract(self):
        data = (ROOT / "results.json").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(sha256(data).hexdigest(),
                         "35ac52d2e21a4863bf9254ace709a31c2d594e676934cb9584e069fe8ee1a0d2")
        report = json.loads(data)
        self.assertEqual((report["status"], report["release"]), ("PARTIAL", "BLOCKED"))
        self.assertEqual(report["joint"], dict.fromkeys(GATE, False))
        self.assertEqual(report["validation"]["audited"], 608280)
        self.assertLessEqual(report["validation"]["max_discrepancy"], 1e-12)
        self.assertEqual(report["selection"]["exchangeable_people"], 331)
        self.assertEqual(report["risk"]["incidence"]["step90"]["spared"], 1028)
        self.assertEqual(report["risk"]["incidence"]["step90"]["new"], 203)
        self.assertEqual(report["risk"]["policies"]["switch"]["affected"], 3655)
        self.assertEqual(report["risk"]["people"], 11143)
