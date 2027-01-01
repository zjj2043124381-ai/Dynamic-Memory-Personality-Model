"""Synthetic-only checks on independent SLP reconstruction."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dmpm import virtual_memory as vm
from research.round55 import replay


class ReplayTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.roster = []
        self.events = {file: [] for file in ("bio", "chi", "eng", "geo", "his", "mat", "phy")}

    def add(self, student, minute, mark, maximum=10, file="bio", exam="e", question="q"):
        date = f"2016/1/1 00:{minute:02}"
        self.events[file].append([student, file, exam, question, "", mark, maximum, date, ""])

    def save(self, schools="abcdefgh"):
        def write(name, columns, rows):
            with (self.root / name).open("w", newline="", encoding="utf-8") as target:
                writer = csv.writer(target)
                writer.writerow(columns)
                writer.writerows(rows)

        write("school.csv", ["school_id"], [[school] for school in schools])
        write("student.csv", ["student_id", "school_id"], self.roster)
        names = ["student_id", "subject_abbr", "exam_id", "question_id", "concept",
                 "score", "full_score", "time_access"]
        for file, rows in self.events.items():
            write(f"unit-{file}.csv", names, rows)

    def test_fold_hash_and_order_including_schools_without_eligible_visits(self):
        # With all counts tied, R55 hashes sort as f, a, e, g, b, d, c, h.
        # f has no students and must still occupy position zero.
        for person, school, first in [("2", "a", 1), ("10", "a", 7), ("x", "e", 8),
                                      ("y", "g", 5), ("z", "h", 8), ("w", "u", 6)]:
            self.roster.append([person, school])
            self.add(person, 8, 8)
            self.add(person, 4, first)
        self.save()
        self.assertEqual(replay.rebuild(self.root, "dev"), {
            "fit": [[1, [[4, 0, 1], [8, 0, 1]]], [1, [[4, 0, 0], [8, 0, 1]]]],
            "cal": [[2, [[4, 0, 1], [8, 0, 1]]]],
        })
        self.assertEqual(replay.rebuild(str(self.root), "test"),
                         [[3, [[4, 0, 0], [8, 0, 1]]], [7, [[4, 0, 1], [8, 0, 1]]]])

    def test_ranking_depends_on_raw_times_including_invalid_marks(self):
        # Two people with ten raw visits put a ahead of f. Nine visits plus
        # a duplicate line must not give f another qualifying person.
        for student, school, count in [("x", "a", 10), ("y", "a", 10),
                                       ("z", "f", 10), ("w", "f", 9)]:
            self.roster.append([student, school])
            for minute in range(count):
                self.add(student, minute, 7 if minute < 2 and student != "y" else "")
            self.add(student, 0, 7)
        self.save("fa")
        pair = [[0, 0, 1], [1, 0, 1]]
        self.assertEqual(replay.rebuild(self.root, "test"), [[0, pair]])
        self.assertEqual(replay.rebuild(self.root, "dev"), {"fit": [[1, pair], [1, pair]], "cal": []})

    def test_per_key_ratio_before_minute_mean_and_mixed_raw_subjects(self):
        self.roster = [["p", "a"]]
        self.add("p", 7, 2, file="chi")
        self.add("p", 7, 3, 5, file="chi")
        self.add("p", 7, 2, 2, file="chi", exam="another")
        self.add("p", 8, 6, file="phy")
        self.add("p", 8, 100, 0, file="bio")
        for value in ("NA", "nan", "", -1, 11, "inf"):
            self.add("p", 9, value, file="geo")
        self.add("p", 12, 1, 2, file="his")
        self.add("p", 12, 9, 10, file="his", question="q2")
        self.add("p", 16, 1, 2, file="mat")
        self.add("p", 16, 9, 10, file="eng")
        self.save("a")
        self.assertEqual(replay.rebuild(self.root, "test"),
                         [[0, [[7, 1, 1], [8, 7, 0], [12, 4, 1], [16, 7, 1]]]])

    def test_stage_does_not_parse_other_fold_marks(self):
        self.roster = [["p", "a"], ["q", "f"]]
        for minute in (0, 1):
            self.add("p", minute, 7)
            self.add("q", minute, 1)
        self.save("fa")
        with patch.object(replay, "_ratio", wraps=replay._ratio) as convert:
            replay.rebuild(self.root, "dev")
            self.assertEqual([call.args[0] for call in convert.call_args_list], ["7", "7"])
            convert.reset_mock()
            replay.rebuild(self.root, "test")
            self.assertEqual([call.args[0] for call in convert.call_args_list], ["1", "1"])
        with self.assertRaises(ValueError):
            replay.rebuild(self.root, "all")

    def test_calendar_minute_handles_leap_year_and_padding(self):
        self.assertEqual(replay._minute("2016/3/1 00:00"), 60 * 1440)
        self.assertEqual(replay._minute("2017/01/01 00:01"), 366 * 1440 + 1)
        self.assertEqual(replay._minute("2016/1/1 9:09"), 549)

    def test_conflicting_marks_and_empty_minutes_do_not_depend_on_file_order(self):
        self.roster = [["retained", "a"], ["singleton", "a"]]
        for person in ("retained", "singleton"):
            self.add(person, 1, 6, 10)
            self.add(person, 1, 1, 1)  # Mean of ratios .8, pooled points 7/11.
            self.add(person, 2, 1, "n.a.")
        self.add("retained", 4, 0, 1)
        self.add("retained", 4, 1, 1)
        for _ in range(2):
            self.save("a")
            self.assertEqual(replay.rebuild(self.root, "test"),
                             [[0, [[1, 0, 1], [4, 0, 0]]]])
            self.events["bio"].reverse()

    def test_tenth_valid_observation_is_scored_without_restarting_memory(self):
        for n in (9, 10, 11):
            self.roster.append([str(n), "a"])
            for minute in range(n + 1):
                self.add(str(n), minute, 9, "n.a." if minute == 2 else 10)
        self.save("a")
        rows = replay.rebuild(self.root, "test")
        self.assertEqual(sorted(len(events) for _, events in rows), [9, 10, 11])
        heads = {key: [0.] * 17 for key in ("short", "long", "joint")}
        heads["table"] = {"all": [[0., 1., .004], [.004, 0., 0.]]}
        for _, events in rows:
            traces = list(vm.run(events, heads, "virtual", trace=True))
            long = traces[8:]  # Observation one is context, two is forecast one.
            self.assertEqual(len(long), len(events) - 9)
            if long:
                self.assertEqual(events[9][0], 10)
                self.assertEqual(long[0][5][0], 8)
                self.assertEqual(long[0][4][4], 1)
                restarted = next(vm.run(events[8:], heads, "virtual", trace=True))
                self.assertEqual(restarted[4][4], 0)

    def test_aggregate_distinguishes_context_exposure_and_scored_overlap(self):
        self.roster = [["x", "f"], ["y", "a"], ["z", "e"]]
        for person in ("x", "y", "z"):
            self.add(person, 1, 1, question=person)
        self.add("y", 3, 5, question="fit")
        self.add("z", 3, 5, question="cal")
        self.add("x", 2, 0, question="y")
        self.add("x", 2, 9, question="y")
        self.add("x", 3, 0, maximum="n.a.")
        self.add("x", 9, 6, question="cal")
        self.add("x", 9, 8, question="new")
        self.save("fae")
        report = replay.aggregate(self.root)
        audit = report["folds"]["test"]
        self.assertEqual(audit["forecasts"], 2)
        self.assertEqual(audit["same_day"], 2)
        self.assertEqual(audit["gap_le_5"], 1)
        self.assertEqual(audit["empty_minutes"], 1)
        self.assertEqual(audit["unique_items"], 3)
        self.assertEqual(audit["conflicting_keys"], 1)
        self.assertEqual(audit["flip_last"], 1)
        overlap = report["test_overlap"]
        self.assertEqual(overlap["fit"]["shared_items"], 1)
        self.assertEqual(overlap["cal"]["shared_items"], 1)
        self.assertEqual(overlap["dev"]["minutes_with_shared_item"], 2)
        self.assertEqual(overlap["dev"]["minutes_all_items_shared"], 1)
        self.assertEqual(overlap["dev"]["people_with_shared_item"], 1)

    def test_exploratory_mask_keeps_intervening_forecasts_and_averages_people(self):
        self.roster = [["a", "a"], ["p", "f"], ["q", "f"]]
        self.add("a", 0, 8, question="known")
        self.add("a", 1, 7, question="other")
        self.add("p", 0, 8, question="initial")
        self.add("p", 1, 9, question="known")
        self.add("p", 2, 8, question="new1")
        self.add("p", 3, 9, question="known")
        self.add("p", 3, 7, question="new2")
        self.add("p", 4, 9, question="new3")
        self.add("q", 0, 8, question="initial")
        self.add("q", 1, 0, question="new4")
        self.save("fa")
        model = {key: [0.] * 17 for key in ("short", "long", "joint")}
        model["table"] = {"all": [[0., 1., .004], [.004, 0., 0.]]}
        with self.assertRaises(ValueError):
            replay.exploratory(self.root, model)
        with patch.object(replay, "_AUDIT_COUNTS", {"unseen": 3, "shared": 1, "mixed": 1}):
            groups = replay.exploratory(self.root, model)
        self.assertEqual(groups["shared"]["actions"], 0)
        self.assertEqual(groups["mixed"]["actions"], 1)
        novel = groups["unseen"]
        self.assertEqual(novel["actions"], 2)
        self.assertEqual(novel["people_reached"], 1)
        self.assertEqual(novel["people"], 2)
        self.assertEqual(novel["single_forecast"], 1)
        self.assertEqual(set(novel["net"]), set(vm.ARMS))
        self.assertAlmostEqual(novel["net"]["virtual"], (.496**2 + .000030 + .25 + .000005)/2)
        self.assertEqual(novel["virtual_minus"]["center"]["harmed"], 1)
        self.assertEqual(novel["virtual_minus"]["center"]["improved"], 1)
