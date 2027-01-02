"""Synthetic coverage of the independent R58 cohort reconstruction."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from research.round58.replay import rebuild


FIELDS = ("team_id", "athlete_id", "game_id", "game_date", "did_not_play",
          "minutes", "home_away", "three_point_field_goals_made")


def row(team, person, day, game=1, out="false", minutes="1", home="home", made="1"):
    return (team, person, game, f"2024-01-{day:02}", out, minutes, home, made)


def calendar(team, n=15):
    return [row(team, 9000+int(team), d, out="true", minutes="", made="")
            for d in range(1, n+1)]


class ReplayTests(unittest.TestCase):
    def panel(self, lines, old=()):
        with TemporaryDirectory() as folder:
            for name, header, data in (("past", ("athlete_id",), [(x,) for x in old]),
                                       ("box", FIELDS, lines)):
                with (Path(folder) / (name+".csv")).open(
                        "w", encoding="utf-8-sig", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(header)
                    writer.writerows(data)
            return rebuild(folder)

    def test_sorting_and_dense_group_numbers(self):
        # 1 and 3 are outside the holdout. 2 qualifies but has no participants.
        lines = sum([calendar(t) for t in (10, 4, 2, 1, 3)], [])
        for team, person, made in ((10, 5, 1), ("04", 10, 0), (4, 2, 2),
                                   (1, 7, 1), (3, 8, 1)):
            lines.extend([row(team, person, 2, home="away", made=0),
                          row(team, person, 1, made=made)])
        self.assertEqual(self.panel(lines), [
            [0, [[1, 1], [0, 0]]], [0, [[1, 0], [0, 0]]], [1, [[1, 1], [0, 0]]]])

    def test_prior_and_multiple_teams_even_if_unused(self):
        lines = calendar(2)
        for p in range(1, 4):
            lines += [row(2, p, 1), row(2, p, 2)]
        lines += [row(1, "02", 1, out="true"), row(1, 3, 2, game="3.5")]
        self.assertEqual(self.panel(lines, old=("001", "3.0", "")), [[0, [[1, 1]]*2]])

    def test_calendar_uses_distinct_dates_and_all_three_numeric_ids(self):
        lines = calendar(2, 14)+[row(2, 1, 1), row(2, 1, 2),
                                 row(2, "x", 15), row("2.0", 3, 15), row(2, 4, 15, game="")]
        self.assertEqual(self.panel(lines), [])
        self.assertEqual(self.panel(lines+[row(2, 9, 15, minutes="")]), [[0, [[1, 1]]*2]])

    def test_play_filter_before_tiebreak(self):
        lines = calendar(2)+[row(2, 1, 1, game=1, out="False"),
                             row(2, 1, 1, game=10), row(2, 1, 1, game=2, made="0.0"),
                             row(2, 1, 1, game="02", made=1), row(2, 1, 2, minutes=".9"),
                             row(2, 1, 3, minutes=""), row(2, 1, 4, home="neutral"),
                             row(2, 5, 3), row(2, 5, 3, game=4)]
        self.assertEqual(self.panel(lines), [[0, [[1, 0], [0, 1]]]])

    def test_invalid_observed_value_cannot_become_a_miss(self):
        for value in ("", "NA", "nan", "inf"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.panel(calendar(2)+[row(2, 1, 1), row(2, 1, 2, made=value)])
