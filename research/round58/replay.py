"""Independent R58 private replay. No import from the primary cohort builder."""
import csv
from collections import defaultdict
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path


def _ids(row, names):
    fields = [row[name] for name in names]
    if all(x and x.isdecimal() for x in fields):
        return tuple(map(int, fields))


def _number(x):
    try:
        y = float(x)
    except (TypeError, ValueError):
        raise ValueError("missing or invalid measurement") from None
    if not isfinite(y):
        raise ValueError("non-finite measurement")
    return y


def rebuild(folder):
    """Return anonymized test-team indices and chronological binary pairs."""
    root = Path(folder)
    with (root / "past.csv").open(encoding="utf-8-sig", newline="") as f:
        old = {ids[0] for row in csv.DictReader(f)
               if (ids := _ids(row, ("athlete_id",)))}

    # Enumerate affiliations and team calendars before screening playing time.
    teams = defaultdict(set)
    days = defaultdict(set)
    candidates = defaultdict(list)
    with (root / "box.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ids = _ids(row, ("team_id", "athlete_id", "game_id"))
            if not ids:
                continue
            team, person, game = ids
            day = date.fromisoformat(row["game_date"])
            teams[person].add(team)
            days[team].add(day)
            candidates[team, person].append((
                day, game, row["did_not_play"], row["minutes"],
                row["home_away"], row["three_point_field_goals_made"]))

    retained = {team for team, dates in days.items()
                if len(dates) >= 15 and
                int.from_bytes(sha256(f"R58|{team}".encode()).digest(), "big") % 5 >= 3}
    groups = {}
    result = []
    for team, person in sorted(candidates):
        if team not in retained or person in old or len(teams[person]) > 1:
            continue
        picked = {}
        # Stable sorting breaks same-date ties by game number, then source order.
        for day, _, out, minutes, venue, made in sorted(
                candidates[team, person], key=lambda rec: rec[:2]):
            if out == "false" and _number(minutes or 0) >= 1:
                picked.setdefault(day, (venue, made))
        if len(picked) >= 2:
            pairs = [[int(venue == "home"), int(_number(made) > 0)]
                     for venue, made in picked.values()]
            result.append([groups.setdefault(team, len(groups)), pairs])
    return result
