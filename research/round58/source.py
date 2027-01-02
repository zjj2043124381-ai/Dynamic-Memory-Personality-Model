"""Private team-season importer. Keep only previous binary outcomes and venue."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256, file_digest
from pathlib import Path

from research.round54.source import packet

PAST = "b348aee83a76f9b8d39e7abe00ab16d98dbf518390309107e35dacbaff0f111f"
NEW = "bc87b30a6cdca4918892b61cf887381d6a28ac893f7f150ce22f26baf57ea4b9"


def bucket(team):
    return int(sha256(f"R58|{team}".encode("ascii")).hexdigest(), 16) % 5


def records(path, expected):
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("source changed")
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def select(iterator, forbidden, training):
    rosters, dates = defaultdict(set), defaultdict(set)
    day = defaultdict(dict)
    counts = Counter()
    for row in iterator:
        counts["rows"] += 1
        fields = [row[k] for k in ("team_id", "athlete_id", "game_id")]
        if not all(x.isdecimal() for x in fields):
            counts["invalid"] += 1
            continue
        t, u, g = map(int, fields)
        d = row["game_date"]
        dates[t].add(d)
        rosters[u].add(t)
        if (bucket(t) < 3) != training or u in forbidden:
            continue
        if row["did_not_play"] != "false" or not float(row["minutes"] or 0) >= 1:
            continue
        key = t, u
        if d in day[key] and day[key][d][0] <= g:
            continue
        day[key][d] = g, row["home_away"], row["three_point_field_goals_made"]
    schools = {}
    data = {"fit": [], "cal": []} if training else []
    counts["prior_overlap_ids"] = len(set(rosters).intersection(forbidden))
    counts["all_team_ids"] = len(dates)
    for (team, player), games in sorted(day.items()):
        if len(rosters[player]) != 1:
            counts["multi_team_entries"] += 1
            continue
        if len(dates[team]) < 15:
            counts["limited_schedule"] += 1
            continue
        if len(games) < 2:
            counts["singletons"] += 1
            continue
        events = []
        for d, (_, venue, result) in sorted(games.items()):
            made = float(result)
            if not made.is_integer() or made < 0 or venue not in ("home", "away"):
                raise ValueError("invalid selected game")
            events.append([int(venue == "home"), int(made > 0)])
        group = schools.setdefault(team, len(schools))
        part = ("fit" if bucket(team) < 2 else "cal") if training else "test"
        block = data[part] if training else data
        block.append([group, events])
        counts.update(scored=1, forecasts=len(events)-1, short=int(len(events) <= 9))
        counts[part] += 1
    counts["teams"] = len(schools)
    if training:
        for role in data:
            counts[role+"_teams"] = len({g for g, _ in data[role]})
    return data, dict(counts)


def build(folder, dest, stage):
    folder = Path(folder)
    if stage == "dev":
        data, stats = select(records(folder/"past.csv", PAST), set(), True)
        return packet(dest, stage, PAST, data, stats)
    if stage != "test":
        raise ValueError("invalid stage")
    prior = {int(row["athlete_id"]) for row in records(folder/"past.csv", PAST)
             if row["athlete_id"].isdecimal()}
    data, stats = select(records(folder/"box.csv", NEW), prior, False)
    return packet(dest, stage, NEW, data, stats)
