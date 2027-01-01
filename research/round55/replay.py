"""Independent SLP cohort and sequence reconstruction for local verification.

Only the selected fold's scores are interpreted. The return value is private,
in memory, and intentionally excludes student identifiers and school names.
"""

import csv
import hashlib
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


_UNITS = ("bio", "chi", "eng", "geo", "his", "mat", "phy")
_EPOCH = datetime(2016, 1, 1)
_FOLD = ("test", "fit", "cal", "test")
_AUDIT_COUNTS = {"unseen": 1478, "mixed": 23, "shared": 13582}


def _records(path, fields):
    # Public unit files have a trailing empty column beyond the header.
    with path.open(encoding="utf-8-sig", newline="") as stream:
        source = csv.reader(stream)
        names = next(source)
        indexes = [names.index(field) for field in fields]
        for row in source:
            if not row:
                continue
            yield tuple(row[index] for index in indexes)


def _minute(stamp):
    elapsed = datetime.strptime(stamp, "%Y/%m/%d %H:%M") - _EPOCH
    return elapsed.days * 1440 + elapsed.seconds // 60


def _ratio(mark, maximum):
    try:
        numerator = float(mark)
        denominator = float(maximum)
    except ValueError:
        return None
    if not (0 < denominator < math.inf and 0 <= numerator <= denominator):
        return None
    return numerator / denominator


def _school_index(root, files):
    schools = {key for key, in _records(root / "school.csv", ["school_id"])}
    roster = {}
    for student, school in _records(root / "student.csv", ["student_id", "school_id"]):
        if school in schools:
            if student in roster:
                raise ValueError("duplicate student registration")
            roster[student] = school

    # Fold assignment uses all observed visits without conditioning on grades.
    times = {}
    visits = defaultdict(set)
    for path in files:
        for student, stamp in _records(path, ["student_id", "time_access"]):
            if student in roster:
                if stamp not in times:
                    times[stamp] = _minute(stamp)
                visits[student].add(times[stamp])
    counts = Counter(roster[student] for student, events in visits.items() if len(events) >= 10)

    def order(school):
        digest = hashlib.sha256(("R55|" + school).encode()).hexdigest()
        return -counts[school], digest

    ids = {school: index for index, school in enumerate(sorted(schools, key=order))}
    return {student: ids[school] for student, school in roster.items()}, times


def _sequence(records):
    sequence = []
    for minute in sorted(records):
        keys = records[minute]
        scores = [math.fsum(values) / len(values) for values in keys.values() if values]
        if not scores:
            continue
        subjects = {subject for subject, _, _ in keys}
        subject = subjects.pop() if len(subjects) == 1 else 7
        sequence.append([minute, subject, int(math.fsum(scores) / len(scores) >= 0.70)])
    return sequence


def _read(root, folds, audit=None):
    root = Path(root)
    files = [root / ("unit-" + unit + ".csv") for unit in _UNITS]
    index, times = _school_index(root, files)
    selected = {student: _FOLD[school % 4] for student, school in index.items()
                if _FOLD[school % 4] in folds}
    grades = defaultdict(lambda: defaultdict(dict))
    fields = ("student_id", "time_access", "exam_id", "question_id", "score", "full_score")
    for subject, path in enumerate(files):
        for student, stamp, exam, question, score, maximum in _records(path, fields):
            if student not in selected:
                continue
            keys = grades[student][times[stamp]]
            entries = keys.setdefault((subject, exam, question), [])
            ratio = _ratio(score, maximum)
            if ratio is not None:
                entries.append(ratio)
            if audit is not None:
                counts = audit[selected[student]]
                counts["rows"] += 1
                counts["invalid"] += int(ratio is None)
                counts["missing_full"] += int(maximum == "n.a.")
    return index, grades


def rebuild(root, stage):
    """Rebuild the development folds or the test list from the seven unit files."""
    if stage not in ("dev", "test"):
        raise ValueError("expected stage dev or test")
    output = {"test": []} if stage == "test" else {"fit": [], "cal": []}
    index, grades = _read(root, output)
    for student in sorted(grades, key=lambda person: (index[person], person)):
        series = _sequence(grades[student])
        if len(series) >= 2:
            school = index[student]
            output[_FOLD[school % 4]].append([school, series])
    return output["test"] if stage == "test" else output


def _duplicates(counts, keys, outcome):
    groups = [values for values in keys.values() if values]
    if not any(len(values) > 1 for values in groups):
        return False
    counts["repeated_minutes"] += 1
    counts["duplicate_rows"] += sum(len(values)-1 for values in groups)
    counts["conflicting_keys"] += sum(len(set(values)) > 1 for values in groups)
    options = {"first": [v[0] for v in groups], "last": [v[-1] for v in groups],
               "min": list(map(min, groups)), "max": list(map(max, groups)),
               "flat": [x for v in groups for x in v]}
    for mode, scores in options.items():
        counts["flip_" + mode] += int((math.fsum(scores)/len(scores) >= .70) != outcome)
    return True


def aggregate(root):
    """Post-unlock diagnostics. Return counts only, never IDs or observations.

    Development exposure includes context and target minutes for eligible
    people. Compare held-out target minutes against each development fold
    and their union. A shared key need not imply shared prediction features.
    """
    counts = {fold: Counter() for fold in ("fit", "cal", "test")}
    index, grades = _read(root, counts, counts)
    seen = {fold: (set(), set()) for fold in counts}
    targets = {}
    for student, records in grades.items():
        fold = _FOLD[index[student] % 4]
        c = counts[fold]
        sequence = _sequence(records)
        c["empty_minutes"] += len(records) - len(sequence)
        if len(sequence) < 2:
            continue
        c["people"] += 1
        c["forecasts"] += len(sequence) - 1
        repeated, short, same_day = False, False, False
        for pos, (minute, topic, outcome) in enumerate(sequence):
            keys = records[minute]
            exams, items = seen[fold]
            valid = [key for key, values in keys.items() if values]
            if not pos:
                if fold != "test":
                    exams.update(key[1] for key in valid)
                    items.update(key[2] for key in valid)
                continue
            exams.update(key[1] for key in valid)
            items.update(key[2] for key in valid)
            c["valid_keys"] += len(valid)
            c["mixed"] += int(topic == 7)
            c["partly_missing"] += int(len(valid) != len(keys))
            repeated |= _duplicates(c, keys, outcome)
            previous = sequence[pos-1][0]
            for threshold in (1, 5, 60):
                c[f"gap_le_{threshold}"] += int(minute - previous <= threshold)
            short |= minute - previous <= 5
            same_day |= minute//1440 == previous//1440
            c["same_day"] += int(minute//1440 == previous//1440)
        c["people_repeated"] += int(repeated)
        c["people_gap_le_5"] += int(short)
        c["people_same_day"] += int(same_day)
        if fold == "test":
            targets[student] = [minute for minute, _, _ in sequence[1:]]

    overlap = {}
    test_exams, test_items = seen["test"]
    counts["test"].update(unique_exams=len(test_exams), unique_items=len(test_items))
    for exposure in ("fit", "cal", "dev"):
        exams, items = seen[exposure] if exposure != "dev" else (
            seen["fit"][0] | seen["cal"][0], seen["fit"][1] | seen["cal"][1])
        c = Counter(shared_exams=len(test_exams & exams), shared_items=len(test_items & items))
        for student, minutes in targets.items():
            touched = False
            for minute in minutes:
                keys = [k for k, values in grades[student][minute].items() if values]
                shared = sum(k[2] in items for k in keys)
                c["shared_keys"] += shared
                c["minutes_with_shared_exam"] += int(any(k[1] in exams for k in keys))
                c["minutes_with_shared_item"] += int(shared > 0)
                c["minutes_all_items_shared"] += int(shared == len(keys))
                touched |= shared > 0
            c["people_with_shared_item"] += int(touched)
        overlap[exposure] = dict(c)
    return {"folds": {name: dict(c) for name, c in counts.items()}, "test_overlap": overlap}


def _target_groups(index, grades, model):
    """Filter *after* all forecasts. No question IDs enter the model."""
    from dmpm import virtual_memory as vm

    known = set()
    for student, records in grades.items():
        if _FOLD[index[student] % 4] != "test":
            series = _sequence(records)
            if len(series) >= 2:
                for minute, _, _ in series:
                    known.update(key[2] for key, marks in records[minute].items() if marks)

    groups = {name: [] for name in ("unseen", "mixed", "shared")}
    for student, records in grades.items():
        school = index[student]
        if _FOLD[school % 4] != "test":
            continue
        series = _sequence(records)
        if len(series) < 2:
            continue
        runs = {arm: list(vm.run(series, vm.subset(model, arm), arm, trace=True))
                for arm in vm.ARMS}
        if any(len(data) != len(series)-1 for data in runs.values()):
            raise ValueError("trajectory length mismatch")
        by_group = defaultdict(list)
        for position, (minute, _, _) in enumerate(series[1:]):
            items = {key[2] for key, marks in records[minute].items() if marks}
            if not items:
                raise ValueError("scored minute without a valid item")
            group = "unseen" if items.isdisjoint(known) else "shared" if items <= known else "mixed"
            by_group[group].append(position)
        for name, positions in by_group.items():
            losses = {arm: math.fsum(data[i][0] + data[i][1] for i in positions) / len(positions)
                      for arm, data in runs.items()}
            moves = sum(runs["virtual"][i][4][4] != 0 for i in positions)
            groups[name].append((school, len(positions), moves, losses))
    return groups


def exploratory(root, model):
    """Post hoc item exposure on the locked R55 test; membership is nonexclusive by person."""
    from dmpm import virtual_memory as vm

    index, grades = _read(root, ("fit", "cal", "test"))
    groups = _target_groups(index, grades, model)
    out = {}
    for group, entries in groups.items():
        n = sum(count for _, count, _, _ in entries)
        if n != _AUDIT_COUNTS[group]:
            raise ValueError("SLP item-exposure support differs from the post-unlock audit")
        panel = [losses for _, _, _, losses in entries]
        mean = {arm: math.fsum(row[arm] for row in panel) / len(panel) for arm in vm.ARMS}
        effects = {}
        for arm in ("center", "fixed", "logit"):
            delta = [row["virtual"] - row[arm] for row in panel]
            harmed = sum(d > vm.TOL for d in delta)
            improved = sum(d < -vm.TOL for d in delta)
            effects[arm] = dict(delta=math.fsum(delta)/len(delta), harmed=harmed,
                                improved=improved, tied=len(delta)-harmed-improved)
        out[group] = dict(people=len(panel), forecasts=n, schools=len({row[0] for row in entries}),
                          single_forecast=sum(row[1] == 1 for row in entries),
                          actions=sum(row[2] for row in entries),
                          people_reached=sum(row[2] > 0 for row in entries),
                          net=mean, virtual_minus=effects)
    return out
