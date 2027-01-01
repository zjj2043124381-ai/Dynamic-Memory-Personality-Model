"""Eedi train 3/4, with item + quiz role closure and a prospective account cut."""
from collections import Counter, defaultdict
import csv
from hashlib import file_digest, sha256
from io import TextIOWrapper
from itertools import groupby
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from dmpm.activation_cost import encode

SHA = "c7f01672360f1adeb3cf9507d72455d7be035bf897e4a167293e8938049800e1"
CUT = "2019-10-01"
PARTS = (32, 49, 71)


def bucket(kind, key):
    return sha256(f"r45|{kind}|{key}".encode("ascii")).digest()[0]


def partition(questions):
    """The question split is global, including rows outside the evaluation cohort."""
    roles, owner = {}, {}
    for quiz, items in questions.items():
        if len(items) > 100:
            continue
        value = bucket("quiz", quiz)
        role = "A" if value < 48 else "B" if value < 96 else "C"
        roles[quiz] = role
        for item in items:
            owner[item] = min(role, owner.get(item, "C"))
    return roles, owner


def read(z, path, expected):
    with z.open("data/"+path+"_task_3_4.csv") as f:
        rows = csv.reader(TextIOWrapper(f, encoding="utf-8-sig"))
        if next(rows) != expected.split():
            raise ValueError("unexpected fields")
        yield from rows


def ingest(path):
    with open(path, "rb") as f:
        if file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("unexpected archive")
    with ZipFile(path) as z:
        subjects = {int(q): PARTS.index(json.loads(s)[1]) for q, s in
                    read(z, "metadata/question_metadata", "QuestionId SubjectId")}
        meta = {}
        header = "AnswerId DateAnswered Confidence GroupId QuizId SchemeOfWorkId"
        for key, stamp, _, _, quiz, _ in read(z, "metadata/answer_metadata", header):
            if int(key) in meta or len(stamp) < 16:
                raise ValueError("ambiguous answer")
            meta[int(key)] = stamp[:16], int(quiz)
        students, questions = defaultdict(list), defaultdict(set)
        header = "QuestionId UserId AnswerId IsCorrect CorrectAnswer AnswerValue"
        for q, user, key, y, _, _ in read(z, "train_data/train", header):
            t, quiz = meta.pop(int(key))
            q = int(q)
            if y not in ("0", "1"):
                raise ValueError("invalid label")
            students[int(user)].append((t, q, quiz, subjects[q], int(y)))
            questions[quiz].add(q)
    if len(students) != 4918 or len(subjects) != 948 or len(questions) != 120:
        raise ValueError("unexpected membership")
    return students, questions


def packet(rows, side, roles, owner, dropped):
    if len({row[1] for row in rows}) != len(rows):
        raise ValueError("repeated account/item")
    fit, minutes = [], []
    for t, group in groupby(sorted(rows), lambda row: row[0]):
        targets, context = [], []
        for _, q, quiz, part, y in group:
            role = roles.get(quiz)
            if role is None:
                dropped["ambiguous"] += 1
            elif owner[q] != role:
                dropped["cross_role"] += 1
            elif side is None:
                if t < CUT and role == "C":
                    fit.append([part, y])
                else:
                    dropped["fit_sealed_or_late"] += 1
            elif role == "C":
                context.append([quiz, part, y])
            elif role == side:
                targets.append([part, y])
            else:
                dropped["other_pool"] += 1
        if context or targets:
            minutes.append([targets, context])
    return fit if side is None else minutes


def prepare(path, folder):
    students, questions = ingest(path)
    roles, owner = partition(questions)
    fit, panels = [], {"A": [], "B": []}
    flow, counts = Counter(), Counter()
    used_q, used_s = defaultdict(set), defaultdict(set)
    for u, rows in sorted(students.items()):
        side = None if min(rows)[0] < CUT else "A" if bucket("user", u) < 128 else "B"
        h = packet(rows, side, roles, owner, counts)
        if side is None:
            fit.extend(h)
            flow["fit" if h else "empty_fit"] += 1
        elif any(y for y, _ in h):
            panels[side].append(h)
            flow[side] += 1
        else:
            flow["no_target_"+side] += 1
            counts["unused_context"] += sum(len(c) for _, c in h)
            continue
        for t, q, b, _, _ in rows:
            r = roles.get(b)
            if (r and owner[q] == r and (r == "C" or r == side)
                    and (side or t < CUT)):
                used_q[r].add(q)
                used_s[r].add(b)
    for sets in used_q, used_s:
        if sum(map(len, sets.values())) != len(set().union(*sets.values())):
            raise ValueError("cross-role exposure")
    if min(flow["A"], flow["B"]) < 100:
        raise ValueError("insufficient test accounts")
    test = panels["A"]+panels["B"]
    support = {}
    for side, a in panels.items():
        support[side] = dict(accounts=len(a), minutes=sum(bool(y) for h in a for y, _ in h),
                             targets=sum(len(y) for h in a for y, _ in h),
                             context=sum(len(c) for h in a for _, c in h))
    n = sum(map(len, students.values()))
    if n != sum(counts.values())+len(fit)+sum(v["targets"]+v["context"] for v in support.values()):
        raise ValueError("row conservation")
    manifest = dict(source=SHA, flow=flow, dropped=counts, support=support, original=n,
                    fit_rows=len(fit), questions={k: len(v) for k, v in used_q.items()},
                    quizzes={k: len(v) for k, v in used_s.items()}, hashes={})
    root = Path(folder)
    root.mkdir(exist_ok=True)
    for key, data in (("fit", fit), ("test", test), ("manifest", manifest)):
        body = encode(data)
        with (root/key).open("xb") as f:
            f.write(body)
        if key != "manifest":
            manifest["hashes"][key] = sha256(body).hexdigest()
        else:
            print("manifest", sha256(body).hexdigest())
    return manifest


if __name__ == "__main__":
    print(prepare(*sys.argv[1:]))
