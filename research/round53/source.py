"""Unistudium R53. Private packets contain follow-up data. Slice before prediction."""
import csv
from hashlib import sha256
from io import TextIOWrapper
from pathlib import Path
import sys
from zipfile import ZipFile

from dmpm.activation_cost import encode
from research.round49.source import digest
from research.round50.source import read  # shared stage and integrity checks


ARCHIVE = '1b6abee439d669b4b101243e85cff5e778f11c22294385b8d84d5429b88863a1'
MEMBER = 'Unistudium_students_groups_logs_2022/unistudium_students_group_moodle_logs_2022.csv'
HEADER = ['userId','moodleAction','course','dateTime']
VIEWS = frozenset(('course_viewed','course_module_viewed'))
COURSES = ('A','B','C','D')
DAY = 86400
PREFIX = 21
SPAN = 49


def _order(uid):
    return sha256(('r53|order|'+uid).encode('utf-8')).digest()


def assemble(stream):
    """Form one fixed roster per course, independently of later participation.

    Day numbers are integer timestamp buckets, not verified calendar dates.
    Missing course coverage invalidates the entire design. Never condition
    individual eligibility on future activity.
    """
    rows = csv.reader(stream, strict=True)
    if next(rows, None) != HEADER:
        raise ValueError('wrong Unistudium schema')
    seen = {}
    days = {c:{} for c in COURSES}
    for row in rows:
        if len(row)!=4:
            raise ValueError('wrong event width')
        uid, action, course, ts = row
        if not uid.strip() or course not in days or not (ts.isascii() and ts.isdigit()):
            raise ValueError('invalid Unistudium metadata')
        if seen.setdefault(uid,course)!=course:
            raise ValueError('actor in more than one course')
        if action.strip().lower() in VIEWS:
            days[course].setdefault(uid,set()).add(int(ts)//DAY)

    blocks, courses, sizes = [], [], {}
    for course in COURSES:
        histories = days[course]
        if len(histories)<10:
            raise ValueError('insufficient distinct viewers')
        start = sorted(min(v) for v in histories.values())[9]
        # Evaluate data availability over ALL accounts, including late entrants.
        observed = set().union(*histories.values())
        if not all(start+i in observed for i in range(PREFIX,SPAN)):
            raise ValueError('incomplete course follow-up coverage')
        roster = []
        for uid in sorted(histories,key=_order):
            history = histories[uid]
            if not any(start+i in history for i in range(PREFIX)):
                continue
            bits = [int(start+i in history) for i in range(SPAN)]
            labels = [int(any(bits[j:j+7])) for j in range(PREFIX,SPAN,7)]
            roster.append([bits,labels])
        sizes[course] = len(roster)
        courses.append(dict(institution='UNIPG',course=course,day0=start,n=len(roster)))
        blocks.append([course,roster])
    counts = dict(scored=sum(sizes.values()),blocks=len(blocks),partitions=sizes)
    return blocks, counts, courses


def build(archive, output):
    if digest(archive)!=ARCHIVE:
        raise ValueError('wrong Unistudium archive')
    with ZipFile(archive) as z:
        if z.namelist().count(MEMBER)!=1:
            raise ValueError('missing or ambiguous event table')
        with z.open(MEMBER) as raw:
            with TextIOWrapper(raw,encoding='utf-8-sig',newline='') as stream:
                blocks, counts, courses = assemble(stream)
    root = Path(output)
    root.mkdir(exist_ok=False)
    (root/'blocks').write_bytes(encode(blocks))
    meta = dict(stage='test',sha256=digest(root/'blocks'),counts=counts,courses=courses)
    (root/'manifest').write_bytes(encode(meta))
    return meta


if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit('usage: python -B -m research.round53.source ARCHIVE OUTPUT')
    print(build(*sys.argv[1:]))
