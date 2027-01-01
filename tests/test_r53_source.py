"""Synthetic R53 coverage, eligibility and label-boundary tests. No release inputs."""
from hashlib import sha256
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

from research.round53 import source as s


HEADER = 'userId,moodleAction,course,dateTime\r\n'


def event(c, name, day, action='course_viewed', second=0):
    return f'{c}_{name},{action},{c},{(100+day)*86400+second}\r\n'


def records():
    # Nine earlier, distinct viewers never appear in the prefix again.
    # The late viewer covers all follow-up dates but is not a candidate.
    out = []
    for c in 'DCBA':
        out += [event(c,f'early{i}',-1,second=86399) for i in range(9)]
        out += [event(c,'first',0)]*5
        out += [event(c,'second',20,'course_module_viewed',86399)]
        out += [event(c,'grade',0,'grade_report_viewed'),event(c,'idle',2,'user_enrolment_created')]
        out += [event(c,'late',d) for d in range(21,49)]
    return out


def packet(lines):
    return s.assemble(StringIO(HEADER+''.join(lines)))


class Source(TestCase):
    def test_tenth_viewer_and_hash_order(self):
        rows = records()
        blocks, counts, courses = packet(rows)
        self.assertEqual(packet(reversed(rows)), (blocks,counts,courses))
        self.assertEqual(counts,dict(blocks=4,scored=8,partitions=dict.fromkeys('ABCD',2)))
        self.assertEqual([m['day0'] for m in courses],[100]*4)
        self.assertEqual([m['course'] for m in courses],list('ABCD'))
        self.assertEqual([c for c,actors in blocks],list('ABCD'))
        for course,actors in blocks:
            keys = ('first','second')
            ordered = sorted(keys,key=lambda name:sha256(
                f'r53|order|{course}_{name}'.encode()).digest())
            self.assertEqual([x.index(1) for x,y in actors],
                             [0 if k=='first' else 20 for k in ordered])
            for x,y in actors:
                self.assertEqual((len(x),sum(x),y),(49,1,[0]*4))

    def test_boundaries_and_no_roster_change_from_later_events(self):
        original, n0, c0 = packet(records())
        for day in [21,27,28,34,35,41,42,48,49]:
            raw = records()+[event('A','first',day,'course_module_viewed',86399),
                              event('A','new',21),event('A','early0',28)]
            blocks,n,c = packet(raw)
            self.assertEqual((n,c),(n0,c0))
            self.assertEqual([x[:21] for x,y in blocks[0][1]],
                             [x[:21] for x,y in original[0][1]])
            bits, labels = next(r for r in blocks[0][1] if r[0][0])
            self.assertEqual(labels,[int(j<=day<=j+6) for j in (21,28,35,42)])
            self.assertEqual(sum(bits),1+int(day<49))
            self.assertEqual(blocks[1:],original[1:])

    def test_repeat_actions_single_day_and_similar_names_excluded(self):
        rows = records()+[event('B','first',5,' COURSE_MODULE_VIEWED '),
                          event('B','first',5),event('B','first',5,second=123),
                          event('B','first',27,'course_module_instance_list_viewed'),
                          event('B','first',34,'attempt_viewed'),
                          event('B','first',35,'viewed')]
        blocks,_,_ = packet(rows)
        bits,labels = next(r for r in blocks[1][1] if r[0][0])
        self.assertEqual((sum(bits),bits[5],labels),(2,1,[0]*4))

    def test_fail_whole_panel_without_coverage_or_distinct_viewers(self):
        rows = records()
        rows.remove(event('C','late',38))
        with self.assertRaises(ValueError):
            packet(rows+[event('C','late',38,'grade_report_viewed'),event('C','late',75)])
        with self.assertRaises(ValueError):
            packet([row for row in records() if not row.startswith('B_')]+[event('B','only',0)]*20)

    def test_actor_collision_and_schema_rejected_even_on_nonviews(self):
        for bad in ['A_first,other,D,123\n','x,course_viewed,E,1\n',
                    'x,course_viewed,A,-1\n',',course_viewed,B,12\n','invalid\n']:
            with self.assertRaises(ValueError):
                packet(records()+[bad])
        with self.assertRaises(ValueError):
            s.assemble(StringIO('actor,action,course,time\n'))
        with patch.object(s,'digest',return_value='unregistered'):
            with self.assertRaises(ValueError):
                s.build('unused','unused')
