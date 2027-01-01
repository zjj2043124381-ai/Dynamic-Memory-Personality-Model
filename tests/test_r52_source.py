"""Only synthetic histories. No release archives or filesystem writes."""
from datetime import date, timedelta
from hashlib import sha256
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

from research.round52 import source as src


DAY = date(2017, 3, 15)
HEADER = 'Institution,Course,actor.id,verb.display,timestamp\n'


def event(actor, offset, course='C1', institution='BR'):
    return institution, course, actor, DAY+timedelta(days=offset)


def ten(code, offset=0, institution='BR'):
    return [event(institution+code+str(j), offset, code, institution) for j in range(10)]


class CourseClock(TestCase):
    def test_period_edges_actions_and_day_month(self):
        rows = StringIO('idUsr,action,timesp\n'
                        'a, vIewed ,01/05/2017 12:00:00\n'
                        'b,viewed,30/06/2017 23:59:59\n'
                        'c,viewed,01/07/2017 00:00:00\n'
                        'd,viewed,01/01/2018 00:00:00\n'
                        'e,viewed,01/07/2018 00:00:00\n'
                        'f,previewed,01/05/2017 11:30:00\n')
        for k, want in enumerate([['a','b'], ['c'], ['d']], 1):
            rows.seek(0)
            got = list(src.brazil(rows, 'M1'+str(k)))
            self.assertEqual([r[2] for r in got], want)
            if k == 1:
                self.assertEqual(got[0][-1], date(2017, 5, 1))

    def test_tenth_distinct_start_and_all_window_boundaries(self):
        early = [event(str(j), -1) for j in range(9)]
        with self.assertRaises(ValueError):
            src.assemble(early*4, 'dev')
        rows = early*4+[event('x',0), event('x',20), event('x',20),
                        event('0',20), event('x',21), event('0',28),
                        event('z',3), event('z',27), event('1',21)]
        blocks, sizes, courses = src.assemble(reversed(rows), 'dev')
        self.assertEqual(courses,[dict(institution='BR',course='C1',day0=DAY.isoformat(),n=3)])
        self.assertEqual(sizes['scored'],3)
        want = {'x':[[1]+[0]*19+[1],1], '0':[[0]*20+[1],0],
                'z':[[0]*3+[1]+[0]*17,1]}
        ids = sorted(want, key=lambda u: sha256(('r52|order|'+u).encode()).digest())
        self.assertEqual(blocks, [['fit',[want[u] for u in ids]]])

    def test_future_cannot_qualify_or_reassign_a_person(self):
        # Same person qualifies for C1 and F1 on the same date, then C3.
        prefix = ten('F1') + ten('C1') + ten('C3',365)
        prefix += [event('shared',1,'C1'),event('shared',1,'F1'),event('shared',365,'C3')]
        suffix = [event('shared',21,'F1'),event('shared',392,'C3'),event('late',26,'C1')]
        frozen = src.assemble(prefix, 'dev')
        self.assertEqual(src.assemble(reversed(prefix+suffix), 'dev'), frozen)
        blocks, sizes, courses = frozen
        self.assertEqual([x['course'] for x in courses], ['C1','F1','C3'])
        self.assertEqual([len(rows) for _,rows in blocks], [11,10,10])
        self.assertEqual(sizes['partitions'], {'fit':21,'cal':10})
        modified, new_sizes, new_courses = src.assemble(prefix+[event('shared',27)],'dev')
        self.assertEqual((new_sizes,new_courses), (sizes,courses))
        for (_, before), (_, after) in zip(blocks, modified):
            self.assertEqual([x for x,_ in before], [x for x,_ in after])
        self.assertEqual(sum(y for _, rows in modified for _, y in rows),1)

    def test_earliest_decision_precedes_lexical_course_and_late_only_event(self):
        rows = ten('S1')+ten('C1',10)+ten('F1',-10)
        rows += [event('p',0,'S1'),event('p',20,'C1'),event('p',11,'F1')]
        _, counts, courses = src.assemble(reversed(rows),'dev')
        self.assertEqual(counts['scored'],31)
        self.assertEqual([(c['course'],c['n']) for c in courses],
                         [('F1',10),('S1',11),('C1',10)])

    def test_utc_dates_bank_order_and_passive_events(self):
        events = list(src.ileda(StringIO(HEADER+
            'UL,a,007, Viewed ,2023-02-01T00:02:01+02:00\n'
            'SU,b,008,viewed,2023-01-31T23:59:59Z\n'
            'SU,b,008,received,2023-02-01T01:00:00Z\n'
            'SU,b,008,attained grade for,2023-02-02T03:00:00Z\n')))
        self.assertEqual(events,[('UL','a','007',date(2023,1,31)),
                                 ('SU','b','008',date(2023,1,31))])
        rows = [r for j,school in enumerate(('UL','UEF','SU','BMU'))
                for c in ('z','a') for r in ten(c,j,school)]
        blocks, sizes, courses = src.assemble(rows, 'test')
        self.assertEqual([bank for bank,_ in blocks],list('AABBAABB'))
        self.assertEqual([m['course'] for m in courses],['a','z']*4)
        self.assertEqual(sizes['partitions'], {'A':40,'B':40})

    def test_non_view_record_cannot_hide_actor_collision(self):
        rows = StringIO(HEADER+'BMU,X,u,viewed,2023-01-01T01:00:00Z\n'
                        'BMU,Y,u,submitted,2023-01-01T01:05:00Z\n')
        with self.assertRaises(ValueError):
            list(src.ileda(rows))
        with self.assertRaises(ValueError):
            list(src.ileda(StringIO('actor.id,timestamp\n')))
        with self.assertRaises(ValueError):
            src.assemble(ten('C1'), 'holdout')

    def test_reject_wrong_archive_before_parsing(self):
        for stage,other in [('dev','test'), ('test','dev')]:
            with patch.object(src, 'digest', return_value=src.ARCHIVES[other]):
                with self.assertRaises(ValueError):
                    src.build('no-file', 'no-output', stage)
