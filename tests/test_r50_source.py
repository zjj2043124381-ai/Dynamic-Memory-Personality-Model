"""Synthetic temporal and identity barriers for the R50 OULAD adapter."""
from csv import DictWriter
from hashlib import sha256
from io import BytesIO, StringIO
from unittest import TestCase
from zipfile import ZipFile

from research.round50 import source as src


def registration(uid, module='AAA', term='2014J', start='1', end='?'):
    return dict(id_student=str(uid), code_module=module, code_presentation=term,
                date_registration=start, date_unregistration=end)


def assessment(uid, index='101', day='127', grade='40', banked='0'):
    return dict(id_student=str(uid), id_assessment=index, date_submitted=day,
                score=grade, is_banked=banked)


def activity(uid, day, clicks='7', module='AAA', term='2014J'):
    return dict(id_student=str(uid), code_module=module, code_presentation=term,
                date=str(day), sum_click=clicks)


def fixtures(registrations, events=None, clicks=None):
    # A due date on day 98 is history. A CMA on 99 is not a TMA.
    # The second future TMA is listed first to test the ID tiebreak.
    schedule = []
    for term, base in [('2014J', 100), ('2013J', 1000)]:
        for idx, module in enumerate(('AAA', 'BBB', 'DDD', 'EEE', 'FFF', 'GGG')):
            for code, day, kind in [(2, 120, 'TMA'), (1, 120, 'TMA'), (3, 98, 'TMA'),
                                    (0, 70, 'TMA'), (4, 99, 'CMA'), (5, 101, 'Exam')]:
                schedule.append(dict(code_module=module, code_presentation=term,
                                     id_assessment=str(base+idx*10+code),
                                     date=str(day), assessment_type=kind))
    return {'studentRegistration': registrations, 'assessments': schedule,
            'studentAssessment': events or [assessment(99999)],
            'studentVle': clicks or [activity(99999, 1)]}


def assemble(tables, term='2014J'):
    # Exercise the actual CSV reader, entirely in memory.
    buf = BytesIO()
    with ZipFile(buf, 'w') as z:
        for name, rows in tables.items():
            f = StringIO(newline='')
            writer = DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            z.writestr(name+'.csv', f.getvalue())
    with ZipFile(buf) as z:
        return src.assemble(z, term)


def forecasts(blocks):
    return [(bank, [row[0] for row in group]) for bank, group in blocks]


class SourceTests(TestCase):
    def test_calendar_roster_and_first_active_module(self):
        reg = [registration(1, 'BBB'), registration(1, start='98', end='99'),
               registration(2, 'BBB'), registration(2, end='98'),
               registration(3, start='99'), registration(4, start='?'),
               registration(5, term='2014B', module='CCC'), registration(5),
               registration(6, term='2013J', module='EEE'), registration(6),
               registration(7, start='-2', end=''), registration(7, term='2015B'),
               registration(8, module='CCC'), registration(9, start='')]
        chosen, counts = src.roster(reg, '2014J')
        self.assertEqual(chosen, {'1':'AAA', '2':'BBB', '7':'AAA'})
        self.assertEqual(counts, dict(registered=8, active=5, previous=2, new=3))
        self.assertEqual(src.roster(reg[::-1], '2014J'), (chosen, counts))
        self.assertEqual(src.roster(reg, '2013J')[0], {'6':'EEE'})
        # The known target excludes the student, without switching to BBB.
        blocks, meta = assemble(fixtures(reg, [assessment(1, day='98')]))
        self.assertEqual((meta['early'], meta['scored']), (1, 2))
        self.assertEqual(sorted(x[0][0] for _, group in blocks for x in group), ['AAA','BBB'])

    def test_submit_window_grade_and_transfer(self):
        for day, grade, banked, expected in [
                ('98','40','0',None), ('-1','85','1',None), ('98','58','1',None),
                ('99','39.99','0',[1, 0]), ('127','40','0',[1, 1]),
                ('127','?','0',[1, None]), ('124','','0',[1, None]),
                ('128','80','0',[0, None]), ('99','97','1',[0, None])]:
            with self.subTest(day=day, grade=grade, banked=banked):
                blocks, meta = assemble(fixtures([registration(1)],
                                                [assessment(1, '101', day, grade, banked)]))
                if expected is None:
                    self.assertEqual((blocks, meta['early']), ([], 1))
                else:
                    self.assertEqual(blocks[0][1][0][1:], expected)
                    self.assertEqual(meta['early'], 0)
        self.assertEqual(src.label(None, 120), (0, None))
        with self.assertRaises(ValueError):
            src.label(assessment(1, day='98'), 120)

    def test_no_lookahead_or_credit_for_banked_history(self):
        reg = [registration(1), registration(2, 'BBB')]
        events = [assessment(1, '100', '98', '1'), assessment(1, '103', '92', '95', '1'),
                  assessment(1, '102', '5'), assessment(1, '104', '15'),
                  assessment(1, '1001', '1'), assessment(2, '110', '99'),
                  assessment(1, '101', '127', '?'), assessment(2, '111', '119', '100')]
        before, m = assemble(fixtures(reg, events, [activity(1, 99)]))
        rows = {x[0][0]:x for _, group in before for x in group}
        self.assertEqual(rows['AAA'], [['AAA', 22, .5, [0]*14], 1, None])
        self.assertEqual(rows['BBB'], [['BBB', 22, 0., [0]*14], 1, 1])
        # Grading is revealed late, the other future submission disappears.
        events[0]['score'] = '100'
        events[-2]['score'] = '39'
        events.pop()
        reg[0]['date_unregistration'] = '99'
        after, m2 = assemble(fixtures(reg, events, [activity(1, 99, '0')]))
        self.assertEqual((forecasts(before), m), (forecasts(after), m2))
        self.assertNotEqual(before, after)
        self.assertEqual({x[0][0]:x[1:] for _, g in after for x in g},
                         {'AAA':[1, 0], 'BBB':[0, None]})

    def test_weekly_unique_positive_days_and_scope(self):
        days = [-2, 0, 1, 1, 7, 8, 15, 22, 45, 91, 92, 98, 99, 100]
        clicks = [activity(1, i) for i in days]
        clicks.extend([activity(1, 2, '0'), activity(1, 3, module='BBB'),
                       activity(1, 4, term='2013J'), activity(2, 5)])
        blocks, _ = assemble(fixtures([registration(1)], clicks=clicks))
        wanted = [len(set(days).intersection(range(i,i+7))) for i in range(1,99,7)]
        self.assertEqual(blocks[0][1][0][0][-1], wanted)
        self.assertEqual(src.weekly((1 << 98)-1), [7]*14)

    def test_pairing_uses_only_student_hash_module_and_bank(self):
        def hashed(tag, uid):
            return sha256(('r50|'+tag+'|'+str(uid)).encode('ascii')).digest()
        edges = {}
        for i in range(5000):
            b = hashed('split', i)[0]
            if b in (127, 128, 153, 154):
                edges[b] = i
        self.assertEqual(set(edges), {127, 128, 153, 154})
        for b, uid in edges.items():
            self.assertEqual(src.partition(str(uid), '2013J'), 'fit' if b < 154 else 'cal')
            self.assertEqual(src.partition(str(uid), '2014J'), 'A' if b < 128 else 'B')
        for term in ('2013J', '2014J'):
            ids = range(1, 28)
            reg = [registration(i, 'BBB' if i % 3 == 0 else 'AAA', term) for i in ids]
            # Unique active-day counts identify synthetic students in the packet.
            clicks = [activity(i, day, module=reg[i-1]['code_module'], term=term)
                      for i in ids for day in range(1, i+1)]
            observations, meta = assemble(fixtures(reg[::-1], clicks=clicks[::-1]), term)
            buckets = {}
            for i in ids:
                b = hashed('split',i)[0]
                bank = ('fit' if b < 154 else 'cal') if term == '2013J' else ('A' if b < 128 else 'B')
                buckets.setdefault((bank, reg[i-1]['code_module']), []).append(i)
            expected = []
            for (bank, module), values in sorted(buckets.items()):
                values.sort(key=lambda x:hashed('pair',x))
                for j in range(0, len(values), 2):
                    expected.append((bank, [(module,k) for k in values[j:j+2]]))
            actual = [(bank, [(x[0][0], sum(x[0][-1])) for x in group])
                      for bank, group in observations]
            self.assertEqual(actual, expected)
            self.assertEqual(meta['pairs']*2 + meta['singleton'], len(ids))
            self.assertGreater(meta['singleton'], 0)

    def test_malformed_grades_duplicates_and_flags_fail(self):
        for rows in ([assessment(1), assessment(1)], [assessment(1, banked='9')],
                     [assessment(1, grade='-1')], [assessment(1, grade='101')],
                     [assessment(1, grade='nan')]):
            with self.assertRaises(ValueError):
                assemble(fixtures([registration(1)], rows))
