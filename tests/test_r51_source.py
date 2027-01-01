"""Synthetic SNAP clocks and private packet invariants, no external inputs."""
from hashlib import sha256
from io import BytesIO
from tarfile import TarInfo
from unittest import TestCase
from unittest.mock import MagicMock, patch

from research.round51 import source


DAY = 86400
HEADER = b'ACTIONID\tUSERID\tTARGETID\tTIMESTAMP\n'


def sample(items):
    lines = [f'{i}\t{user}\t{target}\t{time}.0\n'.encode('ascii')
             for i, (user, target, time) in enumerate(items)]
    return BytesIO(HEADER+b''.join(lines))


def hashed(k, u):
    return sha256(f'r51|{k}|{u}'.encode('ascii')).digest()


class SourceTests(TestCase):
    def test_real_build_requires_both_banks_every_day_before_writing(self):
        users = {bank: [i for i in range(150) if source.partition(str(i),'test') == bank]
                 for bank in 'AB'}
        items = [(users[bank][d-8], 1, d*DAY) for d in range(8, 26) for bank in 'AB']
        full, _ = source.assemble(sample(items), 'test', require_complete=True)
        self.assertEqual([b for b, _ in full], ['A','B']*18)
        for missing in ([0], [11], [34,35]):
            partial = [v for j,v in enumerate(items) if j not in missing]
            self.assertEqual(len(source.assemble(sample(partial), 'test')[0]), len(partial))
            archive = MagicMock()
            archive.__iter__.return_value = [TarInfo(source.ACTIONS)]
            archive.extractfile.return_value = sample(partial)
            with patch.object(source, 'digest', return_value=source.ARCHIVE), \
                    patch.object(source.tarfile, 'open') as opened, \
                    patch.object(source.Path, 'mkdir') as mkdir:
                opened.return_value.__enter__.return_value = archive
                with self.assertRaisesRegex(ValueError, 'day and bank'):
                    source.build('synthetic', 'unused', 'test')
                mkdir.assert_not_called()

    def test_bins_duplicate_times_targets_and_no_identifiers(self):
        start = 3*DAY
        offsets = [(1, 0), (1, 0), (2, 0), (1, 1), (1, 14399), (1, 14400),
                   (2, DAY), (3, 2*DAY-1), (200, 2*DAY), (400, 4*DAY)]
        items = [('99001', target, start+t) for target,t in offsets]
        blocks, meta = source.assemble(sample(items[::-1]), 'dev')
        self.assertEqual(source.assemble(sample(items), 'dev'), (blocks, meta))
        self.assertEqual(meta['scored'], 1)
        self.assertEqual(blocks[0][1], [[[[4,1,0,0,0,0,1,0,0,0,0,1],
                                          [2,1,0,0,0,0,1,0,0,0,0,1], 3, 0, 2*DAY-1], 1]])
        self.assertNotIn(b'99001', source.encode([blocks, meta]))

    def test_return_interval_no_label_in_prefix(self):
        start = 4*DAY
        actions = [(7, 3, start+43199), (7, 5, start+2*DAY-1)]
        def panel(data):
            return source.assemble(sample(data), 'dev')[0][0][1][0]
        x, y = panel(actions)
        self.assertEqual((x[-2:], y), ([43199, 172799], 0))
        for dt, expected in [(2*DAY, 1), (4*DAY-1, 1), (4*DAY, 0), (7*DAY, 0)]:
            row = panel(actions + [(7, 123, start+dt)])
            self.assertEqual(row, [x, expected])
        # A timestamp before the global dev cutoff can still be too late for day 0.
        self.assertEqual(panel([(7, 3, 1), (7, 99, 4*DAY)])[1], 0)

    def test_prevent_late_entry_and_interleaved_future_metadata(self):
        stream = BytesIO(HEADER + b'bad-identifiers\t691200.0\n0\t31\t42\t5.0\n')
        self.assertEqual(list(source.events(stream, 8*DAY)), [('31', 5, 42)])
        data = [(1, 8, 0), (1, 9, 8*DAY), (2, 7, 5*DAY), (2, 9, 12*DAY),
                (3, 2, 8*DAY), (4, 2, 25*DAY+86399), (4, 2, 29*DAY-1),
                (5, 1, 26*DAY)]
        self.assertEqual(source.assemble(sample(data), 'dev')[1]['scored'], 1)
        # Pure in-memory fixture: earlier entrants cannot return as new accounts.
        blocks, meta = source.assemble(sample(data[::-1]), 'test')
        self.assertEqual(meta['scored'], 2)
        self.assertEqual([g[0][0][-2:] for _,g in blocks], [[0,0],[86399,86399]])
        self.assertEqual([g[0][1] for _,g in blocks], [0,1])

    def test_hash_split_and_causal_batch_order(self):
        for tag, cut, left, right, stage, day in [('fit',170,'fit','cal','dev',0),
                                                  ('bank',128,'A','B','test',8)]:
            found = {}
            for i in range(4096):
                b = hashed(tag,i)[0]
                if b in (cut-1, cut):
                    found[b] = source.partition(str(i),stage)
            self.assertEqual(found, {cut-1:left, cut:right})
            rows, expected = [], {}
            for uid in range(1, 75):
                bank = left if hashed(tag,uid)[0] < cut else right
                d = day+uid%3
                expected.setdefault((d,bank),[]).append(uid)
                rows.append((uid,3,d*DAY+uid))
            want = [(bank,sorted(ids,key=lambda i:hashed('order',i)))
                    for (_, bank), ids in sorted(expected.items())]
            blocks, counts = source.assemble(sample(rows[::-1]), stage)
            got = [(bank, [x[-2] for x,_ in batch]) for bank,batch in blocks]
            self.assertEqual(got, want)
            self.assertEqual(counts['scored'], 74)
            self.assertEqual(counts['blocks'], len(want))

    def test_reject_bad_schema_clock_and_unknown_stage(self):
        for raw in (b'wrong schema\n', HEADER, HEADER+b'1\ta\t3\t5.0\n',
                    HEADER+b'0\t1\t2\t-1\n', HEADER+b'1\t2\t3\tnan\n',
                    HEADER+b'0\t1\t2\t2.3.4\n', HEADER+b'0\t1\t2\t3\t4\n'):
            with self.assertRaises(ValueError):
                source.assemble(BytesIO(raw), 'dev')
        with self.assertRaises(ValueError):
            source.assemble(sample([(1, 1, 1)]), 'unknown')
        with self.assertRaises(ValueError):
            source.assemble(sample([(1, 1, 5*DAY)]), 'dev')
