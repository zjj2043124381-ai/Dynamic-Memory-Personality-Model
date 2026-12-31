import json, unittest
from pathlib import Path
from build_casino_ledger import build
MANIFEST=Path(r'inputs/casino_observed_manifest.json')
class TestCaSiNoRound2(unittest.TestCase):
    def test_person_grouped_split_has_no_overlap(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            result=build(MANIFEST,Path(td))
            self.assertEqual(result['status'],'PARTIAL')
            self.assertEqual(result['paired_future_status'],'BLOCKED')
            self.assertEqual(result['split']['person_overlap'],0)
            rows=(Path(td)/'observed_person_grouped_ledger.jsonl').read_text(encoding='utf-8').splitlines()
            self.assertEqual(len(rows),1016)
            parsed=[json.loads(x) for x in rows]
            self.assertEqual({x['split'] for x in parsed},{'train','holdout'})
            self.assertTrue(all(x['paired_future_status']=='BLOCKED' for x in parsed))
    def test_withdrawal_cascade_marks_derived_cache(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            build(MANIFEST,Path(td))
            fixture=json.loads((Path(td)/'synthetic_withdrawal_fixture.json').read_text(encoding='utf-8'))
            self.assertEqual(fixture['status'],'PARTIAL')
            self.assertTrue(any(e.get('cache_kind')=='summary' for e in fixture['events']))
            case=next(c for c in fixture['cases'] if c['kind']=='withdraw')
            self.assertFalse(case['visible']['p0-e1'])
            self.assertFalse(case['visible']['p0-sum1'])
            self.assertTrue(fixture['limitations'])
if __name__=='__main__': unittest.main()
