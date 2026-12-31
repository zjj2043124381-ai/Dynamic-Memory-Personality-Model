import json, unittest
from pathlib import Path
import run_exp04

class TestExp04(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = run_exp04.main()
        cls.ledger = json.loads((Path(__file__).parent/'ledger.json').read_text(encoding='utf-8'))
    def test_status_is_partial(self): self.assertEqual(self.s['status'], 'PARTIAL')
    def test_unique_event_ids(self):
        ids=[r['event_id'] for r in self.ledger]; self.assertEqual(len(ids), len(set(ids)))
    def test_lineage_and_delay(self):
        self.assertTrue(all('event_root' in r and 'source_version' in r and 'feedback_delay' in r for r in self.ledger))
    def test_holdout_disjoint(self): self.assertTrue(self.s['participant_holdout']['disjoint'])
    def test_counterfactual_hashes(self): self.assertEqual(len(self.s['hashes']['counterfactual']), 64)
    def test_replay_repeatable(self):
        a=run_exp04.replay(self.ledger); b=run_exp04.replay(self.ledger)
        self.assertEqual(a,b)

if __name__ == '__main__': unittest.main()
