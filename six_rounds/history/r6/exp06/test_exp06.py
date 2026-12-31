import json,unittest
from pathlib import Path

class R6Exp06Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path(__file__).with_name('results.json')
        cls.report=json.loads(p.read_text(encoding='utf-8'))
    def test_all_generators_and_conditions(self):
        self.assertEqual(set(self.report['results']), {'A','B','C','D'})
        for g in self.report['results'].values():
            self.assertEqual(set(g['conditions']), {'stable','environment_change','user_change','both_changes'})
            for cond in g['conditions'].values():
                self.assertEqual(set(cond['arms']), {'no_memory','full_read','online_q','dynamic_separated'})
                for m in cond['arms'].values():
                    self.assertIn('test_logloss',m); self.assertLessEqual(m['reads'], 120*100)
    def test_no_oracle_contract(self):
        self.assertNotIn('env_shift', self.report['policy_observes'])
        self.assertNotIn('user_shift', self.report['policy_observes'])
        self.assertIn('truth_state', self.report['policy_does_not_observe'])
        self.assertEqual(self.report['status'],'PARTIAL')
        self.assertEqual(self.report['evidence'],'synthetic_only')

if __name__=='__main__': unittest.main()
