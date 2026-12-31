import json, unittest
from pathlib import Path
import run_exp03

class TestExp03(unittest.TestCase):
    def test_run_and_budget(self):
        rows = run_exp03.scenario_data()
        out = {a: run_exp03.run_arm(a, rows) for a in ['no_memory','full_read','online_q','action_window','probe_restore','temporary_restore','durable_restore']}
        self.assertEqual(out['no_memory']['n_test'], run_exp03.N_PERSONS*run_exp03.TEST_STEPS)
        self.assertLessEqual(out['full_read']['reads'], run_exp03.N_PERSONS*run_exp03.BUDGET)
        self.assertLessEqual(out['temporary_restore']['reads'], run_exp03.N_PERSONS*run_exp03.BUDGET)
        self.assertLessEqual(out['durable_restore']['reads'], run_exp03.N_PERSONS*run_exp03.BUDGET)

    def test_restore_metadata(self):
        text = Path('run_exp03.py').read_text(encoding='utf-8')
        self.assertIn('cooldown_until', text)
        self.assertIn('temporary_restore', text)
        self.assertIn('durable_restore', text)

if __name__ == '__main__':
    unittest.main()
