import json, unittest
from pathlib import Path
import run_exp03

class TestExp03(unittest.TestCase):
    def test_grid_and_budget(self):
        rows = run_exp03.scenario_data()
        for d in (1,3,6):
            for c in (2,4,8):
                out = run_exp03.run_arm('temporary_restore', rows, d, c)
                self.assertLessEqual(out['reads'], run_exp03.N_PERSONS * run_exp03.BUDGET)
                self.assertEqual(out['n_test'], run_exp03.N_PERSONS * run_exp03.TEST_STEPS)

    def test_result_status(self):
        run_exp03.main()
        payload = json.loads(Path(run_exp03.ROOT/'results.json').read_text(encoding='utf-8'))
        self.assertEqual(payload['status'], 'PARTIAL')
        self.assertEqual(len(payload['grid']), 9)
        self.assertEqual(payload['evidence'], 'synthetic_only')

if __name__ == '__main__':
    unittest.main()
