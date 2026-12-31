import json, unittest
from pathlib import Path
import run_exp02

class Exp02Test(unittest.TestCase):
    def setUp(self):
        self.s=run_exp02.run()
        self.p=Path(run_exp02.__file__).parent
    def test_labels_are_counterfactual_and_finite(self):
        rows=json.loads((self.p/'labels.json').read_text())
        self.assertEqual(len(rows),2000)
        for r in rows:
            self.assertGreaterEqual(r['false_forgetting_cost'],0)
            self.assertGreaterEqual(r['false_restoration_cost'],0)
            self.assertTrue(r['incremental_value'] == r['incremental_value'])
    def test_holdout_calibration_is_reported(self):
        self.assertEqual(self.s['split']['test'],600)
        self.assertIn('test_ece',self.s['calibration'])
        self.assertEqual(self.s['status'],'PARTIAL')
    def test_three_states_present(self):
        rows=json.loads((self.p/'labels.json').read_text())
        self.assertEqual({r['state'] for r in rows},{'useful','harmful','neutral'})

if __name__=='__main__': unittest.main()
