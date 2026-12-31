import json
import unittest
from pathlib import Path
import run_exp07

class Exp07Test(unittest.TestCase):
    def test_protocol_and_status(self):
        result = run_exp07.run()
        self.assertEqual(result['status'], 'PARTIAL')
        self.assertTrue(result['separation_check']['behavior_and_trait_scored_separately'])
        self.assertTrue(result['separation_check']['surface_negative_control_included'])
        self.assertIn('cross_generator_no_refit', result['behavior_prediction'])

    def test_report_replay_hash(self):
        result = run_exp07.run()
        report = Path(__file__).with_name('report.json')
        self.assertTrue(report.exists())
        loaded = json.loads(report.read_text(encoding='utf-8'))
        self.assertEqual(loaded['seed'], result['seed'])
        self.assertEqual(loaded['generators'], 2)

if __name__ == '__main__':
    unittest.main()
