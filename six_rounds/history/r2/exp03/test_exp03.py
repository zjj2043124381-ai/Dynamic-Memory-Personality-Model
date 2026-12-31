import json, subprocess, sys, unittest
from pathlib import Path
class TestExp03(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=Path(__file__).parent; subprocess.run([sys.executable,str(cls.d/'run_exp03.py'),'--out',str(cls.d/'summary.json')],check=True,capture_output=True,text=True); cls.o=json.loads((cls.d/'summary.json').read_text())
    def test_arms_and_status(self):
        self.assertEqual(self.o['status'],'PARTIAL'); self.assertTrue(self.o['synthetic_only']); self.assertIn('online_q',self.o['arms']); self.assertEqual(len(self.o['arms']),6)
    def test_split_and_budget(self):
        self.assertEqual(self.o['protocol']['calibration_range'],[60,89]); self.assertEqual(self.o['protocol']['test_range'],[90,149]); self.assertTrue(all(v['max']<=8 for v in self.o['per_arm_costs'].values()))
    def test_ci(self):
        self.assertIn('tri_mechanism',self.o['online_q_vs_other_logloss_delta_ci']); self.assertEqual(self.o['online_q_vs_other_logloss_delta_ci']['tri_mechanism']['n_persons'],96)
if __name__=='__main__': unittest.main()
