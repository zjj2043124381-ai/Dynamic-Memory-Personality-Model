import json, subprocess, sys, unittest
from pathlib import Path
class TripleHoldoutTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(__file__).parent
        self.script=self.root/'run_exp04.py'
        self.result=self.root/'results.json'
        if not self.result.exists(): subprocess.run([sys.executable,str(self.script)],cwd=self.root,check=True)
    def test_run_and_schema(self):
        subprocess.run([sys.executable,str(self.script)],cwd=self.root,check=True)
        d=json.loads(self.result.read_text(encoding='utf-8'))
        self.assertEqual(d['status'],'PARTIAL'); self.assertTrue(d['synthetic_only']); self.assertEqual(d['heldout_source'],2)
        self.assertEqual(set(d['arms']),{'no_memory','full_read_equal_budget','online_q','action_window','dynamic_pause_restore'})
    def test_holdout_metadata(self):
        d=json.loads(self.result.read_text(encoding='utf-8'))
        self.assertEqual(d['train_persons'],60); self.assertEqual(d['test_persons'],60); self.assertEqual(d['calibration_steps'],80)
if __name__=='__main__': unittest.main()
