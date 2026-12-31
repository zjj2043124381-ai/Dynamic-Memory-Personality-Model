import json, subprocess, sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parent
class TestExp03(unittest.TestCase):
    def test_grid_and_baselines(self):
        subprocess.run([sys.executable,'run_exp03.py'],cwd=ROOT,check=True)
        d=json.loads((ROOT/'results.json').read_text())
        self.assertEqual(d['status'],'PARTIAL'); self.assertEqual(len(d['grid']),9)
        for n in ('constant','recent_only','long_memory','temporary_restore','durable_restore'):
            self.assertIn(n,d['grid'][0]['arms'])
if __name__=='__main__': unittest.main()
