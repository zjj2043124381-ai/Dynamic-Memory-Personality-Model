import unittest, json
from pathlib import Path
import run_exp09
class T(unittest.TestCase):
    def test_status(self):
        r=run_exp09.run(); self.assertEqual(r['status'],'PARTIAL'); self.assertEqual(r['generators'],3)
    def test_controls(self):
        r=run_exp09.run(); p=r['persistent_personality_identification']; self.assertIn('surface_only_corr',p); self.assertEqual(len(r['behavior_prediction']['unseen_adaptation']),4)
if __name__=='__main__': unittest.main()
