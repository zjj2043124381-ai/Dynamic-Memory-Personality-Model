import json, unittest
from pathlib import Path
import run_exp10
class TestR3Exp10(unittest.TestCase):
    def test_deterministic(self):
        a=run_exp10.run(); b=run_exp10.run(); self.assertEqual(a,b)
    def test_holdout(self):
        r=run_exp10.run(); h=r['holdout']; self.assertEqual(h['train_tasks'],[0,1]); self.assertEqual(h['heldout_source'],2); self.assertEqual(h['adapt_events'],6)
    def test_separation(self):
        r=run_exp10.run(); self.assertTrue(r['separation_check']['behavior_and_trait_scored_separately']); self.assertEqual(r['status'],'PARTIAL')
if __name__=='__main__': unittest.main()
