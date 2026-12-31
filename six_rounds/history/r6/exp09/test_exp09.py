import unittest,run_exp09
class T(unittest.TestCase):
 def test_status(self):
  r=run_exp09.run(); self.assertEqual(r['status'],'PARTIAL'); self.assertEqual(r['generators'],4)
 def test_separation(self):
  r=run_exp09.run(); p=r['persistent_personality_identification']; self.assertIn('later_task_trait_corr',p); self.assertTrue(r['separation_check']['crossfit_mimicry'])
 def test_controls(self):
  r=run_exp09.run(); self.assertEqual(len(r['behavior_prediction']['unseen_adaptation']),4); self.assertGreaterEqual(len(r['behavior_prediction']['crossfit_mimicry']),4)
if __name__=='__main__': unittest.main()
