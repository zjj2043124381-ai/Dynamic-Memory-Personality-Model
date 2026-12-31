import unittest
from run_exp02 import simulate
class TestExp02(unittest.TestCase):
 def test_deterministic_and_fields(self):
  a=simulate(); b=simulate(); self.assertEqual(a,b); self.assertEqual(a["metadata"]["status"],"PARTIAL")
  for n in ["no_memory","full_read","risk_capped","mean_only"]:
   self.assertIn("p10_loss",a["results"][n]); self.assertGreaterEqual(a["results"][n]["service_coverage"],0.0); self.assertLessEqual(a["results"][n]["service_coverage"],1.0)
if __name__=="__main__": unittest.main()
