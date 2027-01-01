import json,unittest
from exp04_persistent_erasure_r31 import run_round,ROUND
class T(unittest.TestCase):
 @classmethod
 def setUpClass(cls): cls.r=run_round(ROUND)
 def test_status(self): self.assertEqual(self.r['status'],'PARTIAL'); self.assertEqual(self.r['release_gate'],'BLOCKED')
 def test_checks(self): self.assertTrue(self.r['all_checks'])
 def test_hash(self): self.assertEqual(self.r['final_hash'],run_round(ROUND)['final_hash'])
 def test_limits(self): self.assertFalse(self.r['checks']['rust_parity']); self.assertFalse(self.r['checks']['physical_erasure'])
 def test_json(self): json.dumps(self.r,allow_nan=False)
if __name__=='__main__': unittest.main()

