import json,unittest
from pathlib import Path
import exp06_recovery_cost_r31 as e
class RecoveryTests(unittest.TestCase):
 def test_contract_and_tail_metrics(self):
  r=e.run(persons=8)
  self.assertEqual(r['status'],'PARTIAL'); self.assertEqual(r['release_gate'],'BLOCKED')
  for p in e.POLICIES:
   x=r['policies'][p]
   self.assertIn('worst_person_loss',x); self.assertIn('cvar95_loss',x); self.assertGreaterEqual(x['mean_cost'],0)
 def test_prefix_only_and_cost(self):
  r=e.run(persons=3)
  self.assertFalse(r['parameters']['future_features_used'])
  self.assertTrue(all(x.total_cost>=0 for x in [e.run_one(1,0,'reversal',p) for p in e.POLICIES]))
 def test_reversal_and_noise(self):
  rows=[e.run_one(3,0,s,p) for s in ('stable','reversal','transient_noise') for p in e.POLICIES]
  self.assertTrue(all(x.recovery_delay>=0 for x in rows)); self.assertTrue(any(x.scenario=='reversal' for x in rows))
if __name__=='__main__': unittest.main()


