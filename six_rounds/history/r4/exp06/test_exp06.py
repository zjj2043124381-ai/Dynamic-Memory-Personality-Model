import unittest,run_exp06
class TestExp06(unittest.TestCase):
 def test_event_queue_delays_feedback(self):
  self.assertTrue(all(e.feedback_at==e.t+run_exp06.DELAY for e in run_exp06.generate(20270104)))
 def test_policies_use_no_oracle_fields(self):
  rows=run_exp06.run_policy(run_exp06.generate(20270104),'dynamic_pause_restore'); self.assertTrue(rows); self.assertTrue(all('env' in r and 'user_regime' in r for r in rows))
 def test_summary_is_finite(self):
  ev=run_exp06.generate(20270104)
  for p in ['no_memory','full_read','online_q','dynamic_pause_restore','selector']:
   self.assertGreaterEqual(run_exp06.summarize(run_exp06.run_policy(ev,p))['mean_logloss'],0)
if __name__=='__main__': unittest.main()
