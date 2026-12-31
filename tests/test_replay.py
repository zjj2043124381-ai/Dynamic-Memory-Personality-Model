import unittest
from dmpm.replay import ReplayRecord, dual_compare, result_hash, validate_replay

class ReplayTests(unittest.TestCase):
    def meta(self, **kw):
        base=dict(run_id="r",input_hash="i",split_hash="s",seed_ledger_hash="seed",
            budget_ledger_hash="budget",runtime_lock_hash="runtime",code_sha="code",
            command="run",implementation_id="a",result_hash="h")
        base.update(kw)
        return ReplayRecord(**base)
    def test_exact_and_tolerance(self):
        a=self.meta(); validate_replay(a,a)
        report=dual_compare({"x":[1.,2.]},{"x":[1.,2.000001]},atol=1e-5,rtol=0)
        self.assertAlmostEqual(report["max_abs"], 1e-6, places=5)
        self.assertAlmostEqual(report["max_rel"], 5e-7, places=5)
        self.assertEqual(report["agreement_hash"], result_hash({"x":[1.,2.]}))
    def test_mismatch_rejected(self):
        a=self.meta(); b=self.meta(result_hash="other")
        with self.assertRaises(ValueError): validate_replay(a,b)
        with self.assertRaises(ValueError): dual_compare({"x":1},{"x":"1"},atol=0,rtol=0)

if __name__=="__main__": unittest.main()
