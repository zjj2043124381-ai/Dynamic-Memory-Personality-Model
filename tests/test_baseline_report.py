import unittest
from dmpm.baseline_report import ARMS, BaselineRun, validate_runs

class BaselineReportTests(unittest.TestCase):
    def runs(self):
        return tuple(BaselineRun(strategy=s,state_repr_hash="state",candidate_set_hash="cand",
            tuning_split_hash="train",eval_split_hash="eval",reads=4,checks=2,writes=1,
            recoveries=1,cost=1.0,seed=i+1,runtime_id="runtime",code_commit="commit",
            metrics={"loss":.4},seed_ledger_hash="ledger") for i,s in enumerate(ARMS))
    def test_matched_runs(self): validate_runs(self.runs())
    def test_budget_mismatch(self):
        rows=list(self.runs()); rows[0]=BaselineRun(**{**rows[0].__dict__,"reads":5})
        with self.assertRaises(ValueError): validate_runs(rows)
    def test_hash_mismatch(self):
        rows=list(self.runs()); rows[1]=BaselineRun(**{**rows[1].__dict__,"candidate_set_hash":"other"})
        with self.assertRaises(ValueError): validate_runs(rows)

    def test_seed_ledger_and_metric_schema(self):
        rows=list(self.runs())
        rows[0]=BaselineRun(**{**rows[0].__dict__,"seed_ledger_hash":""})
        with self.assertRaises(ValueError): validate_runs(rows)
        rows=list(self.runs())
        rows[1]=BaselineRun(**{**rows[1].__dict__,"metrics":{}})
        with self.assertRaises(ValueError): validate_runs(rows)
if __name__=="__main__": unittest.main()
