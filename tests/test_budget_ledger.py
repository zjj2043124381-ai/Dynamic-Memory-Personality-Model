import unittest
from dmpm.budget_ledger import ARMS, BudgetRecord, COST_KEYS, validate_records

class BudgetLedgerTests(unittest.TestCase):
    def rows(self):
        out=[]
        for i,arm in enumerate(ARMS):
            alloc={k:10. for k in COST_KEYS}; actual={k:1. for k in COST_KEYS}
            out.append(BudgetRecord(run_id="r",replicate_id="rep",person_id="p",
                decision_id="d",arm_id=arm,budget_version="1",allocation=alloc,actual=actual,
                cost_components={"total":1.},budget_ledger_hash="b",runtime_lock_hash="r",
                seed_ledger_hash="s",code_sha="c"))
        return out
    def test_complete(self): validate_records(self.rows())
    def test_missing_arm(self):
        with self.assertRaises(ValueError): validate_records(self.rows()[:-1])
    def test_over_budget(self):
        rows=self.rows(); rows[0]=BudgetRecord(**{**rows[0].__dict__,"actual":{k:11. for k in COST_KEYS}})
        with self.assertRaises(ValueError): validate_records(rows)

    def test_empty_cost_components_rejected(self):
        rows=self.rows(); rows[0]=BudgetRecord(**{**rows[0].__dict__,"cost_components":{}})
        with self.assertRaises(ValueError): validate_records(rows)

if __name__=="__main__": unittest.main()
