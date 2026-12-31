import unittest
from dmpm.counterfactual_ledger import CounterfactualRecord, labels, validate_records, validate_split_closure

class CounterfactualTests(unittest.TestCase):
    def row(self, **kw):
        base=dict(run_id="r",person_id="p",decision_id="d",event_root="e",
            source_cluster="s",paraphrase_cluster="q",decision_ts=2,available_at=1,
            label_end=3,state_before_hash="state",policy_arm="full_read",
            read_action="read",trust_weight=.5,write_action="keep",forget_action="none",
            restore_action="none",rng_namespace="eval",seed_ledger_hash="seed",
            budget_ledger_hash="budget",runtime_lock_hash="runtime",code_sha="code",
            utility_execute=3.,utility_skip=1.,utility_keep=2.,utility_omit=-1.,
            utility_restore=0.,service_ok=True,label_status="paired_future",result_hash="result")
        base.update(kw)
        return CounterfactualRecord(**base)
    def test_labels_and_valid(self):
        row=self.row(); validate_records((row,))
        self.assertEqual(labels(row),{"delta_v":2.,"damage_omit":3.,"damage_restore":1.,"service":1})
    def test_future_window_rejected(self):
        with self.assertRaises(ValueError): validate_records((self.row(available_at=4),))

    def test_duplicate_arm_rejected(self):
        row=self.row()
        with self.assertRaises(ValueError): validate_records((row, row))

    def test_missing_service_rejected(self):
        with self.assertRaises(ValueError): validate_records((self.row(service_ok=None),))

    def test_split_closure(self):
        row=self.row()
        validate_split_closure((row,), {"p":"holdout"})
        with self.assertRaises(ValueError):
            validate_split_closure((row,), {})

if __name__=="__main__": unittest.main()
