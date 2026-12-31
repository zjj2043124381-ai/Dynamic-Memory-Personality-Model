import unittest
from dmpm.observed_adapter import ObservedFutureRecord, manifest, pseudonymize, validate_observed

class ObservedAdapterTests(unittest.TestCase):
    def row(self, **changes):
        base=dict(dataset_id="casino",dataset_version="v1",terms_url="https://example.org/terms",
            terms_version="2026-01",consent_ref="terms-accepted",person_pseudo=pseudonymize("raw","local"),
            decision_id="d1",event_root="e1",source_cluster="s1",paraphrase_cluster="q1",
            decision_ts=2,available_at=1,label_end=3,observed_action="offer",outcome=1,
            service_ok=True,input_hash="i",runtime_lock_hash="r",seed_ledger_hash="s",
            budget_ledger_hash="b",code_sha="c",result_hash="z")
        base.update(changes)
        return ObservedFutureRecord(**base)
    def test_pseudonym_and_manifest(self):
        self.assertEqual(pseudonymize("raw","local"), pseudonymize("raw","local"))
        row=self.row(); validate_observed((row,))
        self.assertIn("observed_future", manifest((row,)))
    def test_rejects_paired_status_and_bad_terms(self):
        with self.assertRaises(ValueError): validate_observed((self.row(label_status="paired_future"),))
        with self.assertRaises(ValueError): validate_observed((self.row(terms_url="http://example.org"),))
    def test_rejects_future_window(self):
        with self.assertRaises(ValueError): validate_observed((self.row(available_at=4),))

if __name__=="__main__": unittest.main()
