import unittest
from dmpm.public_import import import_observed_rows, validate_observed_records, synthetic_fixture

class PublicImportTests(unittest.TestCase):
    def rows(self):
        return [dict(person_id="p",event_root="d",decision_id="u1",
                     source_cluster="casino-v1",paraphrase_cluster="u1",
                     ordinal_index=0,observation="hello")]
    def test_observed_rows_are_hashed_and_not_counterfactual(self):
        rows=import_observed_rows(self.rows(),dataset_id="CaSiNo",
            corpus_version="v1",license_id="CC-BY-4.0",
            source_url="https://convokit.cornell.edu/documentation/casino-corpus.html",
            preprocessing_hash="a"*64,input_hash="b"*64,split_hash="c"*64)
        validate_observed_records(rows)
        self.assertEqual(rows[0].label_status,"observed_future")
        self.assertEqual(len(rows[0].observation_hash),64)
    def test_synthetic_fixture_is_explicit(self):
        rows=synthetic_fixture()
        self.assertTrue(rows[0]["synthetic_fixture"])
        self.assertEqual(rows[0]["label_status"],"paired_future")
    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            import_observed_rows(self.rows()+self.rows(),dataset_id="CaSiNo",
                corpus_version="v1",license_id="CC-BY-4.0",source_url="url",
                preprocessing_hash="a"*64,input_hash="b"*64,split_hash="c"*64)

if __name__=="__main__": unittest.main()
