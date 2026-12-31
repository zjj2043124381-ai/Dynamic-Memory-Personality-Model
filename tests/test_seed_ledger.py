import unittest
from dmpm.seed_ledger import SeedRecord, derive_seed, validate_records

class SeedLedgerTests(unittest.TestCase):
    def rows(self):
        common=dict(run_id="r",namespace="p0",split_hash="s",contract_hash="c",code_sha="a"*40)
        rows=[]
        for purpose,stream in (("exogenous","x"),("eval","e")):
            root=7+len(rows)
            rows.append(SeedRecord(stream_id=stream,purpose=purpose,root_seed=root,
                derived_seed=derive_seed(root,"p0",stream,"s","c"),**common))
        return rows
    def test_valid_and_drift(self):
        validate_records(self.rows())
        rows=self.rows(); rows[1]=SeedRecord(**{**rows[1].__dict__,"derived_seed":0})
        with self.assertRaises(ValueError): validate_records(rows)
    def test_duplicate_stream_rejected(self):
        rows=self.rows(); rows.append(rows[0])
        with self.assertRaises(ValueError): validate_records(rows)

if __name__=="__main__": unittest.main()
