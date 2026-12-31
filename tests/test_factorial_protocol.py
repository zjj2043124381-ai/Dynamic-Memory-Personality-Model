import unittest
from dmpm.factorial_protocol import CELL_IDS, validate_trials

class FactorialProtocolTests(unittest.TestCase):
    def rows(self):
        rows=[]
        for i,cid in enumerate(sorted(CELL_IDS)):
            rows.append(dict(cell_id=cid, query_id="q1", person_id="p1", event_root="e1",
                             decision_ts=2, available_ts=1, label_end=3,
                             split_manifest_hash="split", contract_hash="contract",
                             seed=i+1, budget=(2,1,1), read_used=cid[1]=="1",
                             state_before_hash="s", state_after_hash=("s" if cid.endswith("w0") else f"s{i}"),
                             output_hash=("same" if cid.startswith("r0") else cid)))
        return rows
    def test_valid_eight_cells(self):
        validate_trials(self.rows())
    def test_missing_cell(self):
        rows=self.rows()[:-1]
        with self.assertRaises(ValueError): validate_trials(rows)
    def test_future_window(self):
        rows=self.rows(); rows[0]=dict(rows[0], available_ts=4)
        with self.assertRaises(ValueError): validate_trials(rows)
    def test_write_disabled_state_change(self):
        rows=self.rows(); rows[0]=dict(rows[0], state_after_hash="changed")
        with self.assertRaises(ValueError): validate_trials(rows)

    def test_query_identity_mismatch(self):
        rows=self.rows(); rows[0]=dict(rows[0], person_id="other")
        with self.assertRaises(ValueError): validate_trials(rows)

if __name__=="__main__": unittest.main()
