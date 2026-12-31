import unittest
from dmpm.event_ledger import Event, validate_ledger, withdrawal_closure, active_at

class EventLedgerTests(unittest.TestCase):
    def events(self):
        return (
            Event("e0","p","root","s",1,derivation_hash="h0"),
            Event("e1","p","root","s",2,("e0",),available_at=1,derivation_hash="h1"),
            Event("e2","p","root2","s2",1,derivation_hash="h2"),
            Event("e3","p","root2","s2",1,("e2",),available_at=1,derivation_hash="h3"),
        )
    def test_schema_and_active(self):
        rows=self.events(); validate_ledger(rows)
        self.assertEqual(active_at(rows,0), ("e0","e2"))
    def test_withdrawal_closure(self):
        rows=self.events()
        self.assertEqual(withdrawal_closure(rows,("e0",)), frozenset({"e0","e1"}))
        self.assertEqual(active_at(rows,2,("e0",)), ("e2","e3"))
    def test_missing_parent_rejected(self):
        with self.assertRaises(ValueError):
            validate_ledger((Event("e","p","r","s",1,("missing",),derivation_hash="h"),))
if __name__=="__main__": unittest.main()
