"""Check optimized and exploratory paths on the versioned aggregates and toy data."""
from hashlib import sha256
import json
from itertools import product
import unittest

from dmpm import school_memory as m
from research.round59 import compact, reentry, verify


def read(name):
    return json.loads((verify.HERE/(name+".json")).read_bytes())


class CompactTests(unittest.TestCase):
    def test_all_toy_paths(self):
        rows = [[1,list(enumerate(seq,1))] for seq in product((37.,50.,62.),repeat=6)]
        model = read("lock")["models"]["1"]
        self.assertEqual(compact.check(rows,model),5*len(rows))
        self.assertEqual(compact.losses(rows,model,"compact"),m.losses(rows,model,"adaptive"))

    def test_compiled_ledger_and_two_phase_gate(self):
        bill = read("compact_budget")
        self.assertEqual(sha256(verify.encode(bill)+b"\n").hexdigest(),verify.SIDE)
        self.assertEqual(bill["scores"]["compact"],read("budget")["scores"]["adaptive"])
        for phase in ("serve","full"):
            for k in compact.ARMS:
                self.assertEqual(len(bill[phase]["arms"][k]["runs"]),3)
            for k in ("window","logit","base"):
                self.assertFalse(bill[phase]["paired_cost_pass"][k])

    def test_early_and_recovery(self):
        a = read("reentry")["panels"]
        for k in ("credit","repair","positive_twice","never_return"):
            self.assertEqual(a["short"][k]["gap_vs_adaptive"],0)
        self.assertGreater(a["short"]["adaptive"]["gap_vs_base"]["mean"],0)
        self.assertLess(a["short"]["skip_first"]["gap_vs_base"]["mean"],0)
        self.assertLess(a["short"]["skip_first"]["reached"],a["short"]["adaptive"]["reached"])
        self.assertGreater(a["all"]["credit"]["gain_vs_never"],0)
        self.assertLess(a["all"]["repair"]["gain_vs_never"],0)

    def test_reentry_aggregates(self):
        for k,x in read("reentry")["panels"].items():
            main = read("results")["panels"][k]
            self.assertEqual(x["adaptive"]["reached"],main["counts"]["reached"])
            self.assertEqual(x["adaptive"]["returned"],main["counts"]["returned"])
            self.assertAlmostEqual(x["adaptive"]["gap_vs_base"]["mean"],
                                   main["arms"]["adaptive"]["vs_base"]["gap"],places=13)
            self.assertAlmostEqual(x["adaptive"]["gain_vs_never"],
                                   -main["arms"]["never_return"]["adaptive_minus"]["gap"],places=13)

    def test_future_invariance(self):
        model = read("lock")["models"]["1"]
        seq = [[1,36.],[2,52.],[3,63.],[4,58.]]
        for k in reentry.MODES:
            a = list(reentry.path(seq,model,k))
            b = list(reentry.path(seq[:-1]+[[4,19.],[6,55.]],model,k))
            self.assertEqual([x[2] for x in a],[x[2] for x in b[:3]])
