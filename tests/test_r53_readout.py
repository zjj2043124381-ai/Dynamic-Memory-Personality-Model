import json
from pathlib import Path
from unittest import TestCase
from research.round53 import ablation as a


class Readout(TestCase):
    def test_isolate_velocity(self):
        self.assertEqual(a.advance('110',(.05,0.,.05),.9,.2),
                         a.advance('111',(.05,0.,.05),.9,.2))
        self.assertNotEqual(a.advance('110',(.05,.02,.05),.1,.2),
                            a.advance('111',(.05,.02,.05),.1,.2))

    def test_gate_and_slow(self):
        z = .06,.02,.02
        fast,_,slow = a.advance('111',z,-.2,.2)
        self.assertAlmostEqual(fast,.25*.06-.02+.01)
        self.assertAlmostEqual(slow,.75*.02+.25*fast)
        self.assertEqual(a.advance('111',z,-.2,.2),a.advance('integral',z,-.2,.2))
        with self.assertRaises(ValueError):
            a.advance('abcd',z,0.,0.)

    def test_all_fixed_exposures(self):
        root = Path(__file__).resolve().parents[1]/'research'/'round53'
        summary = json.loads((root/'diagnostics.json').read_bytes())['ablation']
        main = json.loads((root/'results.json').read_bytes())
        self.assertEqual(summary['actions'],3*main['selected'])
        for name,source in [('fine','fresh_sign-reset'),('first_sign','fixed_sign-reset')]:
            self.assertAlmostEqual(summary['methods'][name]['charged_delta'],
                                   main['recipient_followup'][source]['charged']['delta'])
        self.assertEqual(summary['methods']['constant_up'],summary['methods']['first_sign'])
        for name,v in summary['methods'].items():
            self.assertLess(v['worst'],.008)
            self.assertLessEqual(v['up'],summary['actions'])
