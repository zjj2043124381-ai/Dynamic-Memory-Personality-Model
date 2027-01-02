"""Post hoc decomposition of aggregate prediction error, in micro-Brier."""
import json
import unittest
from pathlib import Path


class RiskCalibration(unittest.TestCase):
    def test_symmetric_components(self):
        actions = json.loads((Path(__file__).parents[1]/"research"/"round60"/"results.json").read_bytes())["actions"]
        for stage,expected in [("recover",(-10.249,-21.589,-8.061)),
                               ("continue",(-9.405,-58.409,-12.308))]:
            a = actions[stage]
            r,h,g = (a["expected_"+k] for k in ("rate","conditional","gain"))
            s,j,v = (a["realized_"+k] for k in ("rate","conditional","gain"))
            parts = ((v+s*j)-(g+r*h),-(s-r)*(h+j)/2,-(j-h)*(s+r)/2)
            self.assertAlmostEqual(sum(parts),v-g,places=14)
            for delta,target in zip(parts,expected,strict=True):
                self.assertAlmostEqual(delta*1e6,target,delta=.001)
