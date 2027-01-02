"""Cross-check conditional witness couplings without importing the SQL backend."""
from itertools import permutations
import unittest

from research.round98.paired import paired


class PairedTests(unittest.TestCase):
    def test_bit_masks(self):
        # One bit per person, initial A+B dirty, each replay transfers one bit.
        positions = [(1, 4), (2, 4), (4, 8), (8, 1)]
        m = paired()
        for group, count in (("all", 2304), ("forced_A", 576)):
            counters = {name: [0]*5 for name in ("AC", "BC", "CD", "DA")}
            for order in permutations((1, 2, 4, 8)):
                if group == "forced_A" and order[0] != 1:
                    continue
                for schedule in permutations(range(4)):
                    vec = []
                    for allowed in (0, 15, 1, 2, 4, 8):
                        status = 3
                        trace = []
                        for mask, i in zip(order, schedule):
                            status &= ~mask
                            trace.append(status)
                            src, dest = positions[i]
                            if (1 << i) & allowed and status & src:
                                status |= dest
                            trace.append(status)
                        vec.append([sum(bool(p & n) for n in trace) for p in (1, 2, 4, 8)])
                    for j, key in enumerate(counters):
                        for i, vector in enumerate(vec[2:]):
                            diff = [a-b for a, b in zip(vec[int(i == j)], vector)]
                            counters[key][0] += sum(d > 0 for d in diff)
                            counters[key][1] += sum(d < 0 for d in diff)
                            counters[key][2] += sum(diff)
                            counters[key][3] += max(max(diff), 0)
                            counters[key][4] += sum(d for d in diff if d > 0)
            for key, expected in counters.items():
                row = m[group][key]
                self.assertEqual(row["n"], count)
                self.assertEqual(row["better"]+row["unchanged"]+row["worse"], count*4)
                self.assertEqual([row[k] for k in ("worse", "better", "sum_diff",
                                                   "peak", "positive")], expected)
                self.assertEqual(row["sum_diff"], 407 if group == "all" else 80)
