import unittest
from importlib.util import find_spec

from research.round81 import source, context


@unittest.skipUnless(find_spec("pandas"), "metadata frame")
class EntireRoster(unittest.TestCase):
    def setUp(self):
        import pandas as pd
        self.df = pd.DataFrame(dict(IDSCHOOL=[1, 1, 5], IDSTUD=[1, 2, 3], label=[1, 1, 0]))
        self.col = next(f"VM{i:06d}" for i in range(20) if source.core.role(f"VM{i:06d}") == 0)
        self.df[self.col] = [1., 4., None]
        self.columns = [(self.col, 0, (0, 1, -1, 1), 1)]

    def test_anonymous_roster_includes_empty_histories(self):
        p = source.histories(self.df, "Z", self.columns)
        self.assertEqual(len(p), 3)
        self.assertEqual(p[-1][-1], [])
        self.df["label"] = [None, None, 1]
        self.assertEqual(p, source.histories(self.df.iloc[::-1], "Z", self.columns))

    def test_never_add_later_columns(self):
        with self.assertRaises(ValueError):
            source.histories(self.df, "Z", [(self.col, 1, (0, 1, -1, 1), 1)])
        with self.assertRaises(ValueError):
            source.histories(self.df, "Z", self.columns*2)

    def test_registers(self):
        self.assertEqual(set(source.PINS), set(source.GRADES))
        self.assertEqual(len(context.ARMS), 17)
        self.assertEqual(source.GRADES["NOR"], 9)
