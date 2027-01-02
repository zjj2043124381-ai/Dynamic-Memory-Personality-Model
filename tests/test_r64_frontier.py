import unittest

from research.round64 import frontier


class TestThreshold(unittest.TestCase):
    def test_exact_boundary(self):
        for i in range(1,10):
            for j in range(1,51):
                p=i/10
                b=j/100000.
                for s in (-1,1):
                    d=frontier.minimum(b,p,s)
                    for y in (0,1):
                        loss=b+.00003+(p+s*d-y)**2-(p-y)**2
                        self.assertAlmostEqual(loss,0 if (s==1)==bool(y) else 2*d,places=14)
                    self.assertGreater(2*d,b)

    def test_mirror(self):
        self.assertAlmostEqual(frontier.minimum(.0003,.6,1),frontier.minimum(.0003,.4,-1))
        self.assertIsNone(frontier.minimum(.008,.01,-1))
        self.assertAlmostEqual(frontier.minimum(.25,.5,1,0),.5)

    def test_invalid(self):
        for p in (0,1,float('inf'),float('nan')):
            with self.assertRaises(ValueError):
                frontier.minimum(.1,p,1)
        for s in (0,True,2):
            with self.assertRaises(ValueError):
                frontier.minimum(.1,.5,s)
