"""No public-release student records are required."""
import unittest
from research.round59 import source, reentry
from dmpm import school_memory as m


def sample(school,scores,uid=b"001C"):
    row = bytearray(b" "*2519)
    key = f"{school:04}".encode()
    row[:8] = key+uid
    for (pos,at),score in zip(source.FIELDS,scores):
        row[pos:pos+4] = key
        row[at:at+6] = score.rjust(6)
    return bytes(row)


class Source(unittest.TestCase):
    def setUp(self):
        self.s = next(x for x in range(1,100) if source.split(x)=="test")

    def test_scoring(self):
        row = sample(self.s,[b"44.78",b"-9",b" ",b"53234",b"0"])
        self.assertEqual(source.extract([row],"test")[0],[[self.s,[[1,44.78],[4,53.234]]]])
        self.assertEqual(source.extract([row],"dev")[0],[])

    def test_move_and_return(self):
        row = bytearray(sample(self.s,[b"50.8",b"61.0",b"49.0"]))
        row[20:24] = b"9999"
        self.assertEqual(source.extract([bytes(row)],"test")[0][0][1],[[1,50.8],[3,49.]])

    def test_reject(self):
        row = sample(self.s,[b"40."])
        self.assertEqual(source.extract([row],"test")[0],[])
        with self.assertRaises(ValueError):
            source.extract([row,row],"test")
        with self.assertRaises(ValueError):
            source.extract([row],"bad")
        with self.assertRaises(ValueError):
            source.extract([sample(self.s,[b"nan"])],"test")
        with self.assertRaises(ValueError):
            source.extract([sample(self.s,[b"101."])],"test")
        with self.assertRaises(ValueError):
            m.fit([[self.s,[[1,60.],[2,45.]]]])

    def test_controls(self):
        seq = [[1,48.],[2,52.],[4,35.],[6,41.]]
        c = next(m.contexts(seq))
        model = {k:[0.]*len(m.features(c,k)) for k in m.HEADS}
        model["cells"] = {m.cell(c,.5):.03}
        result = reentry.report([[1,seq],[2,seq[:2]]],model)
        self.assertEqual(result["panels"]["short"]["skip_first"]["reached"],0)
        self.assertEqual(result["panels"]["short"]["adaptive"]["reached"],1)
        for key in ("credit","repair","positive_twice"):
            self.assertEqual(result["panels"]["short"][key]["gap_vs_adaptive"],0)

    def test_source_hash_and_model_stage(self):
        self.assertEqual(len(source.HASHES),6)
        self.assertEqual(source.SPAN*21409,1591930422)
        with self.assertRaises(ValueError):
            source.split(9999)
        with self.assertRaises(ValueError):
            list(m.contexts([[1,45.],[1,60.]]))
