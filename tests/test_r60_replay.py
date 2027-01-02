"""R60 independent decoder adversarial fixtures. No private input."""
from hashlib import sha256
from itertools import count
import unittest
from unittest.mock import patch

from research.round60 import replay


def fixture(key, waves):
    """Assemble arbitrary projected columns without using the reader's struct."""
    if len(key) != 8:
        raise ValueError("fixture id")
    school = bytearray(b" "*36)
    flags = bytearray(b" "*18)
    scores = bytearray(b"?"*72)
    for wave,(site,status,raw) in waves.items():
        w = wave-1
        school[w*4:w*4+4] = site
        flags[w*2:w*2+2] = status.rjust(2)
        scores[w*8:w*8+8] = raw.rjust(8)
    line = key + bytes(school+flags+scores)
    if len(line) != 134:
        raise ValueError("fixture length")
    return line


def digest(key):
    return sha256(b"order60|"+key).hexdigest()


class IndependentReplayTests(unittest.TestCase):
    def test_file_order_singletons_and_all_nine_offsets(self):
        rows = [
            fixture(b"ABCD0001",{1:(b"0002",b"1",b"00123456")}),
            fixture(b"00000001",{w:(b"0001",b"1 ",str(10000*w).encode()) for w in range(1,10)})]
        self.assertEqual(replay.parse(iter(rows),"dev"),[
            [2,"ebe3b3174faff835ef2f2e8f3cc6d78c6733c8d76054b5ef2efc9ee32a84733c",[[1,12.3456]]],
            [1,digest(b"00000001"),[[w,float(w)] for w in range(1,10)]]])

    def test_no_foreign_or_bad_flag_label_read(self):
        line = fixture(b"00060001",{
            1:(b"0006",b"0",b"bad"),2:(b"0001",b"1",b"bad"),
            3:(b"0006",b"01",b"bad"),4:(b"0006",b"1",b".25"),
            5:(b"0006",b"-1",b"bad"),6:(b"9000",b"1",b"bad"),
            7:(b"0001",b"1",b"bad"),8:(b"0006",b"1",b"0"),
            9:(b"0006",b"1",b"206.0000")})
        self.assertEqual(replay.parse([line],"test"),
                         [[6,digest(b"00060001"),[[4,.25],[8,0.],[9,206.]]]])
        self.assertEqual(replay.parse([line],"dev"),[])

    def test_first_valid_school_not_first_scored_school(self):
        lines = [fixture(b"00000001",{1:(b"0001",b"0",b"X"),2:(b"0006",b"1",b"X")}),
                 fixture(b"00000002",{1:(b"9000",b"1",b"X"),2:(b"0009",b"1",b"2060000")}),
                 fixture(b"00000003",{1:(b"9999",b"1",b"X"),2:(b"0000",b"1",b"X"),
                                      3:(b"0006",b"1",b"X")})]
        self.assertEqual(replay.parse(lines,"test"),[[9,digest(b"00000002"),[[2,206.]]]])
        self.assertEqual(replay.parse(lines,"dev"),[])

    def test_every_split_and_raw_four_digit_hash(self):
        def site(n):
            code = f"{n:04d}".encode()
            return fixture(code+b"AB01",{1:(code,b"1",b"00100000")})
        selected = {}
        for n in count(1):
            code = f"{n:04d}".encode()
            selected.setdefault(sha256(b"R60|"+code).digest()[0]%5,n)
            if len(selected) == 5:
                break
        rows = [site(selected[k]) for k in (4,0,2,1,3)]+[site(8999)]
        dev = [r[0] for r in replay.parse(rows,"dev")]
        test = [r[0] for r in replay.parse(rows,"test")]
        self.assertEqual(dev[:3],[selected[k] for k in (0,2,1)])
        self.assertEqual(test[:2],[selected[k] for k in (4,3)])
        self.assertEqual((set(dev)&set(test),len(dev)+len(test)),(set(),6))
        self.assertIn(8999,dev+test)

    def test_partition_screen_precedes_score_access(self):
        for bad,wrong,right in ((b"0006","dev","test"),(b"0001","test","dev")):
            record = fixture(b"X     01",{1:(bad,b"1",b"INVALID!")})
            with patch.object(replay,"_score",side_effect=AssertionError("label touched")):
                self.assertEqual(replay.parse([record],wrong),[])
            with self.assertRaises(ValueError):
                replay.parse([record],right)

    def test_pseudo_schools_and_aliased_flags(self):
        for invalid in (b"0000",b"9000",b"9999",b"    ",b" 123",b"+001",b"-007",b"01A1"):
            row = fixture(b"00000101",{1:(invalid,b"1",b"BAD"),2:(invalid,b"1",b"BAD")})
            for stage in ("dev","test"):
                self.assertEqual(replay.parse([row],stage),[])

    def test_duplicate_even_if_ignored_or_cross_partition(self):
        a = fixture(b"ABCD0001",{})
        b = fixture(b"ABCD0001",{1:(b"0006",b"1",b"30000")})
        c = fixture(b"ABCD0001",{1:(b"0001",b"1",b"30000")})
        for lines in ((a,a),(a,b),(b,b),(b,c)):
            for stage in ("dev","test"):
                with self.assertRaises(ValueError):
                    replay.parse(lines,stage)

    def test_reject_invalid_selected_numeric_and_bad_projection(self):
        for code in (b"-0001",b"2060001",b"206.0001",b"1e-2",b"NaN",b"1_000",b""):
            with self.assertRaises(ValueError):
                replay.parse([fixture(b"ABCD9999",{1:(b"0001",b"1",code)})],"dev")
        for row in (b"a"*133,b"a"*135,b" "*134,"a"*134):
            with self.assertRaises(ValueError):
                replay.parse([row],"dev")
        with self.assertRaises(ValueError):
            replay.parse([],"fit")

    def test_raw_id_never_stripped_before_hashing(self):
        keys = (b" X000001",b"X000001 ")
        lines = [fixture(k,{2:(b"0002",b"1",b"17.5")}) for k in keys]
        rows = replay.parse(lines,"dev")
        self.assertEqual([r[1] for r in rows],[digest(k) for k in keys])
        self.assertNotEqual(rows[0][1],rows[1][1])
