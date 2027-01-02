"""Fictitious records only. No ECLS-K measurements or identifiers."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zlib

from research.round59.replay import rows


def bucket(school):
    return int(sha256(("R59|"+school).encode()).hexdigest()[:2], 16) % 5


def key(role):
    return next(f"{i:04}" for i in range(1, 999) if bucket(f"{i:04}") == role
                and (bucket(str(i)) < 3) != (role < 3))


def child(school, scores, other=()):
    line = bytearray(b" "*5302)
    line[:8] = (school+"001C").encode()
    for j, pos in enumerate((16, 20, 24, 28, 36, 44, 48), 1):
        line[pos:pos+4] = (school if j not in other else "9999").encode()
    for pos, score in zip((1091, 1327, 1557, 1787, 2001, 2255, 2513), scores):
        line[pos:pos+6] = str(score).rjust(6).encode()
    return bytes(line)+b"\r\n"+(b"x"*5302+b"\r\n")*14


def panel(payload, stage="dev", cut=False):
    with TemporaryDirectory() as folder:
        data = zlib.compressobj(wbits=-15)
        packed = data.compress(payload)+data.flush()
        if cut:
            packed = packed[:-5]
        for i, name in enumerate(("Childk8p.z01", "Childk8p.z02", "Childk8p.z03",
                                  "Childk8p.z04", "Childk8p.z05", "k8.zip")):
            data = packed[i*len(packed)//6:(i+1)*len(packed)//6]
            prefix = b"x"*46 if i == 0 else b""
            suffix = b"PK archive tail" if i == 5 and not cut else b""
            (Path(folder)/name).write_bytes(prefix+data+suffix)
        return rows(folder, stage)


class IndependentReplay(unittest.TestCase):
    def test_exact_fields_and_gaps(self):
        s = key(2)
        raw = child(s, [53210, "", "-9000", 0, "51.123", "bad", 67321], other=(6,))
        self.assertEqual(panel(raw), [[int(s), [[1, 53.21], [5, 51.123], [7, 67.321]]]])

    def test_all_seven_waves_and_exact_school(self):
        s = key(3)
        raw = child(s, list(range(1000, 8000, 1000)), other=(2, 5))
        self.assertEqual(panel(raw, "test"),
                         [[int(s), [[t, float(t)] for t in (1, 3, 4, 6, 7)]]])

    def test_keep_leading_zeros_and_physical_order(self):
        order = sorted((key(j) for j in range(5)), reverse=True)
        raw = b"".join(child(s, [1250, 2600]) for s in order)
        for stage in ("dev", "test"):
            self.assertEqual(panel(raw, stage), [[int(s), [[1, 1.25], [2, 2.6]]]
                             for s in order if (bucket(s) < 3) == (stage == "dev")])

    def test_exclude_before_scores_and_reject_singletons(self):
        raw = b"".join(child(s, ["bad", "bad"]) for s in ("9990", "0000", "A001", key(4)))
        self.assertEqual(panel(raw+child(key(1), [56000, -1])), [])
        with self.assertRaises(ValueError):
            panel(child(key(0), [1000, "NaN"]))

    def test_output_boundaries_and_incomplete_archive(self):
        data = child(key(1), [34000, 42000])
        self.assertEqual(len(panel((data*18)[:-2])), 18)
        with self.assertRaises(ValueError):
            panel(data, cut=True)
        with self.assertRaises(ValueError):
            panel(data+b"invalid\r\n")
        with self.assertRaises(ValueError):
            panel(data, stage="fit")
