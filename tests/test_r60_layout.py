"""Synthetic layout only. Do not open a private archive or invoke PowerShell."""
from hashlib import sha256
from pathlib import Path
import unittest
from unittest.mock import patch

from research.round60 import layout


def fixture():
    lines = [
        r"FILE HANDLE FHAND /NAME='D:\childK5p.dat' /LRECL=5009.",
        "DATA LIST FILE=FHAND FIXED RECORDS = 27 TABLE", "/1",
        "  CHILDID 1-8 (A)", "  PARENTID 9-16 (A)"]
    for i in range(9):
        lines += [f"  S{i+1}_ID {24+i*4}-{27+i*4} (A)",
                  f"  X{i+1}MTHFLG {1698+i*2}-{1699+i*2}",
                  f"  X{i+1}MSCALK5 {1867+i*8}-{1874+i*8}  (4)"]
    lines += ["/2", "  X3MTHFLG 1702-1703", "  CHILDID 1-8 (A)"]
    return "\r\n".join(lines).encode("ascii")


class LayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.script = Path(layout.__file__).with_name("stream.ps1").read_text(encoding="utf-8")
        cls.meta = fixture()

    def test_static_alignment(self):
        with patch.object(Path, "read_bytes", return_value=self.meta), \
                patch.object(layout, "_SPS", sha256(self.meta).hexdigest()):
            data = layout.verify("synthetic.sps")
        self.assertEqual(data["zero_based_offset_length"],
                         [[0, 8], [23, 36], [1697, 18], [1866, 72]])
        self.assertEqual((data["projected_bytes"], data["fields"]), (134, 28))
        self.assertEqual(data, dict(sps_sha256=sha256(self.meta).hexdigest(),
                                    **layout._check(self.meta, self.script.replace("\n", "\r\n"))))

    def test_unpinned_file_fails(self):
        with patch.object(Path, "read_bytes", return_value=self.meta):
            with self.assertRaisesRegex(ValueError, "digest"):
                layout.verify("synthetic.sps")

    def test_wrong_middle_column_format_or_record(self):
        for old, new in ((b"27 TABLE", b"26 TABLE"), (b"5009.", b"5008."),
                         (b"1-8 (A)", b"2-9 (A)"), (b"40-43 (A)", b"40-43"),
                         (b"1702-1703", b"1701-1702"), (b"1899-1906", b"1899-1907"),
                         (b"1931-1938  (4)", b"1931-1938 (3)"),
                         (b"X3MTHFLG", b"OTHER"), (b"S8_ID", b"S7_ID")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                layout._check(self.meta.replace(old, new, 1), self.script)

    def test_wrong_script_projection_and_selection(self):
        for old, new in (("1866,72", "1867,72"), ("23,36", "23,35"),
                         ("1697,18", "23,36"), ("%27 -eq 0", "%27 -eq 1"),
                         ("18174*27", "18175*27"), ("ASCII", "UTF8"),
                         ("$rows++", "$rows++\nWrite-Output $line")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                layout._check(self.meta, self.script.replace(old, new))
