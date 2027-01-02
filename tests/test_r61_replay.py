"""Tiny R-shaped objects in memory; no data archives or rdata needed."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from research.round61 import replay


class Column(list):
    @property
    def iloc(self):
        return self


def fixture():
    result = {}
    for key, tag in (("data.pisaMath", "M"), ("data.pisaRead", "R")):
        ids = [float(i) for i in range(11, 21)] if tag == "M" else [11.]+list(range(22, 31))
        data = dict(idstud=Column(ids), idschool=Column(range(1, 11)))
        # Frame order and metadata order intentionally disagree.
        names = [tag+suffix for suffix in ("03Q02", "01Q01", "03Q01")]
        for name, v in zip(reversed(names), (0, 0, 1), strict=True):
            data[name] = Column([v]*10)
        result[key+".rda"] = {key: dict(data=data, item=dict(item=Column(names)))}
    result["jsp728.RData"] = dict(jsp728=dict(
        school=Column(str(i) for i in range(1, 11)),
        mathAge11=Column(90.+i for i in range(10)), mathAge8=Column(40.+i for i in range(10))))
    return result


def run_fake(files, stage):
    reader = SimpleNamespace(read_rda=lambda p: files[Path(p).name])
    with patch.dict("sys.modules", {"rdata": reader}):
        return replay.build(".", stage)


class ReaderTests(unittest.TestCase):
    def test_order_school_sharing_and_original_position(self):
        files = fixture()
        dev, test = (run_fake(files, stage) for stage in ("dev", "test"))
        self.assertEqual([r[0] for r in dev], list("M"*6+"R"*6+"J"*6))
        self.assertEqual([r[0] for r in test], list("M"*4+"R"*3+"J"*4))
        pisa = [(2, "first"), (3, "first"), (4, "fit"), (7, "recover"),
                (9, "fit"), (10, "fit")]
        self.assertEqual([(s, f) for _, s, _, f, _, _ in dev], pisa*2+[
            (1, "first"), (2, "fit"), (4, "first"), (5, "recover"), (6, "fit"), (7, "fit")])
        self.assertEqual([r[1] for r in test], [1, 5, 6, 8, 5, 6, 8, 3, 8, 9, 10])
        self.assertTrue(all(r[3] == "test" for r in test))
        self.assertTrue({r[2] for r in test}.isdisjoint({r[2] for r in dev}))
        self.assertEqual(dev[0][2], sha256(b"seat61|M|12").hexdigest())
        self.assertEqual(dev[6][2], sha256(b"seat61|R|22").hexdigest())
        self.assertEqual(test[7][2], sha256(b"seat61|J|3").hexdigest())
        self.assertEqual(test[7][4:], [[42., 92.], ["J8", "J11"]])
        self.assertEqual(dev[0][4:], [[1., 0., 0.], ["M03", "M01", "M03"]])
        self.assertTrue(all(type(v) is float for r in dev+test for v in r[4]))

    def test_do_not_score_excluded_or_wrong_fold(self):
        files = fixture()
        files["data.pisaMath.rda"]["data.pisaMath"]["data"]["M03Q02"][0] = object()
        files["jsp728.RData"]["jsp728"]["mathAge11"][2] = object()
        files["data.pisaRead.rda"]["data.pisaRead"]["data"]["R03Q02"][0] = object()
        self.assertEqual(len(run_fake(files, "dev")), 18)
        files = fixture()
        files["data.pisaRead.rda"]["data.pisaRead"]["data"]["R03Q02"][0] = object()
        self.assertEqual(len(run_fake(files, "test")), 11)

    def test_reading_only_schools_belong_to_pooled_school_order(self):
        files = fixture()
        files["data.pisaMath.rda"]["data.pisaMath"]["data"]["idschool"][1] = 3
        dev = run_fake(files, "dev")
        self.assertEqual(sum(r[0] == "R" and r[1] == 2 and r[3] == "first" for r in dev), 1)
        self.assertEqual(sum(r[0] == "M" and r[1] == 3 and r[3] == "first" for r in dev), 2)

    def test_source_failures(self):
        with self.assertRaises(ValueError):
            run_fake({}, "fit")
        for field, pos, value in (("idstud", 1, 11.), ("idstud", 2, 5.7),
                                  ("idschool", 0, 8), ("M01Q01", 2, 2.)):
            files = fixture()
            files["data.pisaMath.rda"]["data.pisaMath"]["data"][field][pos] = value
            with self.assertRaises(ValueError):
                run_fake(files, "dev")
        files = fixture()
        files["jsp728.RData"]["jsp728"]["mathAge8"][0] = float("nan")
        with self.assertRaises(ValueError):
            run_fake(files, "dev")

    def test_metadata_controls_item_names_and_order(self):
        files = fixture()
        names = files["data.pisaRead.rda"]["data.pisaRead"]["item"]["item"]
        for invalid in ("R03Q01", "R03", "M03Q02"):
            names[0] = invalid
            with self.assertRaises(ValueError):
                run_fake(files, "dev")
