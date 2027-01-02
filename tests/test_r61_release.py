"""Offline release integrity, independent of research data access."""
import json
from hashlib import sha256
import unittest
from pathlib import Path

from research.round61 import verify, reserve, source, panels
from dmpm import permission_memory as m


class Release(unittest.TestCase):
    def test_snapshot(self):
        verify.check_sources()
        self.assertIn(verify.FIT,(verify.HERE/"MODEL_LOCK.md").read_text(encoding="utf8"))
        self.assertFalse((verify.HERE/"lock.json").exists())
        raw = (verify.HERE/"budget.json").read_bytes().replace(b"\r\n",b"\n")
        self.assertEqual(sha256(raw).hexdigest(),verify.BILL)
        self.assertEqual(m.ARMS,panels.ARMS)

    def test_reserve(self):
        self.assertTrue(reserve.cash(-.001,.0008))
        self.assertFalse(reserve.cash(-.0001,.0008))
        self.assertFalse(reserve.cash(.0001,.0008))
        obj = json.loads((verify.HERE/"reserve.json").read_bytes())
        primary = json.loads((verify.HERE/"safety.json").read_bytes())["domains"]["pisa"]
        matched = primary["panels"]["moved"]
        self.assertEqual(matched["people"],obj["people"])
        for label,k in (("registered","adaptive"),("stop","first_stop")):
            x = matched["risks"][k+"_minus_base"]
            y = obj["arms"][label]
            self.assertAlmostEqual(x["gap"],-y["mean_gain"])
            self.assertAlmostEqual(x["paired_cvar05"],y["tail"])
            self.assertEqual(x["harmed"],y["harmed"])

    def test_selection_and_not_training_on_test(self):
        self.assertEqual(source.assign([8,10,20,12],"P"),source.assign([12,20,10,8,8],"P"))
        with self.assertRaises(ValueError):
            m.fit([["J",1,"test","test",[1,1],["J8","J11"]]])

    def test_domains_and_privacy(self):
        for p in verify.HERE.glob("*.json"):
            data = json.loads(p.read_bytes())
            self.assertEqual((data["status"],data["release"]),("PARTIAL","BLOCKED"))
            self.assertNotIn("blocks",data)
        self.assertFalse(any(p.suffix.lower() in (".rda",".rdata",".csv") for p in verify.HERE.iterdir()))
