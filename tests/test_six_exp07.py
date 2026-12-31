"""Synthetic graph checks independent of the archive and importer."""
import itertools
from hashlib import sha256
from io import BytesIO
import json
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from six_rounds import exp07


def fixture(edges="ab bc ba cd de ef fg gh hi jk"):
    return [dict(dialogue_id=i, person_ids=["fixture-" + x for x in pair],
                 label="private-outcome")
            for i, pair in enumerate(edges.split())]


class SplitAuditTests(unittest.TestCase):
    def test_no_archive(self):
        self.assertEqual(exp07.run()["status"], "BLOCKED")
        self.assertEqual(exp07.run(__file__)["status"], "BLOCKED")

    def test_first_deal_zip(self):
        lines = []
        for i, outcome in enumerate(["accept_deal", "other", "reject_deal", "walk_away"]):
            turns = [("a", "hello", None), ("b", "hello", None),
                     ("a", " Submit_Deal ", None), ("b", "", outcome),
                     ("c", "submit-deal", None), ("c", "", "accept_deal")]
            for speaker, text, data in turns:
                lines.append(json.dumps(dict(conversation_id=i, text=text, speaker=speaker,
                                            meta=dict(dialogue_id=i, data=data))))
        stream = BytesIO()
        with ZipFile(stream, "w") as archive:
            archive.writestr("casino-corpus/conversations.json", "[0,1,2,3]")
            archive.writestr("casino-corpus/speakers.json", '["a","b","c"]')
            archive.writestr("casino-corpus/utterances.jsonl", "\n".join(lines))
        raw = stream.getvalue()
        with self.assertRaises(ValueError):
            exp07._read_zip(raw)
        with patch.object(exp07, "ARCHIVE_SHA256", sha256(raw).hexdigest()):
            counts, rows = exp07._read_zip(raw)
        self.assertEqual(counts["analyzable_dialogues"], 3)
        self.assertEqual(rows, [dict(dialogue_id=i, person_ids={"a", "b"}) for i in (0, 2, 3)])

    def test_shared_partner_and_transitive_leakage(self):
        result = exp07.audit(fixture())
        self.assertEqual(result["largest_component_rows"], 9)
        rnd, pair, comp = (result["splits"][k] for k in ("random", "pair", "component"))
        self.assertEqual(rnd["shared_pairs"], 1)
        self.assertEqual((pair["groups"], pair["shared_pairs"]), (9, 0))
        self.assertEqual((pair["shared_speakers"], pair["exposed_holdout_rows"]), (2, 2))
        self.assertEqual((comp["groups"], comp["holdout_rows"]), (2, 1))
        self.assertEqual((comp["shared_speakers"], comp["exposed_holdout_rows"]), (0, 0))
        for split in (rnd, pair, comp):
            self.assertEqual(split["train_rows"] + split["holdout_rows"], 10)

    def test_order_labels_and_identifiers(self):
        rows = fixture()
        expected = exp07.audit(rows)
        for row in rows:
            row["person_ids"].reverse()
            row.pop("label")
        self.assertEqual(exp07.audit(reversed(rows)), expected)
        payload = json.dumps(expected)
        self.assertNotIn("fixture-", payload)
        self.assertNotIn("private-outcome", payload)

    def test_isolation_impossible(self):
        splits = exp07.audit(fixture("ab cd bc"))["splits"]
        self.assertEqual(splits["component"]["status"], "BLOCKED")
        self.assertGreater(splits["pair"]["shared_speakers"], 0)

    def test_nearest_size_against_exhaustive_subsets(self):
        for sizes in [(2, 3, 5, 9), (4, 7, 10), (1, 1, 3, 4, 5), (1, 8)]:
            n = sum(sizes)
            target = round(0.2 * n)
            groups = [set(range(sum(sizes[:i]), sum(sizes[:i+1]))) for i in range(len(sizes))]
            attainable = {sum(s) for k in range(1, len(sizes))
                          for s in itertools.combinations(sizes, k) if sum(s) <= n // 2}
            expected = min(attainable, key=lambda x: (abs(x - target), x))
            held = exp07._holdout(groups, n, target)
            self.assertEqual(len(held), expected)
            self.assertTrue(all(g <= held or g.isdisjoint(held) for g in groups))

    def test_purge_is_outcome_blind_and_accounts_for_dropped_edges(self):
        rows = [dict(dialogue_id=i, person_ids=[str(i), str(i+1)]) for i in range(200)]
        summary = exp07.audit(rows)["purged"]
        self.assertEqual(summary["shared_speakers"], 0)
        counts = [summary[k + "_rows"] for k in ("train", "holdout", "discarded")]
        self.assertTrue(min(counts) > 0)
        self.assertEqual(sum(counts), len(rows))
        self.assertEqual(summary, exp07.audit([dict(r, outcome=1) for r in reversed(rows)])["purged"])

    def test_invalid_rows(self):
        rows = fixture()
        for bad in [[], rows + rows, fixture("a ab"), fixture("aa bc"), fixture("abc de")]:
            with self.assertRaises(ValueError):
                exp07.audit(bad)


if __name__ == "__main__":
    unittest.main()
