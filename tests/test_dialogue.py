"""Tiny, invented fixtures only. Do not redistribute the RealPref data."""

import io
import math
import unittest
from collections import Counter
from copy import deepcopy
from unittest.mock import patch
from zipfile import ZipFile

from dmpm import dialogue as d


def fixture():
    u = "00001"
    history = ["Pref_0", "Event_1_session_2", "Pref_1", "Random_session_5"]
    return {
        "context_history_index.json": {"mix_5_0": {u: history}},
        d._path(u, "pref_conversation"): {
            "Pref_0": {"4": {"session_1": [{"user": "Tea"}], "session_2": [{"user": "cream"}]}},
            "Pref_1": {"4": {"session_1": [{"user": "cycle north"}]}},
        },
        d._path(u, "event_conversation"): {
            "1": {"session_2": [{"user": "picnic", "assistant": "tea cream cycle"}]}
        },
        "random_conversation.json": {"session_5": [{"user": "ocean"}]},
        d._path(u, "qa"): {
            "Pref_0": {"Query": "Tea?", "Correct_Answer": "C",
                       "MCQ_options": {"A": "south", "B": "tart", "C": "cream", "D": "tea"}},
            "Pref_1": {"Query": "Cycle?", "Correct_Answer": "B",
                       "MCQ_options": {"A": "green", "B": "north", "C": "ocean", "D": "bike"}}
        }
    }


class DialogueTests(unittest.TestCase):
    def test_split_by_profile(self):
        dev, test = d.split()
        self.assertEqual((len(dev), len(test)), (40, 60))
        self.assertEqual(set(dev + test), set(d.USERS))
        self.assertFalse(set(dev) & set(test))

    def test_all_candidates_and_only_user_words(self):
        names, docs = d.history(fixture(), "00001", *d.MAIN)
        self.assertEqual(len(names), 4)
        self.assertEqual(docs, [Counter(tea=1, cream=1), Counter(picnic=1),
                                Counter(cycle=1, north=1), Counter(ocean=1)])

    def test_reject_missing_and_repeated_sources(self):
        for replacement in ([], ["Pref_0", "Pref_0", "Pref_1"]):
            data = fixture()
            data["context_history_index.json"]["mix_5_0"]["00001"] = replacement
            with self.assertRaises(ValueError):
                d.history(data, "00001", *d.MAIN)

    def test_target_and_options_cannot_change_retrieval(self):
        data = fixture()
        base = d.profile(data, "00001", d.MAIN)
        self.assertEqual((base["plain"], base["retrieved"]), (1, 1))
        # Tea has three tied non-sources with four tied options each.
        # For cycle, one of the three distractors forces a wrong answer.
        self.assertAlmostEqual(base["source_removed"], (.25 + (2/3)*.25) / 2)
        for item in data[d._path("00001", "qa")].values():
            item.update(Preference="tea cycle", Explanation="cycle", Correct_Answer="A",
                        MCQ_options={"A": "nothing", "B": "cream", "C": "north", "D": "tea"})
        edited = d.profile(data, "00001", d.MAIN)
        for name in ("plain", "fixed32", "reverse32", "shuffle32", "top3"):
            self.assertEqual(edited[name], base[name])
        self.assertEqual(edited["retrieved"], 0)

    def test_development_reads_no_answers(self):
        data = fixture()
        for item in data[d._path("00001", "qa")].values():
            q = item["Query"]
            item.clear()
            item["Query"] = q
        row = d.profile(data, "00001", d.MAIN, tuning=True)
        self.assertEqual(row, dict.fromkeys(d.GRID, 1))

    def test_query_terms_binary_and_length_normalization(self):
        docs = [Counter(blue=1), Counter(blue=1, green=2)]
        scores = d.bm25(docs, "blue BLUE!")
        self.assertAlmostEqual(scores[0], math.log(3/2.5)*2.2/(1+1.2*(.25+.75/2)))
        self.assertGreater(scores[0], scores[1])
        self.assertEqual(scores, d.bm25(docs, "blue"))
        self.assertEqual(d.bm25([Counter(), Counter()], "x"), [0, 0])

    def test_fractional_ties_independent_of_order(self):
        self.assertEqual(d.ranks([0, 0, 0, 0], 3), .25)
        self.assertEqual(d.ranks([0, 2, 0, 0, 0], 2, 3), .5)
        self.assertEqual(d.ranks([0, 1, 1], 0, 2), 0)
        self.assertEqual(d.ranks([1, 0, 1], 0), .5)

    def test_discount_and_order_controls(self):
        forward, backward, permuted = d._orders("00001", 4)
        self.assertEqual(forward, [3, 2, 1, 0])
        self.assertEqual(sorted(permuted), backward)
        x = [1, 1, 1, 1]
        self.assertEqual(d.reweight(x, forward, 1), [.125, .25, .5, 1])
        self.assertEqual(d.reweight(x, backward, None), x)
        self.assertEqual(d.reweight(x, backward, 1), [1, .5, .25, .125])
        for bad in [0, -1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                d.reweight(x, forward, bad)
        with self.assertRaises(ValueError):
            d.reweight(x, [-1, 0, 1, 2], 2)

    def test_suffix_alone_does_not_reorder_old_blocks(self):
        scores = [2, 3, 6, 1, 4]
        a = d.reweight(scores, [4, 3, 2, 1, 0], 32)
        b = d.reweight(scores, [304, 303, 302, 301, 300], 32)
        for x, y in zip(a, b):
            self.assertAlmostEqual(x * 2 ** (-300/32), y)

    def test_paired_profile_units(self):
        rows = [{"a": k, "b": 0} for k in (.1, .1, 0, -.1)]
        result = d.paired(rows, "a", "b")
        self.assertAlmostEqual(result["gain"], .025)
        self.assertEqual((result["better"], result["worse"]), (2, 1))
        self.assertEqual(result, d.paired(rows, "a", "b"))

    def test_tie_in_development_uses_no_discount(self):
        data = fixture()
        for key in list(data):
            if key.startswith("user/"):
                data[key.replace("00001", "00002")] = deepcopy(data[key])
        index = data["context_history_index.json"]["mix_5_0"]
        index["00002"] = list(reversed(index["00001"]))
        with patch.object(d, "split", return_value=(["00001"], ["00002"])), patch.object(d, "CHECKS", ()):
            r = d.study(data)
        self.assertIsNone(r["half_life"])
        self.assertEqual(r["questions_per_condition"], 2)
        self.assertEqual(r["contrasts"]["selected-plain"]["gain"], 0)

    def test_mismatched_release_fails_closed(self):
        f = io.BytesIO()
        with ZipFile(f, "w") as z:
            z.writestr("unrelated/readme", b"abc")
        with self.assertRaises(KeyError):
            d.read_release(f)


class UpdateTests(unittest.TestCase):
    def fixture(self):
        return {"task": "valid_memory_selection", "metadata": {"source_id": "example"},
                "question": "blue", "dialogue": [{"role": "user", "content": "blue"},
                {"role": "assistant", "content": "blue yellow"},
                {"role": "user", "content": "yellow"}],
                "memory": {"items": [{"content": "blue", "status": "outdated"},
                                     {"content": "yellow", "status": "current"}]}}

    def test_anonymous_scores_and_order_swap(self):
        data = self.fixture()
        first = d.update_case(data)
        self.assertEqual(first[2], {"plain": .5, "discount": 1, "reverse": 0,
                                    "question": 0, "last": 1, "short": .5, "peak_order": 1})
        data["memory"]["items"].reverse()
        data["dialogue"][1]["content"] = "blue " * 30
        self.assertEqual(d.update_case(data), first)

    def test_question_only_and_length_only(self):
        data = self.fixture()
        base = d.update_case(data)[2]
        data["question"] = "yellow"
        after = d.update_case(data)[2]
        self.assertEqual(after.pop("question"), 1)
        base.pop("question")
        self.assertEqual(after, base)
        data["memory"]["items"][1]["content"] = "yellow yellow blossom"
        self.assertEqual(d.update_case(data)[2]["short"], 0)

    def test_reject_invalid_targets(self):
        data = self.fixture()
        data["memory"]["items"][0]["status"] = "current"
        with self.assertRaises(ValueError):
            d.update_case(data)
        with self.assertRaises(ValueError):
            d.updates(b"wrong release")

    def test_development_row_exclusion_and_cluster_sizes(self):
        data = self.fixture()
        first = d.update_case(data)
        data["metadata"]["source_id"] = "second"
        other = d.update_case(data)
        result = d.update_report([first, first, other, other])
        self.assertEqual(result["tested"], 3)
        self.assertEqual(result["excluding_first_source"]["n"], 2)
        self.assertEqual(result["source"]["clusters"], 2)
        self.assertEqual(result["history"]["clusters"], 1)
        self.assertEqual(result["source"]["ci95"], [.5, .5])


class GapTests(unittest.TestCase):
    def fixture(self):
        chain = [{"Session_ID": i*10, "Session_Type": "update",
                  "Others_Dynamic_Information": [], "Static_Conflict_Information": []}
                 for i in range(5)]
        for i, role in ((0, "Point_A"), (1, "Distractor"), (4, "Point_B")):
            chain[i]["Static_Conflict_Information"].append({
                "Conflict_ID": "a", "Target_Field_Path": "habit", "Role": role, "Value": str(i)})
        for i in (1, 2):
            chain[i]["Others_Dynamic_Information"].append({
                "Attribute": "office", "Linked_Left_Session_ID": 0, "Linked_Right_Session_ID": 30,
                "Role": "Distractor"})
        return {"Full_Session_Chain": chain}

    def test_dedup_and_ordinal_gaps(self):
        self.assertEqual(d.conflict_gaps(self.fixture()), ([4], [3]))

    def test_require_interior_distractor_and_real_update(self):
        record = self.fixture()
        record["Full_Session_Chain"][1]["Static_Conflict_Information"].clear()
        with self.assertRaises(ValueError):
            d.conflict_gaps(record)
        record = self.fixture()
        record["Full_Session_Chain"][3]["Session_Type"] = "chitchat"
        with self.assertRaises(ValueError):
            d.conflict_gaps(record)
        with self.assertRaises(ValueError):
            d.conflict_release(b"not the release")

    def test_equal_gaps_and_disjoint_gaps(self):
        confounded = d.gap_report([([1, 2], [1, 2])]*3)
        self.assertEqual(confounded["within_profile_matches"], 6)
        self.assertEqual(confounded["in_sample_ceiling"], .5)
        self.assertEqual(confounded["balanced"], .5)
        perfect = d.gap_report([([4], [2])]*3)
        self.assertEqual(perfect["balanced"], 1.)
        self.assertEqual(perfect["in_sample_ceiling"], 1.)

    def test_cutoff_chosen_without_held_profile(self):
        # A cutoff trained on the opposite profile need not work on this one.
        result = d.gap_report([([8], [7]), ([5], [4])])
        self.assertEqual(result["thresholds"], {4: 1, 7: 1})
        self.assertEqual(result["balanced"], .5)
        with self.assertRaises(ValueError):
            d.gap_report([([3], [2])])

    def test_ceiling_uses_balanced_not_raw_counts(self):
        z = d.gap_report([([1], [1, 1, 1, 2]), ([2, 2, 2], [2])])
        self.assertAlmostEqual(z["overlap_mass"], .875)
        self.assertAlmostEqual(z["in_sample_ceiling"], .5625)
        self.assertEqual(z["gap_matches"], 3)


class RubricTests(unittest.TestCase):
    @staticmethod
    def fixture():
        checks = [
            {"evaluation_question_id": "keep", "evaluation_type": "memory_presence",
             "expected_answer": "yes"},
            {"evaluation_question_id": "old", "evaluation_type": "forgetting_absence",
             "expected_answer": "no"},
        ]
        q = {"question_id": "q", "evaluation": {"evaluation_questions": checks,
             "total_evaluation_questions": 2, "memory_presence_questions": 1,
             "forgetting_absence_questions": 1}}
        return {"persona": "case", "questions": {"remembering": [q],
                "reasoning": [], "recommending": []}}

    def test_read_counts_and_reject_silent_metadata_changes(self):
        x = self.fixture()
        self.assertEqual(d.rubric_rows(x, "weekly", "case")[-1][-1], [(1, 1)])
        wrong = deepcopy(x)
        wrong["questions"]["remembering"][0]["evaluation"]["memory_presence_questions"] = 0
        with self.assertRaises(ValueError):
            d.rubric_rows(wrong, "weekly", "case")
        for field, value in [("expected_answer", "yes"), ("evaluation_question_id", "keep")]:
            wrong = deepcopy(x)
            ev = wrong["questions"]["remembering"][0]["evaluation"]
            ev["evaluation_questions"][1][field] = value
            with self.assertRaises(ValueError):
                d.rubric_rows(wrong, "weekly", "case")
        x["questions"]["remembering"] *= 2
        with self.assertRaises(ValueError):
            d.rubric_rows(x, "weekly", "case")

    def test_mixed_and_unconstrained_are_separate(self):
        r = d.rubric_summary([(1, 1), (3, 0), (2, 8)])
        self.assertEqual((r["questions"], r["mixed"], r["at_least_90"]), (3, 2, 1))
        self.assertAlmostEqual(r["one_obsolete"], .7)
        self.assertAlmostEqual(r["one_omitted"], .25)
        self.assertAlmostEqual(r["all_questions"], .8)
        self.assertIsNone(d.rubric_summary([(4, 0)])["one_obsolete"])
        for bad in ([], [(1, -1)], [(0, 3)], [(True, 2)]):
            with self.assertRaises(ValueError):
                d.rubric_summary(bad)
        with self.assertRaises(ValueError):
            d.rubric_report([("weekly", "case", "reasoning", [(1, 1)])])

    def test_frontier_matches_exhaustion_with_ties(self):
        from fractions import Fraction
        from itertools import product
        pairs = [(5, 5), (1, 1), (2, 8), (5, 15), (6, 0)]
        feasible = [Fraction(1, p+f) for p, f in pairs if f]
        result = d.rubric_summary(pairs)["max_questions_with_obsolete"]
        for floor in (90, 95, 99):
            best = max(sum(x) for x in product((0, 1), repeat=len(feasible))
                       if sum(a*b for a, b in zip(x, feasible))
                       <= len(pairs)*Fraction(100-floor, 100))
            self.assertEqual(result[str(floor)], best)
