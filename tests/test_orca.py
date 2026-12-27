"""Check the finite population calculation against ordered ballot enumeration."""
from collections import Counter
import csv
from fractions import Fraction as F
import hashlib
from io import BytesIO, StringIO
from itertools import permutations
import unittest
from unittest.mock import patch
import zipfile

from dmpm import orca


def brute(votes):
    pool = [j for j,n in enumerate(votes) for _ in range(n)]
    # Identical values remain distinct positions in permutations.
    total = 0
    sums = [F(0)]*7
    for p in permutations(pool,6):
        freq = Counter(p)
        k = max(freq.values())
        win = F(int(freq[0] == k), sum(x == k for x in freq.values()))
        same = p[0] == p[1]
        right = p[0] == 0
        sums[0] += right
        sums[1] += win
        sums[2] += right if same else win
        sums[3] += same
        sums[4] += same and not right
        sums[5] += (same and not right)*win
        sums[6] += (same and right)*(1-win)
        total += 1
    return tuple(a/total for a in sums)


class ReviewTests(unittest.TestCase):
    def test_joint_audit_uses_physical_roots(self):
        self.assertEqual(orca._audit_draw(513), (
            (4, True), (26, True), (8, True), (38, True), (30, False),
            (2, True), (34, True), (1, True), (33, True), (28, True)))
        counts = orca.audit_phase_counts([513, 513])
        self.assertEqual(len(counts), 40)
        self.assertEqual(sum(counts), 18)
        self.assertEqual((counts[30], counts[4], counts[39]), (0, 2, 0))

    def test_joint_audit_against_three_explicit_streams(self):
        # Separate recurrences and float midpoints verify the optimized draw.
        def uniforms(state):
            for _ in range(40):
                state = (1664525 * state + 1013904223) % 2**32
                yield (state + .5) / 2**32

        def permute(state):
            values = list(range(40))
            for size, u in zip(range(40, 1, -1), uniforms(state)):
                j = int(u * size)
                values[j], values[size-1] = values[size-1], values[j]
            return values

        for phase in (513, 2561, 92828161, 2**32-1535):
            order = permute(phase + 2**30)
            response = list(uniforms(phase + 2**31))
            roots = permute(phase + 3 * 2**30)
            expected = tuple((roots[i], response[i] < .75) for i in order[:10])
            self.assertEqual(orca._audit_draw(phase), expected)

    def test_joint_audit_direction_under_assumed_weights(self):
        # Exact joint counts from audit_phase_counts(), a slow enumeration.
        joint = (417297, 416132, 374801)
        nominal = 2**21 * F(1, 4) * F(3, 4)
        gains = (2, 2, -1)
        weighted = sum(x*n for x, n in zip(gains, joint)) / (80*nominal)
        self.assertEqual(weighted, F(1292057, 31457280))
        self.assertGreater(weighted, F(1, 25))
        self.assertLess(F(sum(gains), 80), F(1, 25))

    def test_enumerate_distinct_positions(self):
        for votes in [(2,2,2),(4,2,1),(0,3,3),(1,1,1,1,1,1),(3,2,1,1)]:
            self.assertEqual(orca.exact(votes), brute(votes))

    def test_a_failed_consensus_and_a_harmful_review(self):
        one, six, early, agree, wrong, missed, saved = orca.exact((4,2))
        self.assertEqual((one,six,early,agree), (F(2,3),1,F(14,15),F(7,15)))
        self.assertEqual((wrong,missed,saved),(F(1,15),F(1,15),0))
        a = orca.exact((2,4))
        self.assertEqual(a[6],F(1,15))
        self.assertEqual(a[2]-a[1],a[6]-a[5])

    def test_voting_action_does_not_use_the_reference(self):
        p = (3,2,2,1)
        results = [orca.exact(p[j:]+p[:j]) for j in range(len(p))]
        for k in range(3):
            self.assertEqual(sum(row[k] for row in results),1)
        self.assertEqual(len(set(row[3] for row in results)),1)

    def test_invalid_votes(self):
        for p in [(),(5,),(-1,8),(4,3.0),(7,True)]:
            with self.assertRaises(ValueError):
                orca.exact(p)

    def test_release_digest(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("requires NumPy")
        with self.assertRaises(ValueError):
            orca.vote_types(b"invalid",b"")

    def test_join_and_matched_cost(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("requires NumPy")
        counts = np.zeros((10000,10), dtype=int)
        counts[:,1:3] = (4,2)
        buf = BytesIO()
        np.save(buf,counts)
        txt = StringIO()
        writer = csv.writer(txt)
        writer.writerow(["cifar10_test_test_idx","is_attn_check","true_label"])
        writer.writerow([-1,1,42])
        writer.writerows((i,0,1) for i in reversed(range(len(counts))))
        raw = BytesIO()
        with zipfile.ZipFile(raw,"w") as z:
            z.writestr("cifar10h-raw.csv",txt.getvalue())
        files = buf.getvalue(),raw.getvalue()
        with patch.object(orca,"DIGESTS",tuple(hashlib.sha256(b).hexdigest() for b in files)):
            types = orca.vote_types(*files)
        self.assertEqual(types, Counter({(4,2):10000}))
        result = orca.summarize(types,100)
        m = result["means"]
        self.assertAlmostEqual(m["reads"],6-4*7/15)
        self.assertAlmostEqual(m["random_16"],2/3+(m["reads"]-1)/15)
        self.assertAlmostEqual(m["random_26"],2/3+(m["reads"]-2)/12)
        for row in result["early_minus"].values():
            self.assertAlmostEqual(row["gain"],row["simultaneous95"][0])

    def test_invalidate_only_descendants(self):
        graph = {"votes":(), "reference":(), "calls":("votes",),
                 "score":("votes","reference"), "interval":("score",),
                 "claim":("interval","calls")}
        self.assertEqual(orca.review_plan(graph, ["reference"]),
                         ("reference","score","interval","claim"))
        self.assertEqual(set(orca.review_plan(graph, ["votes"])), set(graph)-{"reference"})
        self.assertFalse(orca.review_plan(graph, []))

    def test_refuse_missing_parents_or_cycles(self):
        for graph in ({"a":["b"]}, {"a":["b"],"b":["a"]}):
            with self.assertRaises(ValueError):
                orca.review_plan(graph, ["a"])
        with self.assertRaises(ValueError):
            orca.review_plan({"x":[]}, ["missing"])

    def test_preapproved_backup_preserves_only_supported_work(self):
        graph = {"a":(), "b":(), "u":("a",), "v":(), "w":("u","v"), "t":("v",)}
        groups = {"v":[("a","b")]}
        self.assertEqual(orca.review_plan(graph, ["a"], alternatives=groups),
                         ("a","u","w"))
        self.assertEqual(set(orca.review_plan(graph, ["a","b"], alternatives=groups)),
                         set(graph))
        self.assertEqual(set(orca.review_plan(graph, ["v"], alternatives=groups)),
                         {"v","w","t"})

    def test_multiple_groups_and_mandatory_inputs(self):
        graph = {"a":(), "b":(), "c":(), "d":(), "e":(), "out":("e",)}
        choices = {"out":[("a","b"),("c","d")]}
        for bad in (["e"],["a","b"],["c","d"]):
            self.assertIn("out", orca.review_plan(graph,bad,alternatives=choices))
        self.assertNotIn("out",orca.review_plan(graph,["a","d"],alternatives=choices))

    def test_bad_alternatives_fail_closed(self):
        for groups in ({"x":[()]},{"x":[]},{"x":[("outside",)]},
                       {"unknown":[("a",)]},{"a":[("x",)]},{"x":["a"]}):
            with self.assertRaises(ValueError):
                orca.review_plan({"a":(),"x":("a",)}, [], alternatives=groups)

    def test_all_two_root_three_step_plans(self):
        # Proofs are ORs of ANDs. Translate to the API's AND of ORs, then
        # check each withdrawal against direct evaluation of the original form.
        from itertools import combinations, product

        def proofs(i):
            terms = [(a,) for a in range(i)] + list(combinations(range(i),2))
            return [(a,) for a in terms] + list(combinations(terms,2))

        graph = {i:() for i in range(5)}
        total = lost = local_miss = local_extra = reach_extra = 0
        for plan in product(proofs(2),proofs(3),proofs(4)):
            choices = {i:tuple(product(*proof)) for i,proof in enumerate(plan,2)}
            parents = {i:set().union(*proof) for i,proof in enumerate(plan,2)}
            for revoked in ({0},{1},{0,1}):
                unavailable, descendants = set(revoked), set(revoked)
                directly = set(revoked)
                for i,proof in enumerate(plan,2):
                    if not any(unavailable.isdisjoint(term) for term in proof):
                        unavailable.add(i)
                    if descendants & parents[i]:
                        descendants.add(i)
                    if revoked & parents[i]:
                        directly.add(i)
                result = orca.review_plan(graph, revoked, alternatives=choices)
                self.assertEqual(set(result), unavailable)
                self.assertTrue(unavailable <= descendants)
                total += 1
                lost += len(unavailable-revoked)
                local_miss += len(unavailable-directly)
                local_extra += len(directly-unavailable)
                reach_extra += len(descendants-unavailable)
        self.assertEqual((total,lost,local_miss,local_extra,reach_extra),
                         (20790,41616,3858,11964,16542))
