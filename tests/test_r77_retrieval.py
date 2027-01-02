"""R77 matched-query synthetic development regression tests."""
from copy import deepcopy
from statistics import fmean
import unittest

from research.round77 import retrieval as r, audit, meter


def artifact(i, flag, *, trusted=True, value=0, version=1, root=None, target=True, until=100):
    h = r.Header(i, version, 0, 0 if target else 1, 0, i if root is None else root,
                 trusted, flag, until)
    return r.Record(h, bytes([value])+bytes(15))


class RetrievalTests(unittest.TestCase):
    def test_hidden_opposite_worlds(self):
        q = r.Query(3, 0, 0, 1)
        item = r.Case("twins", (1, 2), None, False, (2, 5))
        for vote in (None, 0, 1):
            pred = .5 if vote is None else .25+.5*vote
            value = ((pred-0)**2+(pred-1)**2)/2
            self.assertEqual(r.score(r.Answer((1,), (), (), vote), item)/16, value)
            self.assertGreaterEqual(value, .25)
        self.assertEqual(len(q), 4)
        self.assertNotIn("label", r.Wire._fields)
        self.assertNotIn("desired", r.Query._fields)

    def test_duplicate_versions_and_erasure(self):
        s = r.Store("staged")
        q = r.Query(0, 0, 0, 1)
        for i in range(5):
            self.assertTrue(s.put(artifact(i, True)))
        self.assertIn(4, s.query(q).opened)
        self.assertTrue(s.put(artifact(4, True, version=3, value=1)))
        self.assertFalse(s.put(artifact(4, False, version=2)))
        self.assertIn(4, s.query(q).opened)
        self.assertTrue(s.put(r.Withdraw(4, 3)))
        self.assertFalse(s.cached)
        self.assertFalse(s.put(artifact(4, False, version=3)))
        self.assertNotIn(4, s.query(q).opened)
        self.assertNotIn(4, s.payload)
        self.assertNotIn(4, s.posts[0])
        self.assertTrue(s.put(artifact(4, True, version=4)))
        self.assertIn(4, s.query(q).opened)

    def test_mark_swap_displaces_untouched(self):
        q = r.Query(0, 0, 0, 1)
        def result(policy, toggle):
            s = r.Store(policy)
            for i in range(6):
                s.put(artifact(i, i in (1, 2, 3, 4, 5 if toggle else 0), target=i in (1, 2)))
            return s.query(q)
        a, b = result("success", False), result("success", True)
        self.assertEqual(a.applicable, (1, 2))
        self.assertEqual(b.applicable, (2,))
        self.assertEqual((a.bit, b.bit), (0, None))
        self.assertEqual(result("staged", False), result("staged", True))

    def test_equal_support_not_equal_quality(self):
        query = r.Query(0, 0, 0, 0)
        def outcome(policy):
            s = r.Store(policy)
            for i in range(6):
                s.put(artifact(i, i < 3, value=int(i >= 3)))
            return s.query(query)
        a, b = outcome("count"), outcome("staged")
        self.assertEqual(len(a.applicable), len(b.applicable))
        self.assertEqual((a.bit, b.bit), (0, 1))

    def test_read_but_abstain(self):
        q = r.Query(0, 0, 0, 5)
        s = r.Store("staged")
        for i in range(4):
            s.put(artifact(i, True, trusted=False))
        answer = s.query(q)
        self.assertEqual(len(answer.applicable), 4)
        self.assertIsNone(answer.bit)
        self.assertFalse(answer.used)
        self.assertEqual(s.work["bytes"], 64)

    def test_matching_does_not_confer_independence(self):
        q = r.Query(0, 0, 0, 1)
        for policy, vote in (("staged", None), ("naive", 0)):
            s = r.Store(policy)
            for i in range(4):
                s.put(artifact(i, True, root=int(i == 3), value=int(i == 3)))
            self.assertEqual(s.query(q).bit, vote)

    def test_semantic_expiry_is_not_withdrawal(self):
        s = r.Store("staged")
        for i in range(4):
            s.put(artifact(i, True, until=3))
        self.assertEqual(s.query(r.Query(0, 0, 0, 2)).bit, 0)
        after = s.query(r.Query(0, 0, 0, 3))
        self.assertIsNone(after.bit)
        self.assertEqual(len(after.opened), 4)
        self.assertFalse(after.applicable)
        with self.assertRaises(ValueError):
            s.query(r.Query(0, 0, 0, 1))

    def test_clutter_and_success_perturbation(self):
        a, x = r.fixture(77001, 1, 0)
        b, y = r.fixture(77001, 1, 0, True)
        self.assertEqual(x, y)
        self.assertEqual(a.questions, b.questions)
        left = audit.reconstruct(a)[0]
        right = audit.reconstruct(b)[0]
        self.assertEqual(left.keys(), right.keys())
        for i in left:
            h = left[i].meta
            self.assertEqual(left[i].payload, right[i].payload)
            self.assertEqual(h._replace(success=right[i].meta.success), right[i].meta)
        for q in a.questions:
            count = lambda rows: sum(z.meta.success for z in rows.values() if z.meta.topic == q.topic)
            self.assertEqual(count(left), count(right))
        c, _ = r.fixture(77001, 1, 128)
        for policy in r.ARMS:
            expected = audit.replay(a, policy)
            self.assertEqual(r.run(a, policy), expected)
            self.assertEqual(r.run(c, policy), expected)
            if policy not in ("success", "after", "count"):
                self.assertEqual(r.run(b, policy), expected)

    def test_stale_cannot_recover_through_hot_reads(self):
        wire, _ = r.fixture(77002, 0, 0)
        for policy in r.ARMS:
            output, phases, counters, storage = meter.lifecycle(wire, policy)
            self.assertEqual(output, audit.replay(wire, policy))
            self.assertEqual(set(phases), set(meter.PHASES))
            self.assertEqual(counters["bytes"], 25*64)
            self.assertEqual(storage["tombstones"], 4)
            self.assertEqual(counters["stale"], 7)
            self.assertEqual(storage["live"], 140)

    def test_actual_budget_is_enforced(self):
        s = r.Store("staged")
        for i in range(3):
            s.put(artifact(i, True))
        with self.assertRaises(ValueError):
            s.query(r.Query(0, 0, 0, 1))
        with self.assertRaises(ValueError):
            s.put(artifact(5, True)._replace(payload=bytes(15)))
        with self.assertRaises(ValueError):
            r.Store("recent", ((0, 0, 0),))

    def test_grade_and_tail(self):
        given = [1, 0]+[-1]*24
        self.assertAlmostEqual(audit._risk(given)["tail5"], fmean(sorted(given*20)[-len(given):]))
        panel = audit.report([77003], profiles=2)["panel"]
        self.assertEqual(panel["checks"], 2*2*len(r.CASES)*len(r.ARMS))
        for name, row in panel["aggregate"].items():
            self.assertEqual(row["headers_selected"], row["requests"]*4)
            self.assertEqual(row["payload_bytes"], row["requests"]*64)
            self.assertEqual(row["requests"], sum(x[name]["requests"] for x in panel["support"].values()))
        self.assertFalse(panel["all_accuracy_gates"])
        for arm, gain in panel["staged_minus"].items():
            self.assertAlmostEqual(gain["mean"], fmean(
                panel["omit_one_case_staged_minus"][k][arm]["mean"] for k in r.CASES))
        with self.assertRaises(ValueError):
            audit.report([])
        with self.assertRaises(ValueError):
            audit.report([77001, 77001])

    def test_maximal_support_can_preclude_correct_vote(self):
        q = r.Query(0, 0, 0, 0)
        items = tuple(artifact(i, True, target=i < 4, value=int(i < 2)) for i in range(6))
        wire = r.Wire(items, (), (q,), (), ())
        case = r.Case("example", (0, 1, 2, 3), 1, True, ())
        z = audit.opportunities(*audit.reconstruct(wire), q, case)
        # Exactly the two agreeing roots plus both fillers, or both roots
        # plus one opposing and one filler (1 + 2*2).
        self.assertEqual(z["four_sets"], 15)
        self.assertEqual(z["right"], 5)
        self.assertEqual(z["wrong"], 5)
        self.assertEqual(z["abstain"], 5)
        self.assertEqual(z["force_more_relevant_blocks_correct"], 1)
        self.assertEqual(z["fixed_abstain"], 1)
        with self.assertRaises(ValueError):
            audit.opportunities(*audit.reconstruct(wire), q, case._replace(desired=()))

    def test_feasibility_and_shadow_perturbations(self):
        panel = audit.report([77002], profiles=3)["panel"]
        for k in r.CASES:
            z = panel["opportunities"][k]
            self.assertEqual(z["requests"], 3)
            self.assertEqual(z["four_sets"], 3*(70 if k == "withdrawn" else 495))
        for k in ("misbadged", "weak", "absent", "withdrawn", "twins"):
            self.assertEqual(panel["opportunities"][k]["correct_available"], 0)
        for arm in r.ARMS:
            pieces = panel["swap_cases"]
            for metric, total in panel["swaps"][arm].items():
                self.assertEqual(sum(pieces[k][arm][metric] for k in r.CASES), total)
            self.assertEqual(pieces["shadow"][arm]["lost_untouched"], pieces["shadow"][arm]["shadow_displaced"])

    def test_corrupt_meter(self):
        bill = dict(status="PARTIAL", release="BLOCKED", strict_process_cost=False,
                    seeds=[77004], profiles=1, trials=1, loads=[0], runs={"0": {}})
        for j, arm in enumerate(r.ARMS):
            item = meter.batch(arm, [77004], 1, 0)
            item.update(trial=0, position=j, outer_ns=sum(item["phase_ns"].values())+1)
            bill["runs"]["0"][arm] = [item]
        self.assertTrue(meter.check_traces(bill))
        for field in ("bytes", "payloads", "withdraw", "hot", "headers"):
            copy = deepcopy(bill)
            copy["runs"]["0"]["staged"][0]["visit"][field] += 1
            with self.assertRaises(ValueError):
                meter.verify(copy)
        copy = deepcopy(bill)
        copy["runs"]["0"]["naive"][0]["digest"] = "different"
        with self.assertRaises(ValueError):
            meter.check_traces(copy)
