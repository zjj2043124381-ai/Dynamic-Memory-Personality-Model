"""Network-free checks for R44 splits, state transitions, risk and prices."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from dmpm.cross_memory import FOLLOW, GATE, ARMS, REQUIRED, blend, priors, score, transfer
from research.round44.source import pool, pack, SKIP, FOLLOW_SKIP

ROOT = Path(__file__).resolve().parents[1]/"research"/"round44"
FIT = [.5]*8
H = [[1, 10, 1, [1]], [2, 20, 1, [0, 1]], [0, 20, 1, []],
     [1, 10, 1, [0]], [2, 22, 2, [0]], [1, 30, 2, [1]], [2, 25, 2, [1]]]


def read(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def offers(h, arm, **kwargs):
    trace = []
    score(h, arm, FIT, trace=trace, **kwargs)
    return [p for _, p, _ in trace]


class CrossMemory(unittest.TestCase):
    def test_groups_and_seals(self):
        h = [[b, 1, [[i, 1], [i+1, 0]]] for i, b in enumerate([10, 20, 20, 31, 10])]
        pools = {10: "C", 20: "A", 31: "B"}
        a, b, c = (pack(h, k, pools) for k in ("A", "B", None))
        self.assertEqual([g[0] for g in a], [1, 2, 0, 0, 1])
        self.assertEqual([g[0] for g in b], [1, 0, 0, 2, 1])
        self.assertEqual([g[0] for g in c], [1, 0, 0, 0, 1])
        self.assertTrue(all(not y for h in (a, b, c) for r, _, _, y in h if r == 0))

    def test_disjoint_holdouts(self):
        self.assertEqual(set(map(pool, range(200))), set("ABC"))
        self.assertTrue(all("C" in (pool(i), pool(i, True)) for i in range(15000)))

    def test_fit_decodes_only_context(self):
        self.assertEqual(priors([[H[0], H[2]]])[1], 2/3)
        for h in ([H[2]], H):
            with self.assertRaises(ValueError):
                priors([h])

    def test_target_labels_never_enter_history(self):
        h = deepcopy(H)
        for g in h:
            if g[0] == 2:
                g[-1] = [1-y for y in g[-1]]
        for p in FOLLOW:
            for d in (0, 1):
                self.assertEqual(offers(H, p, delay=d), offers(h, p, delay=d))

    def test_no_future_context_or_identity(self):
        h = deepcopy(H)
        h[3][-1] = [1]
        h[5][-1] = [0]
        h[1][1] = 99
        for p in FOLLOW:
            self.assertEqual(offers(H, p)[0], offers(h, p)[0])
            self.assertEqual(offers(H, p)[0], offers(H[:2], p)[0])

    def test_delay_and_no_history(self):
        for p in FOLLOW:
            self.assertEqual(offers(H, p, delay=1)[0], .5)
            self.assertEqual(offers(H[1:2], p), [.5])
        self.assertAlmostEqual(offers(H, "bridge", delay=1)[1], .5+.5/7)

    def test_equal_batch_weight(self):
        self.assertAlmostEqual(score([[2, 1, 1, [1, 1, 1]], [2, 2, 1, [0]]],
                                     "item", [.25]*8), (.75**2+.25**2)/2)

    def test_coherence_and_support(self):
        self.assertAlmostEqual(blend(.2, -.2, 8), .15)
        self.assertAlmostEqual(blend(.2, .1, 8), .175)
        self.assertEqual(blend(.2, 0., 0), .2)
        self.assertAlmostEqual(offers(H, "equal")[1], .5+.25/7)
        self.assertEqual(offers(H, "local")[1], .5)

    def test_guard_is_not_correction(self):
        self.assertEqual(offers(H, "bridge", edit=(-1, 1)), offers(H, "bridge", edit=(-1, 8)))
        self.assertNotEqual(offers(H, "bridge"), offers(H, "bridge", edit=(-1, 1)))
        self.assertNotEqual(offers(H, "unscreened", edit=(-1, 1)),
                            offers(H, "unscreened", edit=(-1, 8)))
        self.assertEqual(offers(H, "once")[1], offers(H, "once")[0])
        self.assertEqual(offers(H, "raw")[1], .5)

    def test_unrestricted_equality_on_unique_prefix(self):
        h = H[:3]+H[4:]
        for a, b in (("trust", "all_writes"), ("bridge", "unscreened"),
                     ("once", "raw"), ("part_once", "local")):
            self.assertEqual(offers(h, a), offers(h, b))

    def test_transfer_boundaries(self):
        for n, expected in ((4, .07), (5, -.05), (14, -.05), (15, .045)):
            self.assertAlmostEqual(transfer(.2, -.1, n, "trust"), expected)
        for n in (0, 4, 5, 14, 15, 99):
            self.assertAlmostEqual(transfer(.1, .1, n, "trust"), transfer(.1, .1, n, "clock"))
        self.assertAlmostEqual(transfer(.2, -.1, 1, "static"), 0.)
        self.assertAlmostEqual(transfer(.2, -.1, 8, "half"), .025)

    def test_source_not_clock_count(self):
        h = [H[0]]*5+[H[4]]
        self.assertAlmostEqual(offers(h, "trust")[0], .5+.35*.5/7)
        self.assertAlmostEqual(offers(h, "all_writes")[0], .5)

    def test_bad_requests(self):
        for a, h, kw in (("no", H, {}), ("equal", [], {}), ("item", H, {"delay": 2}),
                         ("trust", H, {"edit": (-1, 8)})):
            with self.assertRaises(ValueError):
                score(h, a, FIT, **kw)

    def test_published_support(self):
        a, b = [read(k)["manifest"] for k in ("budget", "follow_budget")]
        self.assertEqual(SKIP, 700+20815+15344)
        self.assertEqual(a["scanned"]+SKIP, FOLLOW_SKIP)
        self.assertEqual(b["skipped"], FOLLOW_SKIP)
        for m in (a, b):
            self.assertEqual(sum(m["flow"].values()), m["scanned"])
            self.assertEqual(m["panels"]["fit"]["targets"], 0)
            for row in m["support"].values():
                self.assertEqual((row["cross_panel"], row["cross_context"]), (0, 0))

    def test_failures_survive_publication(self):
        for key, costs, arms in (("results", "budget", ARMS), ("follow", "follow_budget", FOLLOW)):
            r, b = read(key), read(costs)
            self.assertEqual((r["status"], r["release"]), ("PARTIAL", "BLOCKED"))
            self.assertFalse(r["all_numeric_checks"])
            self.assertFalse(r["risk"]["harm_pass"])
            self.assertEqual(set(r["risk"]["policies"]), set(arms))
            self.assertEqual(r["risk"]["people"], 4800)
            self.assertEqual(len(set(b["models"].values())), 1)
            for k in ("serve", "full"):
                self.assertTrue(b[k]["within_caps"])
                self.assertFalse(b[k]["strict_cost"])
        self.assertEqual(sum(r["batches"].values()), b["manifest"]["panels"]["test"]["targets"])

    def test_equal_does_not_always_lose(self):
        r = read("follow")
        self.assertFalse(r["direction_pass"]["equal"])
        self.assertLess(r["risk"]["policies"]["clock"]["mean"], r["risk"]["policies"]["trust"]["mean"])
        self.assertLess(r["risk"]["policies"]["half"]["affected"], r["risk"]["policies"]["clock"]["affected"])


try:
    from research.round44.audit import decompose, issue_delay, two_worlds, prior_exposure
    from research.round44.evaluate import budget_check
    from research.round44.follow import bins
    from research.round44.cost import validate
    AVAILABLE = True
except ModuleNotFoundError as error:
    if error.name not in ("numpy", "psutil"):
        raise
    AVAILABLE = False


@unittest.skipUnless(AVAILABLE, "requires NumPy and psutil")
class CrossMemoryAudit(unittest.TestCase):
    def test_conservation(self):
        for a, b in (("clock", "trust"), ("half", "clock")):
            parts = decompose(H, FIT, a, b)
            self.assertAlmostEqual(sum(parts), score(H, a, FIT)-score(H, b, FIT))
        self.assertEqual(list(bins(H)), [(1, "early"), (4, "early"), (6, "early")])

    def test_issuance_keeps_target_sealed(self):
        h = deepcopy(H)
        h[1][-1] = [1, 1]  # First delayed forecast is .5. Only leaked feedback can change loss.
        self.assertEqual(issue_delay(h, FIT), issue_delay(H, FIT))

    def test_both_bills_and_tampering(self):
        for k, arms, gate in (("budget", ARMS, GATE), ("follow_budget", FOLLOW, REQUIRED)):
            b = read(k)
            budget_check(b, arms, gate)
            b["serve"]["arms"]["q"]["runs"][1]["units"] = 0
            with self.assertRaises(ValueError):
                budget_check(b, arms, gate)

    def test_two_world_bound_and_mask(self):
        h = deepcopy(H)
        bound = two_worlds(h, FIT)
        for g in h:
            if g[0] == 2:
                g[3] = [1]*3
        self.assertAlmostEqual(bound, two_worlds(h, FIT))
        regret_one = score(h, "trust", FIT)-score(h, "half", FIT)
        for g in h:
            if g[0] == 2:
                g[3] = [0]
        regret_zero = score(h, "trust", FIT)-score(h, "clock", FIT)
        self.assertGreaterEqual(.5*(regret_zero+regret_one)+1e-14, bound)

    def test_novelty_excludes_prior_context_across_people(self):
        result = prior_exposure([[[1, 20, 1, [0]]]], [H], FIT)
        self.assertEqual((result["prior"], result["novel"], result["batches"]), (1, 2, 2))
        result = prior_exposure([[[1, b, 1, [0]] for b in (20, 22, 25)]], [H], FIT)
        self.assertEqual((result["accounts"], result["means"]), (0, {}))

    def test_manifest_pin(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as td:
            (Path(td)/"manifest").write_bytes(b"{}")
            for mode in (True, False):
                with self.assertRaises(ValueError):
                    validate(td, mode)
