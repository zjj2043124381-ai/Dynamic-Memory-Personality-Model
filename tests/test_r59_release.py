"""Fast, aggregate-only R59 release checks. No private packets or process reruns."""
from hashlib import sha256
import json
from statistics import median
import unittest

from dmpm import school_memory as m
from dmpm.activation_cost import encode
from research.round59 import cost, verify


def read(name):
    return json.loads((cost.HERE / (name+".json")).read_bytes())


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lock, cls.bill, cls.results, cls.analysis = map(
            read, ("lock", "budget", "results", "analysis"))
        cls.panels = cls.results["panels"]

    def test_frozen_sources_protocol_and_restricted_status(self):
        verify.check_sources()
        body = (cost.HERE/"PROTOCOL.md").read_bytes().replace(b"\r\n",b"\n")
        self.assertEqual(sha256(body).hexdigest(),
                         "fac7284f4ba83f28a60264176230be0b1a038f39e4a6e4ee4ccc708cebca2c0c")
        self.assertEqual(self.lock["protocol"],cost.REG)
        self.assertEqual(self.bill["lock"],cost.REG)
        self.assertEqual(self.lock["development"],self.bill["dev"])
        for x in (self.lock,self.bill,self.results,self.analysis,read("synthetic"),
                  self.analysis["calibration"],self.analysis["test"],
                  self.bill["serve"],self.bill["full"]):
            self.assertEqual((x["status"],x["release"]),("PARTIAL","BLOCKED"))

    def test_aggregate_receipts(self):
        self.assertEqual(sha256(encode(self.bill)+b"\n").hexdigest(),verify.BILL)
        lock = self.lock["models"]["1"]
        payloads = {k:encode(m.subset(lock,k)) for k in m.ARMS}
        self.assertEqual(self.bill["models"],{k:sha256(v).hexdigest() for k,v in payloads.items()})
        self.assertEqual(set(self.bill["scores"]), set(m.ARMS))
        self.assertEqual(len(m.ARMS),7)
        receipts = 0
        for phase in ("serve","full"):
            group = self.bill[phase]
            arms = group["arms"]
            self.assertEqual(set(arms),set(m.ARMS))
            self.assertEqual(group["lifecycle"],"BLOCKED")
            sizes = set()
            for i,k in enumerate(m.ARMS):
                runs = arms[k]["runs"]
                self.assertEqual(len(runs),3)
                for t,x in enumerate(runs):
                    receipts += 1
                    self.assertEqual((x["trial"],x["position"]),(t,(i-4*t)%7))
                    self.assertTrue(x["complete"])
                    self.assertEqual(x["violations"],[])
                    self.assertTrue(all(0<x[n]<=cap for n,cap in group["caps"].items()))
                    self.assertLessEqual(x["fit_ns"],x["cpu_ns"])
                    sizes.add(x["payload_bytes"]-(len(payloads[k]) if phase=="serve" else 0))
                    units = (x["elapsed_ns"]/1e9*(1+x["peak_rss_bytes"]/2**30)
                             +x["write_bytes"]/2**30)
                    self.assertEqual(units,x["units"])
                for name in ("units","cpu_ns"):
                    self.assertEqual(median(x[name] for x in runs),arms[k]["median_"+name])
            self.assertEqual(len(sizes),1)
            self.assertTrue(group["within_caps"])
            for k in m.ARMS[1:]:
                lhs, rhs = arms["adaptive"], arms[k]
                ok = (lhs["median_cpu_ns"]<=rhs["median_cpu_ns"] and
                      all(a["units"]<=b["units"] for a,b in zip(lhs["runs"],rhs["runs"],strict=True)))
                self.assertEqual(ok,group["paired_cost_pass"][k])
                self.assertFalse(ok)
            self.assertFalse(group["strict_cost"])
        self.assertEqual(receipts,42)

    def test_rederive_twelve_joint_gates(self):
        for name,seed in (("all",59001),("short",59002)):
            panel = self.panels[name]
            self.assertEqual(panel["seed"],seed)
            self.assertEqual(set(panel["gates"]),set(m.ARMS[1:]))
            a = panel["arms"]["adaptive"]
            c = panel["counts"]
            coverage = min(c["up"],c["down"])>0 and 20*c["reached"]>=panel["people"]
            safety = all(c["breach_"+k]==0 for k in ("base","logit","window"))
            self.assertEqual((coverage,safety),(panel["coverage"],panel["safety"]))
            self.assertEqual((coverage,safety),(True,False))
            for k,g in panel["gates"].items():
                b = g["bounds"]
                ref = panel["arms"][k]
                contrast = ref["adaptive_minus"]
                expected = dict(mean=a["charged"]["mean"]-ref["charged"]["mean"],
                                tail=a["charged"]["cvar05"]-ref["charged"]["cvar05"],
                                paired=contrast["paired"]["cvar05"],
                                incidence=contrast["harmed"]/panel["people"])
                for key,value in expected.items():
                    self.assertAlmostEqual(b[key]["estimate"],value,places=12)
                    self.assertGreaterEqual(b[key]["upper"]+1e-12,value)
                checks = dict(raw=a["raw"]["mean"]<ref["raw"]["mean"],
                              mean=b["mean"]["upper"]<0,tail=b["tail"]["upper"]<=.001,
                              paired=b["paired"]["upper"]<=.01,incidence=b["incidence"]["upper"]<.5,
                              maximum=a["charged"]["maximum"]<=ref["charged"]["maximum"],
                              parity=max(b["bank_means"].values())<0,
                              deletion=contrast["worst_deletion"]<0)
                self.assertEqual(g["checks"],checks)
                process = all(self.bill[p]["paired_cost_pass"][k] for p in ("serve","full"))
                self.assertEqual((g["prediction"],g["process"]),(all(checks.values()),process))
                self.assertEqual(g["joint"],coverage and safety and all(checks.values()) and process)
                self.assertFalse(g["joint"])

    def test_population_and_first_prediction(self):
        counts = self.bill["test"]["counts"]
        self.assertEqual(counts["n2"]+counts["n3"],3202)
        self.assertEqual(sum((k-1)*counts["n"+str(k)] for k in range(2,8)),22754)
        for k,n,f in (("all",7783,22754),("short",3202,4519),("long",4581,18235),("first",7783,7783)):
            p = self.panels[k]
            self.assertEqual((p["people"],p["counts"]["forecasts"]),(n,f))
            other = self.analysis["test"][k]
            self.assertEqual((other["people"],other["forecasts"]),(n,f))
            for arm in ("logit","window"):
                self.assertAlmostEqual(other["loss"][arm],p["arms"][arm]["raw"]["mean"],places=13)
        for k in ("all","short"):
            for arm in ("logit","window"):
                lower = self.analysis["test"][k]["paired"][arm]["lower_cvar05"]
                achieved = self.panels[k]["arms"][arm]["adaptive_minus"]["paired"]["cvar05"]
                self.assertGreater(lower,.01)
                self.assertLessEqual(lower,achieved+1e-12)
        first = self.panels["first"]
        difference = first["arms"]["adaptive"]["charged"]["mean"]-first["arms"]["adaptive"]["raw"]["mean"]
        self.assertAlmostEqual(difference,m.FEE*first["counts"]["reached"]/first["people"],places=13)

    def test_possible_and_realized_prefix_failures_are_distinct(self):
        count = self.panels["all"]["counts"]
        peak = self.results["cumulative_peaks"]
        self.assertLessEqual(peak["base"],.008+1e-12)
        for k in ("logit","window"):
            self.assertGreater(peak[k],.008)
        self.assertEqual(tuple(count["breach_"+k] for k in ("base","logit","window")),(0,2467,2676))
        moves = count["up"]+count["down"]
        self.assertEqual(moves,count["start"]+count["continue"]+count["return"])
        self.assertEqual(count["fallback_possible_breach"],15962)
        self.assertLessEqual(count["fallback_possible_breach"],count["forecasts"]-moves)
        self.assertLessEqual(count["empty_now"],count["fallback_possible_breach"])
        # Zero-debt and live-account intersections coincide only at the start.
        free = self.analysis["test"]
        self.assertEqual(self.panels["first"]["counts"]["empty_now"],free["first"]["unrestricted"]["first_empty"])
        self.assertEqual((count["empty_now"],free["all"]["unrestricted"]["empty_forecasts"]),(9411,9414))
        self.assertEqual(free["first"]["bounded"]["first_empty"],3869)

    def test_return_action_pupil_and_suffix_estimands(self):
        all_panel = self.panels["all"]
        c = all_panel["counts"]
        people = self.results["returners"]
        actions = self.results["net_vs_base_per_move"]["return"]
        self.assertEqual((c["could_return"],c["opportunity"]),(1082,1724))
        self.assertEqual((c["returned"],c["return"]),(161,165))
        self.assertEqual(c["returned"],people["people"])
        self.assertEqual(actions["moves"],c["return"])
        self.assertEqual((people["last_only"],people["improved"],people["harmed"]),(105,110,51))
        self.assertEqual(people["improved"]+people["harmed"],people["people"])
        self.assertLess(actions["achieved"],0)
        self.assertGreater(actions["expected"],0)
        self.assertLess(people["net_sum_after_first_return_vs_never"],0)
        contrast = all_panel["arms"]["never_return"]["adaptive_minus"]
        self.assertEqual((contrast["helped"],contrast["harmed"]),(110,51))
        self.assertAlmostEqual(contrast["gap"]*1e6,.21140424666,places=6)
        self.assertAlmostEqual(contrast["gap"]*all_panel["people"],
                               self.panels["long"]["arms"]["never_return"]["adaptive_minus"]["gap"]*
                               self.panels["long"]["people"],places=12)

    def test_short_no_reentry_and_net_loss_reversal(self):
        for k in ("short","first"):
            p = self.panels[k]
            for field in ("return","returned","opportunity","could_return"):
                self.assertEqual(p["counts"].get(field,0),0)
            for metric in ("raw","charged"):
                self.assertEqual(p["arms"]["adaptive"][metric],p["arms"]["never_return"][metric])
            self.assertEqual(p["arms"]["never_return"]["adaptive_minus"]["tied"],p["people"])
        base = self.panels["short"]["arms"]["base"]["adaptive_minus"]
        self.assertEqual((base["helped"],base["harmed"]),(376,295))
        self.assertGreater(base["gap"],0)
        self.assertLess(self.panels["all"]["arms"]["base"]["adaptive_minus"]["gap"],0)

    def test_post_hoc_reentry_uses_people_not_events(self):
        archive = read("reentry")
        self.assertEqual((archive["status"],archive["release"]),("PARTIAL","BLOCKED"))
        for name,p in archive["panels"].items():
            original = self.panels[name]
            ref = original["arms"]["never_return"]["adaptive_minus"]
            a = p["adaptive"]
            self.assertEqual(a["people"], original["people"])
            self.assertEqual(a["returned"],original["counts"]["returned"])
            self.assertEqual(a["moves"],original["counts"]["up"]+original["counts"]["down"])
            self.assertEqual(a["harmed"],original["arms"]["base"]["adaptive_minus"]["harmed"])
            self.assertAlmostEqual(a["gain_vs_never"], -ref["gap"], places=13)
            self.assertEqual(p["never_return"]["improve_over_adaptive"],ref["harmed"])
            self.assertEqual(p["never_return"]["worse_than_adaptive"],ref["helped"])
            for arm in p.values():
                self.assertEqual(arm["people"],original["people"])
                self.assertAlmostEqual(arm["positive_sum"]-arm["negative_sum"],
                                       arm["gain_vs_never"]*arm["people"], places=11)
                self.assertAlmostEqual(arm["gap_vs_adaptive"],
                                       arm["gap_vs_base"]["mean"]-a["gap_vs_base"]["mean"],places=13)
                self.assertLessEqual(arm["returned"],arm["reached"])
            for rule in ("credit","repair","positive_twice","never_return"):
                self.assertEqual(p[rule]["reached"],a["reached"])
                if name=="short":
                    self.assertEqual(p[rule]["gap_vs_adaptive"],0.)
                    self.assertEqual(p[rule]["moves"],a["moves"])
        a = archive["panels"]["all"]["adaptive"]
        self.assertLess(a["positive_sum"],a["negative_sum"])
        self.assertAlmostEqual((a["positive_sum"]-a["negative_sum"])/a["returned"],
                               a["gain_vs_never"]*a["people"]/161, places=13)

    def test_actual_fallback_can_break_a_soft_but_not_a_hard_anchor(self):
        # Synthetic complement to aggregate prefix counts, no participant data.
        from research.round59.evaluate import audit
        refs = (.5,.49,.51)
        path, state = [],m.State()
        for i,y in enumerate((0,1),1):
            a = m.decide(state,refs,.10,i,1)
            self.assertEqual((a.dose,a.fee),(0.,0.))
            state = m.settle(state,refs,a,y)
            path.append((refs,y,a,state))
        counts,peaks = audit(path,"adaptive")
        self.assertGreater(peaks[1],m.LIMIT)
        self.assertLess(max(state.excess),m.LIMIT)
        self.assertEqual((counts["breach_base"],counts["breach_logit"]),(0,1))
        self.assertGreaterEqual(counts["fallback_possible_breach"],1)
        # A base-only approval with the same references must fail the joint audit.
        a = m.decide(m.State(),refs,.10,1,1,"base_guard")
        self.assertGreater(a.dose,0)
        unsafe = [(refs,1,a,m.settle(m.State(),refs,a,1))]
        audit(unsafe,"base_guard")
        with self.assertRaises(ValueError):
            audit(unsafe,"adaptive")
