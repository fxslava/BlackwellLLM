"""CPU-only invariants for the offline Q4 replay."""
import unittest
from collections import Counter
from functools import partial

from q4_replay import (Clock, Job, SCENARIOS, advance, classify, join, joint_profiles,
                       pipeline_profiles, projections, sensitivities, union_ns)


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.origin = Clock((0,)*len(SCENARIOS), Counter())

    def test_slack_and_path_switch(self):
        dma = advance(self.origin, 8000, "expert_H2D", "expert")
        kernel = advance(self.origin, 6000, "moe")
        end = advance(join(dma, kernel), 500, "sync_tail")
        t = dict(zip(SCENARIOS, end.times))
        self.assertEqual(t["observed"], 8500)
        self.assertEqual(t["no_expert"], 6500)
        self.assertEqual(t["double_link"], 6500)
        self.assertEqual(t["no_kv"], 8500)
        self.assertEqual(sum(end.path.values()), t["observed"])

    def test_bandwidth_setup_and_schedule(self):
        released = advance(self.origin, 400, "dma_gap")
        copy = advance(released, 5000, "demand_H2D", "kv")
        t = dict(zip(SCENARIOS, copy.times))
        self.assertEqual(t["perfect_issue"], 5000)
        self.assertEqual(t["half_kv"], 3400)
        self.assertEqual(t["no_kv"], 400)
        self.assertEqual(t["no_expert"], 5400)
        with self.assertRaises(ValueError):
            advance(self.origin, -1, "invalid")

    def test_joint_exposure(self):
        profiles = joint_profiles(25, 25, 55, 40)
        step = partial(advance, extra=sensitivities(profiles))
        start = Clock((0,)*(len(SCENARIOS)+3*len(profiles)), Counter())
        # Observed bank service fits under 12 us of work. Tightening gaps
        # leaves slack. Faster math plus tighter scheduling exposes 3.2 us.
        dma = step(start, 8000, "expert_H2D", "expert")
        work = step(start, 2000, "device_gap")
        work = step(work, 2000, "other_reset")
        work = step(work, 4000, "moe")
        work = step(work, 4000, "gdn")
        end = step(join(work, dma), 1000, "sync_tail")
        observed = dict(zip(SCENARIOS, end.times))
        rows = projections(profiles, end.times[len(SCENARIOS):], 0, observed["observed"])
        self.assertEqual(observed["observed"], 13000)
        self.assertEqual(observed["no_expert"], 13000)
        self.assertEqual(rows["no_gaps"]["wall_ns"], observed["no_launch_gaps"])
        self.assertEqual(rows["scheduling"]["exposed_expert_ns"], 0)
        self.assertEqual(rows["compute"]["exposed_expert_ns"], 200)
        self.assertEqual(rows["joint"]["wall_ns"], 9000)
        self.assertEqual(rows["joint"]["exposed_expert_ns"], 3200)
        self.assertEqual(rows["joint"]["double_expert_saved_ns"], 3200)
        self.assertEqual(rows["joint_no_gaps"]["exposed_expert_ns"], 3700)
        self.assertEqual(rows["joint_no_gaps"]["double_expert_saved_ns"], 3500)

    def test_pipeline_switch_and_scope(self):
        profiles = joint_profiles(25, 25, 55, 40) | pipeline_profiles(50, 50, 50, 50)
        step = partial(advance, extra=sensitivities(profiles))
        start = Clock((0,)*(len(SCENARIOS)+3*len(profiles)), Counter())
        # Two independent 10 us branches. Halving either branch's 4 us
        # overhead in isolation saves nothing. Halving both saves 2 us.
        bank = step(start, 2000, "bank_pack")
        api = step(bank, 2000, "api", target="expert_api")
        dma = step(bank, 2000, "dma_gap", target="expert_gap")
        dma = step(dma, 6000, "expert_H2D", "expert")
        work = step(start, 2000, "launch", target="graph_launch")
        work = step(work, 2000, "device_gap", target="graph_gap")
        work = step(work, 6000, "gdn")
        end = step(join(work, join(api, dma)), 1000, "device_gap")
        end = step(end, 1000, "dma_gap")
        rows = projections(profiles, end.times[len(SCENARIOS):], 0, end.times[0])
        self.assertEqual(rows["producer"]["saved_ns"], 0)
        self.assertEqual(rows["graph"]["saved_ns"], 0)
        self.assertEqual(rows["graph"]["double_expert_saved_ns"], 2000)
        self.assertEqual(rows["pipeline"]["saved_ns"], 2000)
        self.assertEqual(rows["pipeline"]["exposed_expert_ns"], 0)
        self.assertEqual(rows["pipeline"]["wall_ns"], 10000)
        self.assertEqual(rows["no_gaps"]["wall_ns"], end.times[SCENARIOS.index("no_launch_gaps")])
        self.assertEqual(api.times[len(SCENARIOS)+3*list(profiles).index("issue_api")], 3000)

    def test_union_and_attribution(self):
        self.assertEqual(union_ns([(5, 10), (2, 4), (3, 6), (12, 14)]), 10)
        page = Job(1, 2, 3, "MEMCPY", "H2D", 32768)
        self.assertEqual(classify(page, "kv_predict"), ("predict_H2D", "kv"))
        self.assertEqual(classify(page, "kv_service"), ("demand_H2D", "kv"))
        self.assertEqual(classify(page, "ple"), ("other_H2D", None))
        ids = page._replace(name="D2H", size=64*8204)
        self.assertEqual(classify(ids, "attention"), ("ids_D2H", "kv"))


if __name__ == "__main__":
    unittest.main()
