"""CPU-only invariants for the offline Q4 replay."""
import unittest
from collections import Counter

from q4_replay import Clock, Job, SCENARIOS, advance, classify, join, union_ns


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
