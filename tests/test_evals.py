import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
from evals import SYNTHETIC_LOGS, build_testset, dedupe, evaluate, score_case

class TestEvals(unittest.TestCase):
    def test_dedupe_normalised(self):
        self.assertEqual(len(dedupe(SYNTHETIC_LOGS)), 4)
    def test_stratified_covers_categories(self):
        cases = build_testset(SYNTHETIC_LOGS, size=3)
        self.assertEqual(len({c["category"] for c in cases}), 3)
    def test_score_pass_and_fail(self):
        case = {"id": "c1", "category": "refund", "expected": "7 working days"}
        self.assertTrue(score_case(case, "Refund in 7 working days.")["passed"])
        self.assertFalse(score_case(case, "no idea")["passed"])
    def test_evaluate_report(self):
        cases = build_testset(SYNTHETIC_LOGS, size=10)
        report = evaluate(cases, lambda p: "unknown")
        self.assertEqual(report["total"], len(cases))
        self.assertIn("by_category", report)
    def test_deterministic_seed(self):
        a = build_testset(SYNTHETIC_LOGS, size=3, seed=7)
        b = build_testset(SYNTHETIC_LOGS, size=3, seed=7)
        self.assertEqual([c["prompt"] for c in a], [c["prompt"] for c in b])

if __name__ == "__main__":
    unittest.main()
