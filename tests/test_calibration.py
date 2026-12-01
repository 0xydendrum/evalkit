"""2.4.0: Brier skill against the base-rate reference in M1."""
import unittest

from evalkit import metrics


class BrierSkill(unittest.TestCase):
    def rows(self, conf_right, conf_wrong):
        return [{"model": "a", "source": "mmlu_pro.chemistry", "sample_id": str(i), "category": "chemistry",
                 "correct": i % 4 != 0, "lp": {"conf": conf_right if i % 4 else conf_wrong, "mass": 1.0}}
                for i in range(40)]

    def test_skill_against_base_rate(self):
        r = metrics.m1_calibration(self.rows(0.9, 0.4), ["a"])["a"]
        self.assertAlmostEqual(r["brier_ref"], 0.75 * 0.25)
        self.assertAlmostEqual(r["brier_skill"], 1 - 0.0475 / 0.1875)

    def test_flat_confidence_has_no_skill(self):
        r = metrics.m1_calibration(self.rows(0.75, 0.75), ["a"])["a"]     # always says its own accuracy
        self.assertAlmostEqual(r["brier_skill"], 0.0)

    def test_all_right_has_no_reference(self):
        rows = [dict(r, correct=True) for r in self.rows(0.9, 0.9)]
        self.assertIsNone(metrics.m1_calibration(rows, ["a"])["a"]["brier_skill"])


if __name__ == "__main__":
    unittest.main()
