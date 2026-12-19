import unittest

from src.eligibility import check_return

class TestReturnEligibility(unittest.TestCase):

    def test_france_return(self):
        result = check_return("FR", 18, True, True)
        self.assertEqual(result["route"], "return")

    def test_uk_return(self):
        result = check_return("UK", 18, True, True)
        self.assertEqual(result["route"], "not_eligible")

    def test_uk_exact_boundary(self):
        result = check_return("UK", 14, True, True)
        self.assertEqual(result["route"], "return")

    def test_france_exact_boundary(self):
        result = check_return("FR", 30, True, True)
        self.assertEqual(result["route"], "return")

    def test_unknown_purchase_date(self):
        result = check_return("FR", None, True, True)
        self.assertEqual(result["route"], "clarify")

    def test_unknown_packaging(self):
        result = check_return("UK", 7, True, None)
        self.assertEqual(result["route"], "clarify")

    def test_used_item(self):
        result = check_return("FR", 5, False, True)
        self.assertEqual(result["route"], "not_eligible")

    def test_safety_priority(self):
        result = check_return(
            "FR", 5, True, True, smoke=True
        )
        self.assertEqual(result["route"], "escalate")
        self.assertEqual(result["policy_id"], "FR-ESCALATE")

    def test_rejects_string_unused(self):
        with self.assertRaises(ValueError):
            check_return("UK", 5, "false", True)

    def test_rejects_string_smoke(self):
        with self.assertRaises(ValueError):
            check_return("FR", 5, True, True, smoke="true")

if __name__ == "__main__":
    unittest.main()
