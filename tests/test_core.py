import unittest

from pt_agent.data import ensure_disjoint_scenarios, pilot_rows
from pt_agent.scoring import one_sided_cp_lower, parse_generated, score_prediction


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = pilot_rows("eval/cases.csv")
        cls.by_id = {row["id"]: row for row in cls.rows}

    def test_pilot_conversion_and_scenario_grouping(self):
        self.assertEqual(90, len(self.rows))
        self.assertEqual(60, sum(row["expected_action"] == "call" for row in self.rows))
        with self.assertRaisesRegex(ValueError, "scenario leakage"):
            ensure_disjoint_scenarios({"train": [self.rows[0]], "test": [self.rows[1]]})

    def test_exact_single_call_and_strict_types(self):
        row = self.by_id["explicit-1:pt-PT"]
        text = '<|im_start|>assistant to=search_hotel<|json|>\n{"city":"Porto","check_in":"2027-05-12","check_out":"2027-05-14","guests":2}<|im_end|>'
        prediction = parse_generated(text)
        self.assertTrue(score_prediction(prediction, row)["pass"])
        prediction["calls"][0]["arguments"]["guests"] = "2"
        self.assertFalse(score_prediction(prediction, row)["pass"])

    def test_duplicate_keys_extra_calls_and_false_calls_fail(self):
        row = self.by_id["explicit-1:pt-PT"]
        malformed = parse_generated('<tool_call>{"name":"search_hotel","arguments":{"city":"Porto","city":"Faro"}}</tool_call>')
        self.assertFalse(score_prediction(malformed, row)["pass"])
        multiple = parse_generated('to=search_hotel\n{} to=search_hotel\n{}')
        self.assertFalse(score_prediction(multiple, row)["pass"])
        control = self.by_id["withdrawn:pt-PT"]
        self.assertFalse(score_prediction({"calls": [{"name": "search_hotel", "arguments": {}}], "content": ""}, control)["pass"])

    def test_non_call_semantics_are_flagged_for_human_review(self):
        row = self.by_id["missing-city:pt-PT"]
        result = score_prediction({"calls": [], "content": "Porto."}, row)
        self.assertTrue(result["pass"])
        self.assertTrue(result["semantic_review_required"])

    def test_exact_confidence_gate(self):
        self.assertLess(one_sided_cp_lower(387, 400), 0.95)
        self.assertGreaterEqual(one_sided_cp_lower(388, 400), 0.95)


if __name__ == "__main__":
    unittest.main()
