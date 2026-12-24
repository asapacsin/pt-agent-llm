import unittest

from pt_agent import model
from pt_agent.data import ensure_disjoint_scenarios, pilot_rows
from pt_agent.scoring import graded_reward, one_sided_cp_lower, parse_generated, score_prediction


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

    def test_graded_reward_never_ranks_a_failure_near_a_pass(self):
        row = self.by_id["explicit-1:pt-PT"]
        right = row["expected_call"]

        def reward(*calls):
            prediction = {"calls": list(calls), "content": ""}
            value = graded_reward(prediction, row)
            self.assertEqual(value == 1.0, score_prediction(prediction, row)["pass"])
            self.assertTrue(value == 1.0 or value <= 0.375)
            return value

        def call(arguments, name="search_hotel"):
            return {"name": name, "arguments": arguments}

        self.assertEqual(1.0, reward(call(right)))
        self.assertEqual(0.375, reward(call({**right, "guests": "2"})))
        self.assertEqual(0.375, reward(call({**right, "extra": 1})))
        self.assertEqual(0.25, reward(call({"city": right["city"], "guests": right["guests"]})))
        self.assertEqual(0.0, reward(call({"a": 1, "b": 2, "city": right["city"]})))
        self.assertEqual(0.0, reward(call({})))
        self.assertEqual(0.0, reward(call(right, name="book_hotel")))
        self.assertEqual(0.0, reward(call([1])))
        self.assertEqual(0.0, reward(None))
        self.assertEqual(0.0, reward())
        self.assertEqual(0.0, reward(call(right), call(right)))
        with self.assertRaises(ValueError):
            graded_reward({"calls": [], "content": "x"}, self.by_id["withdrawn:pt-PT"])

    def test_non_call_semantics_are_flagged_for_human_review(self):
        row = self.by_id["missing-city:pt-PT"]
        result = score_prediction({"calls": [], "content": "Porto."}, row)
        self.assertTrue(result["pass"])
        self.assertTrue(result["semantic_review_required"])

    def test_the_agentic_prompt_only_claims_a_file_the_workspace_has(self):
        row = dict(self.by_id["explicit-1:en"], inventory=[{"city": "Porto", "available": True}])
        plain = model.prompt_messages(row)[0]["content"]
        agentic = model.prompt_messages(row, agentic=True)[0]["content"]
        self.assertNotIn("inventory.json", plain)
        self.assertEqual(model.WORKSPACE_NOTE + model.INVENTORY_NOTE, agentic[len(plain):])
        # A case with no inventory must not be told to read one: the rollout would then be graded on
        # a tool call against a file that was never written, which is a hallucination, not tool use.
        bare = model.prompt_messages(self.by_id["explicit-1:en"], agentic=True)[0]["content"]
        self.assertNotIn("inventory.json", bare)
        self.assertEqual(model.WORKSPACE_NOTE, bare[len(plain):])

    def test_exact_confidence_gate(self):
        self.assertLess(one_sided_cp_lower(387, 400), 0.95)
        self.assertGreaterEqual(one_sided_cp_lower(388, 400), 0.95)


if __name__ == "__main__":
    unittest.main()
