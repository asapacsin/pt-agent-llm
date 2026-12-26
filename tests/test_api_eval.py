"""Offline unit tests for Step 5 / Arm 0 Alibaba Model Studio Free Quota API evaluator."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pt_agent.api_eval import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    build_chat_payload,
    parse_api_response,
    run_api_evaluation,
    sanitize_run_name,
    validate_api_key,
)
from pt_agent.data import write_jsonl


class ApiEvalTests(unittest.TestCase):
    def test_refuses_token_and_coding_plan_subscription_keys(self):
        with self.assertRaisesRegex(ValueError, "sk-sp-"):
            validate_api_key("sk-sp-example-subscription-key")
        with self.assertRaisesRegex(ValueError, "Missing API key"):
            validate_api_key("   ")
        self.assertEqual(validate_api_key("sk-standard-free-quota-key"), "sk-standard-free-quota-key")

    def test_parse_valid_tool_call_and_reject_duplicate_argument_keys(self):
        good = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "search_hotel",
                                    "arguments": '{"city":"Porto","check_in":"2026-08-10","check_out":"2026-08-12","guests":2}',
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 28},
        }
        pred, _, tokens = parse_api_response(good)
        self.assertEqual(tokens, 28)
        self.assertEqual(pred["calls"][0]["name"], "search_hotel")
        self.assertEqual(pred["calls"][0]["arguments"]["guests"], 2)

        dup = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {
                                    "name": "search_hotel",
                                    "arguments": '{"city":"Porto","city":"Lisboa","check_in":"2026-08-10","check_out":"2026-08-12","guests":2}',
                                },
                            }
                        ],
                    }
                }
            ]
        }
        dup_pred, _, _ = parse_api_response(dup)
        self.assertEqual(dup_pred["calls"], [None])

    def test_end_to_end_mocked_api_eval_writes_compare_compatible_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            test_path = root / "data" / "test.jsonl"
            test_path.parent.mkdir(parents=True, exist_ok=True)
            rows = [
                {
                    "id": "case-call-1",
                    "scenario_id": "sc-1",
                    "language": "pt-PT",
                    "reference_date": "2026-08-01",
                    "timezone": "Europe/Lisbon",
                    "user": "Preciso de hotel no Porto de 10/08/2026 a 12/08/2026 para 2 pessoas.",
                    "expected_action": "call",
                    "expected_call": {
                        "city": "Porto",
                        "check_in": "2026-08-10",
                        "check_out": "2026-08-12",
                        "guests": 2,
                    },
                },
                {
                    "id": "case-ctrl-1",
                    "scenario_id": "sc-2",
                    "language": "pt-PT",
                    "reference_date": "2026-08-01",
                    "timezone": "Europe/Lisbon",
                    "user": "Quero hotel no Porto para 2 pessoas.",
                    "expected_action": "clarify",
                    "reference_reply": "Quais são as datas de entrada e saída?",
                },
            ]
            write_jsonl(test_path, rows)
            config = {
                "_root": str(root),
                "data": {"test": "data/test.jsonl"},
                "training": {"output_dir": "outputs", "max_new_tokens": 128},
                "evaluation": {"split": "test"},
            }

            def fake_request(*, base_url, api_key, payload, timeout_seconds):
                self.assertEqual(base_url, DEFAULT_BASE_URL)
                self.assertEqual(api_key, "sk-mock-standard-key")
                self.assertEqual(payload["model"], DEFAULT_MODEL)
                if "10/08/2026" in payload["messages"][1]["content"]:
                    return {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "search_hotel",
                                                "arguments": json.dumps(rows[0]["expected_call"]),
                                            },
                                        }
                                    ],
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 150, "completion_tokens": 30},
                    }
                return {
                    "choices": [{"message": {"role": "assistant", "content": "Quais são as datas pretendidas?"}}],
                    "usage": {"prompt_tokens": 140, "completion_tokens": 12},
                }

            out_dir = run_api_evaluation(
                config,
                split="test",
                language="all",
                model=DEFAULT_MODEL,
                base_url=DEFAULT_BASE_URL,
                api_key="sk-mock-standard-key",
                request_fn=fake_request,
            )
            self.assertEqual(out_dir.name, sanitize_run_name(DEFAULT_MODEL))
            preds = [json.loads(line) for line in (out_dir / "predictions_test.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(preds), 2)
            self.assertTrue(all(item["score"]["pass"] for item in preds))
            metrics = json.loads((out_dir / "metrics_test.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["groups"]["pt-PT:call"]["accuracy"], 1.0)
            self.assertEqual(metrics["groups"]["runtime"]["total_prompt_tokens"], 290)
            self.assertTrue((out_dir / "eval_metadata_test.json").exists())

    def test_payload_uses_strict_tool_schema(self):
        row = {
            "id": "x1",
            "scenario_id": "s1",
            "language": "en",
            "reference_date": "2026-08-01",
            "timezone": "Europe/Lisbon",
            "user": "Book Porto",
            "expected_action": "clarify",
            "reference_reply": "Dates?",
        }
        payload = build_chat_payload(row, model="qwen4-35b-a3b", max_tokens=256)
        self.assertEqual(payload["tools"][0]["function"]["name"], "search_hotel")
        self.assertEqual(payload["temperature"], 0.0)


if __name__ == "__main__":
    unittest.main()
