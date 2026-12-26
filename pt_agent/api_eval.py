"""OpenAI-compatible hosted API evaluator for Step 5 / Arm 0 baselines.

Designed for Alibaba Cloud Model Studio standard Free Quota API keys (`sk-...`)
and other OpenAI-compatible endpoints without adding third-party dependencies.
Explicitly refuses Alibaba Token Plan / Coding Plan keys (`sk-sp-...`), which
are restricted to interactive coding tools.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .data import TOOL, read_jsonl, system_prompt
from .scoring import _unique_fields, one_sided_cp_lower, parse_generated, score_prediction, summarize


def _rooted(config: dict[str, Any], path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else Path(config["_root"]) / candidate

DEFAULT_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "deepseek-v4.1-flash-1214"
RECOMMENDED_FREE_QUOTA_MODELS = (
    "deepseek-v4.1-flash-1214",
    "glm-5.4",
    "qwen4-35b-a3b",
)


def validate_api_key(api_key: str, *, allow_subscription_key: bool = False) -> str:
    cleaned = api_key.strip()
    if not cleaned:
        raise ValueError("Missing API key. Export DASHSCOPE_API_KEY (or pass --api-key-env) using a standard sk-... Model Studio key.")
    if cleaned.startswith("sk-sp-") and not allow_subscription_key:
        raise ValueError(
            "Refused Alibaba Token Plan / Coding Plan key (prefix 'sk-sp-'). "
            "Subscription keys are restricted to interactive coding tools and prohibit automated scripts. "
            "Create a standard Model Studio API key ('sk-...') under API Keys with Free Quota + Stop-on-Exhaust enabled."
        )
    return cleaned


def build_chat_payload(row: dict[str, Any], *, model: str, max_tokens: int, temperature: float = 0.0) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt(row["reference_date"])},
            {"role": "user", "content": row["user"]},
        ],
        "tools": [TOOL],
        "tool_choice": "auto",
        "temperature": temperature,
        "max_tokens": max_tokens,
    }


def parse_api_response(response_body: dict[str, Any]) -> tuple[dict[str, Any], str, int]:
    """Convert an OpenAI-compatible chat completion response into scoring.score_prediction format."""
    choices = response_body.get("choices")
    if not isinstance(choices, list) or not choices:
        return {"calls": [None], "content": ""}, json.dumps(response_body, ensure_ascii=False), 0
    message = choices[0].get("message") or {}
    usage = response_body.get("usage") or {}
    completion_tokens = int(usage.get("completion_tokens") or 0)
    raw = json.dumps(message, ensure_ascii=False)

    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        if len(tool_calls) != 1:
            return {"calls": [None] * len(tool_calls), "content": ""}, raw, completion_tokens
        item = tool_calls[0]
        func = item.get("function") if isinstance(item, dict) else None
        if not isinstance(func, dict):
            return {"calls": [None], "content": ""}, raw, completion_tokens
        name = func.get("name")
        arguments = func.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments, object_pairs_hook=_unique_fields)
            except (ValueError, json.JSONDecodeError):
                return {"calls": [None], "content": ""}, raw, completion_tokens
        if not isinstance(arguments, dict):
            return {"calls": [None], "content": ""}, raw, completion_tokens
        return {"calls": [{"name": name, "arguments": arguments}], "content": ""}, raw, completion_tokens

    content = message.get("content") or ""
    if not isinstance(content, str):
        content = str(content)
    # Fall back to text parser in case the hosted model emitted <tool_call> tags in content.
    parsed = parse_generated(content)
    return parsed, raw, completion_tokens


def call_chat_completions(
    *,
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout_seconds: float = 60.0,
) -> dict[str, Any]:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"API HTTP {exc.code} from {endpoint}: {detail}") from exc


def sanitize_run_name(model: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model).strip("_")
    return f"api_{slug or 'hosted'}"


def run_api_evaluation(
    config: dict[str, Any],
    *,
    split: str,
    language: str,
    model: str,
    base_url: str,
    api_key: str,
    run_name: str | None = None,
    max_cases: int = 0,
    temperature: float = 0.0,
    timeout_seconds: float = 60.0,
    request_fn=call_chat_completions,
) -> Path:
    validate_api_key(api_key)
    dataset_path = _rooted(config, "data/pilot.jsonl") if split == "pilot" else _rooted(config, config["data"][split])
    rows = read_jsonl(dataset_path)
    if language != "all":
        rows = [row for row in rows if row["language"] == language]
    if max_cases > 0:
        rows = rows[:max_cases]
    if not rows:
        raise SystemExit(f"No cases selected from {dataset_path}")

    languages = sorted({row["language"] for row in rows})
    run = run_name or sanitize_run_name(model)
    max_tokens = int(config["training"]["max_new_tokens"])
    records: list[dict[str, Any]] = []
    prompt_tokens_total = 0
    completion_tokens_total = 0

    for row in rows:
        payload = build_chat_payload(row, model=model, max_tokens=max_tokens, temperature=temperature)
        started = time.perf_counter()
        response_body = request_fn(
            base_url=base_url,
            api_key=api_key,
            payload=payload,
            timeout_seconds=timeout_seconds,
        )
        latency = time.perf_counter() - started
        usage = response_body.get("usage") or {}
        prompt_tokens_total += int(usage.get("prompt_tokens") or 0)
        prediction, raw, completion_tokens = parse_api_response(response_body)
        completion_tokens_total += completion_tokens
        record = {
            "id": row["id"],
            "scenario_id": row["scenario_id"],
            "language": row["language"],
            "expected_action": row["expected_action"],
            "prediction": prediction,
            "raw_completion": raw,
            "completion_tokens": completion_tokens,
            "latency_seconds": latency,
            "score": score_prediction(prediction, row),
        }
        records.append(record)
        print(json.dumps({"run": run, **record}, ensure_ascii=False), flush=True)

    metrics = summarize(records)
    metrics["runtime"] = {
        "mean_latency_seconds": sum(r["latency_seconds"] for r in records) / len(records),
        "mean_completion_tokens": sum(r["completion_tokens"] for r in records) / len(records),
        "total_prompt_tokens": prompt_tokens_total,
        "total_completion_tokens": completion_tokens_total,
    }
    metrics["error_counts"] = {}
    for row in records:
        for error in row["score"]["field_errors"]:
            metrics["error_counts"][error] = metrics["error_counts"].get(error, 0) + 1

    output = _rooted(config, config["training"]["output_dir"]) / run
    output.mkdir(parents=True, exist_ok=True)
    (output / f"predictions_{split}.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
        encoding="utf-8",
    )
    report = {
        "run": run,
        "provider_base_url": base_url,
        "model": model,
        "split": split,
        "dataset": str(dataset_path),
        "pilot_is_diagnostic_only": split == "pilot",
        "groups": metrics,
        "pt_pt_call_one_sided_95_lower": {
            lang: one_sided_cp_lower(
                sum(1 for r in records if r["language"] == lang and r["expected_action"] == "call" and r["score"]["pass"]),
                sum(1 for r in records if r["language"] == lang and r["expected_action"] == "call"),
            )
            for lang in languages
            if any(r["language"] == lang and r["expected_action"] == "call" for r in records)
        },
        "semantic_no_call_review_required": any(r["expected_action"] != "call" for r in records),
    }
    (output / f"metrics_{split}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": f"evaluate_api --model {model} --split {split}",
        "provider_base_url": base_url,
        "model": model,
        "temperature": temperature,
        "max_new_tokens": max_tokens,
        "evaluation_split": split,
        "evaluation_dataset": str(dataset_path),
        "cases_evaluated": len(records),
        "total_prompt_tokens": prompt_tokens_total,
        "total_completion_tokens": completion_tokens_total,
        "quota_note": "Intended for standard Model Studio Free Quota API key (sk-..., Stop-on-Exhaust enabled); zero private PII.",
    }
    (output / f"eval_metadata_{split}.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"run": run, "metrics": report}, ensure_ascii=False), file=sys.stderr)
    return output


def evaluate_api():
    from .config import load_config

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Step 5 / Arm 0 hosted API baseline (e.g., Alibaba Cloud Model Studio Free Quota: "
            + ", ".join(RECOMMENDED_FREE_QUOTA_MODELS)
            + ") using the same exact scoring as local SFT/GRPO runs."
        )
    )
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Hosted model ID (default: {DEFAULT_MODEL}).")
    parser.add_argument("--base-url", default=os.environ.get("DASHSCOPE_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY", help="Environment variable holding standard sk-... API key.")
    parser.add_argument("--run-name", help="Output directory name under output_dir (default: api_<model>).")
    parser.add_argument("--split", choices=("pilot", "train", "validation", "test"), default=None)
    parser.add_argument("--language", choices=("pt-PT", "en", "zh-TW", "all"), default="all")
    parser.add_argument("--max-cases", type=int, default=0, help="Optional cap on evaluated rows (0 = all).")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()
    config = load_config(args.config)
    split = args.split or config["evaluation"].get("split", "test")
    api_key = os.environ.get(args.api_key_env, "")
    run_api_evaluation(
        config,
        split=split,
        language=args.language,
        model=args.model,
        base_url=args.base_url,
        api_key=api_key,
        run_name=args.run_name,
        max_cases=args.max_cases,
        temperature=args.temperature,
        timeout_seconds=args.timeout,
    )
