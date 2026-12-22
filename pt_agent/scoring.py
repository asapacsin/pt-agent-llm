"""Strict parsing and exact first-response scoring."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any

from .data import TOOL_NAME, validate_example


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate argument key: {key}")
        result[key] = value
    return result


def _json_object_from(text: str, start: int) -> tuple[dict[str, Any], int] | None:
    """Decode one balanced JSON object, respecting quoted braces and escapes."""
    opening = text.find("{", start)
    if opening < 0:
        return None
    depth, quoted, escaped = 0, False, False
    for index in range(opening, len(text)):
        char = text[index]
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    value = json.loads(text[opening:index + 1], object_pairs_hook=_unique_fields)
                except (ValueError, json.JSONDecodeError):
                    return None
                return (value, index + 1) if isinstance(value, dict) else None
    return None


def parse_generated(text: str) -> dict[str, Any]:
    """Parse native Qwen/HF tool-call markers and reject malformed/multiple calls."""
    call_markers = list(re.finditer(r"(?:<tool_call>|\bto\s*=\s*[\w.-]+)", text))
    if not call_markers:
        return {"calls": [], "content": text}
    if len(call_markers) != 1:
        return {"calls": [None] * len(call_markers), "content": ""}
    marker = call_markers[0]
    segment = text[marker.start():]
    if segment.startswith("<tool_call>"):
        decoded = _json_object_from(segment, len("<tool_call>"))
        if decoded is None:
            return {"calls": [None], "content": ""}
        obj, _ = decoded
        name = obj.get("name")
        arguments = obj.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments, object_pairs_hook=_unique_fields)
            except (ValueError, json.JSONDecodeError):
                return {"calls": [None], "content": ""}
        return {"calls": [{"name": name, "arguments": arguments}], "content": ""}

    header_end = min((position for token in ("\n", "<|", " ")
                      if (position := segment.find(token, 2)) >= 0), default=len(segment))
    header = segment[:header_end]
    match = re.search(r"\bto\s*=\s*([\w.-]+)", header)
    if not match:
        return {"calls": [None], "content": ""}
    decoded = _json_object_from(segment, header_end)
    if decoded is None:
        return {"calls": [None], "content": ""}
    arguments, _ = decoded
    return {"calls": [{"name": match.group(1), "arguments": arguments}], "content": ""}


def score_prediction(prediction: dict[str, Any], example: dict[str, Any]) -> dict[str, Any]:
    validate_example(example)
    calls = prediction.get("calls")
    if not isinstance(calls, list):
        return {"pass": False, "error": "invalid tool format", "field_errors": ["format"]}
    if example["expected_action"] == "call":
        if len(calls) != 1:
            return {"pass": False, "error": f"expected exactly one call, got {len(calls)}", "field_errors": ["call_count"]}
        call = calls[0]
        if not isinstance(call, dict) or call.get("name") != TOOL_NAME:
            return {"pass": False, "error": "wrong function or malformed call", "field_errors": ["tool_name"]}
        args, expected = call.get("arguments"), example["expected_call"]
        if not isinstance(args, dict):
            return {"pass": False, "error": "arguments are not an object", "field_errors": ["arguments"]}
        field_errors = []
        if args.keys() != expected.keys():
            field_errors.append("keys")
        for key in expected.keys() | args.keys():
            if key not in args or key not in expected or type(args[key]) is not type(expected.get(key)) or args[key] != expected.get(key):
                field_errors.append(key)
        return {"pass": not field_errors, "error": "" if not field_errors else "wrong " + ", ".join(field_errors), "field_errors": field_errors}
    if calls:
        return {"pass": False, "error": "unexpected tool call", "field_errors": ["unexpected_call"]}
    reply = prediction.get("content", "")
    if not isinstance(reply, str) or not reply.strip():
        return {"pass": False, "error": "missing reply", "field_errors": ["reply"]}
    # A nonempty string is only an operational no-call check, not semantic quality.
    return {"pass": True, "error": "", "field_errors": [], "semantic_review_required": True}


def graded_reward(prediction: dict[str, Any], example: dict[str, Any]) -> float:
    """Training-only partial credit for a complete search; never an evaluation metric.

    A pass scores 1. A single well-formed search_hotel call that fails scores
    0.125 per exactly correct argument, less 0.125 per unexpected one, so it can
    reach at most 0.375. Everything else scores 0.
    """
    if example["expected_action"] != "call":
        raise ValueError("graded_reward is defined only for complete searches")
    if score_prediction(prediction, example)["pass"]:
        return 1.0
    calls = prediction.get("calls")
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict) or calls[0].get("name") != TOOL_NAME:
        return 0.0
    args, expected = calls[0].get("arguments"), example["expected_call"]
    if not isinstance(args, dict):
        return 0.0
    correct = sum(key in args and type(args[key]) is type(value) and args[key] == value for key, value in expected.items())
    return max(0.0, 0.125 * (correct - len(args.keys() - expected.keys())))


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, Counter[str]] = {}
    for row in records:
        key = f"{row['language']}:{row['expected_action']}"
        count = groups.setdefault(key, Counter())
        count["total"] += 1
        count["pass"] += bool(row["score"]["pass"])
    out = {}
    for key, values in groups.items():
        n, k = values["total"], values["pass"]
        out[key] = {"n": n, "correct": k, "accuracy": k / n, "wilson_95": wilson_interval(k, n)}
    return out


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("invalid binomial count")
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def one_sided_cp_lower(successes: int, total: int, confidence: float = 0.95) -> float:
    """Exact Clopper-Pearson lower confidence limit by binomial-tail inversion."""
    if total <= 0 or not 0 <= successes <= total or not 0 < confidence < 1:
        raise ValueError("invalid binomial confidence request")
    if successes == 0:
        return 0.0
    alpha = 1.0 - confidence

    def tail(prob: float) -> float:
        term = math.comb(total, successes) * prob ** successes * (1 - prob) ** (total - successes)
        cumulative = term
        for k in range(successes, total):
            term *= (total - k) / (k + 1) * prob / (1 - prob)
            cumulative += term
        return cumulative

    lo, hi = 0.0, successes / total
    for _ in range(80):
        mid = (lo + hi) / 2
        if tail(mid) < alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
