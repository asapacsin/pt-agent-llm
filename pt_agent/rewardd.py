"""Trusted reward and hidden-evaluation process, deliberately outside every sandbox.

The rollout side never computes a reward. It sends a parsed prediction plus a case id over a
pipe to this daemon, which alone can read the expected answers, and receives back only the
feedback class its disclosure mode permits. See
docs/specs/sandboxed-rollout-execution.md#trusted-reward-daemon.

Run standalone as `python -m pt_agent.rewardd`; the training pipeline uses `RewardBroker`.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

from .data import read_jsonl, validate_example
from .scoring import graded_reward, score_prediction, summarize, one_sided_cp_lower

DISCLOSURE_MODES = ("reward_only", "field_names", "aggregate")
STRUCTURAL_FIELDS = ("format", "call_count", "tool_name", "arguments", "unexpected_call", "reply", "keys")
# Fixed codes. The reason is chosen from this list rather than built from the comparison, so
# a failed rollout cannot be walked into revealing the expected value.
REASONS = {
    "format": "malformed_call",
    "call_count": "call_count",
    "tool_name": "wrong_tool",
    "arguments": "malformed_arguments",
    "unexpected_call": "unexpected_call",
    "reply": "missing_reply",
    "keys": "wrong_arguments",
}
MAX_FRAME_BYTES = 2_000_000


class RewardProtocolError(RuntimeError):
    pass


def _reason(strict: dict[str, Any], disclosure: str) -> tuple[str, list[str]]:
    if strict["pass"]:
        return "ok", []
    field_errors = [f for f in strict.get("field_errors") or [] if f]
    code = next((REASONS[f] for f in STRUCTURAL_FIELDS if f in field_errors), "wrong_arguments")
    names = [f for f in field_errors if f not in STRUCTURAL_FIELDS]
    return code, (names if disclosure == "field_names" else [])


def verdict(case: dict[str, Any], prediction: dict[str, Any], disclosure: str = "reward_only") -> dict[str, Any]:
    """Score one prediction against one hidden case and apply the disclosure policy."""
    strict = score_prediction(prediction, case)
    reward = graded_reward(prediction, case) if case["expected_action"] == "call" else float(strict["pass"])
    code, names = _reason(strict, disclosure)
    out: dict[str, Any] = {"ok": True, "pass": bool(strict["pass"]), "reward": float(reward), "reason": code}
    if names:
        out["fields"] = names
    if strict.get("semantic_review_required"):
        out["semantic_review_required"] = True
    return out


def load_cases(paths: Iterable[str | Path]) -> dict[str, dict[str, Any]]:
    cases: dict[str, dict[str, Any]] = {}
    for path in paths:
        for row in read_jsonl(path):
            validate_example(row)
            if row["id"] in cases:
                raise RewardProtocolError(f"duplicate case id in the trusted manifest: {row['id']}")
            cases[row["id"]] = row
    if not cases:
        raise ValueError(f"No trusted cases loaded from {[str(p) for p in paths]}")
    return cases


def to_record(case: dict[str, Any], strict: dict[str, Any]) -> dict[str, Any]:
    return {"id": case["id"], "language": case["language"], "expected_action": case["expected_action"], "score": strict}


def aggregate(rows: list[dict[str, Any]], *, confidence: float = 0.95) -> dict[str, Any]:
    """Per-language counts and intervals only. Never a case id, never an expected value."""
    summary = summarize(rows)
    for cell in summary.values():
        cell["cp_lower"] = one_sided_cp_lower(cell["correct"], cell["n"], confidence)
    return summary


def serve(stream_in=sys.stdin, stream_out=sys.stdout, *, nonce: str, cases: dict[str, dict[str, Any]],
          disclosure: str = "reward_only", confidence: float = 0.95, out_path: Path | None = None) -> None:
    """Answer one JSON object per line until EOF. Unknown shapes are refused, not scored."""
    if disclosure not in DISCLOSURE_MODES:
        raise ValueError(f"disclosure must be one of {DISCLOSURE_MODES}")
    seen: list[dict[str, Any]] = []
    handle = out_path.open("a", encoding="utf-8") if out_path else None

    def reply(payload: dict[str, Any]) -> None:
        stream_out.write(json.dumps(payload, sort_keys=True) + "\n")
        stream_out.flush()

    try:
        for line in stream_in:
            if len(line) > MAX_FRAME_BYTES:
                reply({"ok": False, "error": "frame_too_large"})
                continue
            try:
                request = json.loads(line)
            except ValueError:
                reply({"ok": False, "error": "malformed_request"})
                continue
            if not isinstance(request, dict) or request.get("nonce") != nonce:
                # A forged or replayed request is a protocol error, never a scoring request.
                reply({"ok": False, "error": "unauthorized"})
                continue
            op, keys = request.get("op"), set(request)
            if op == "ping" and keys == {"op", "nonce"}:
                reply({"ok": True, "service": "rewardd", "disclosure": disclosure, "cases": len(cases)})
            elif op == "score" and keys == {"op", "nonce", "case_id", "prediction"}:
                if disclosure == "aggregate":
                    # Held-out scoring must not be readable per case, or the test split becomes
                    # a query interface and can be mined one rollout at a time.
                    reply({"ok": False, "error": "disclosure_denied"})
                    continue
                case = cases.get(request["case_id"])
                if case is None:
                    # Only ids present at startup can be scored, so a rollout cannot ask about a
                    # case it was not given.
                    reply({"ok": False, "error": "unknown_case"})
                    continue
                if not isinstance(request["prediction"], dict) or "calls" not in request["prediction"]:
                    reply({"ok": False, "error": "malformed_prediction"})
                    continue
                result = verdict(case, request["prediction"], disclosure)
                result["case_id"] = request["case_id"]
                reply(result)
            elif op == "record" and keys == {"op", "nonce", "rows"} and isinstance(request["rows"], list):
                accepted = 0
                for row in request["rows"]:
                    if not isinstance(row, dict) or set(row) != {"case_id", "prediction"}:
                        reply({"ok": False, "error": "malformed_rows"})
                        break
                    case = cases.get(row["case_id"])
                    if case is None or not isinstance(row["prediction"], dict):
                        reply({"ok": False, "error": "unknown_case"})
                        break
                    strict = score_prediction(row["prediction"], case)
                    seen.append(to_record(case, strict))
                    if handle:
                        handle.write(json.dumps({**seen[-1], "prediction": row["prediction"]}, sort_keys=True) + "\n")
                    accepted += 1
                else:
                    handle.flush() if handle else None
                    reply({"ok": True, "recorded": accepted})
            elif op == "report" and keys == {"op", "nonce"}:
                reply({"ok": True, "summary": aggregate(seen, confidence=confidence), "n": len(seen)})
            else:
                reply({"ok": False, "error": "unsupported_request"})
    finally:
        if handle:
            handle.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Trusted reward daemon. Keep this process outside the sandbox.")
    parser.add_argument("--cases", required=True, nargs="+", help="Hidden case files, readable only by this process.")
    parser.add_argument("--nonce", default=os.environ.get("REWARD_NONCE", ""), help="Per-run token; requests without it are refused.")
    parser.add_argument("--disclosure", choices=DISCLOSURE_MODES, default="reward_only")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--out", help="Where to append fully scored rows; written by this process, never by a rollout.")
    args = parser.parse_args(argv)
    if not args.nonce:
        parser.error("--nonce is required so that only the trainer can request a verdict")
    serve(nonce=args.nonce, cases=load_cases(args.cases), disclosure=args.disclosure,
          confidence=args.confidence, out_path=Path(args.out) if args.out else None)
    return 0


class RewardBroker:
    """Client side of the daemon: one pipe pair, no shared filesystem, nonce-checked."""

    def __init__(self, child: subprocess.Popen, nonce: str, disclosure: str):
        self.child = child
        self.nonce = nonce
        self.disclosure = disclosure
        self.requests = 0
        self.refusals = 0

    @classmethod
    def spawn(cls, config: dict[str, Any], *, cases: list[str | Path], disclosure: str = "reward_only",
              python: str | None = None, out_path: str | Path | None = None) -> "RewardBroker":
        if disclosure not in DISCLOSURE_MODES:
            raise ValueError(f"disclosure must be one of {DISCLOSURE_MODES}")
        root = Path(config.get("_root", Path.cwd()))
        nonce = secrets.token_hex(16)
        confidence = float((config.get("evaluation") or {}).get("one_sided_confidence", 0.95))
        command = [python or sys.executable, "-m", "pt_agent.rewardd",
                   "--disclosure", disclosure, "--confidence", str(confidence), "--nonce", nonce,
                   "--cases", *[str(Path(path).resolve()) for path in cases]]
        if out_path:
            command += ["--out", str(Path(out_path).resolve())]
        # The nonce is in this child's argv only. It is absent from the sandbox environment,
        # and /proc is namespaced, so a rollout cannot read it.
        child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True, encoding="utf-8", cwd=str(root))
        broker = cls(child, nonce, disclosure)
        if broker.call({"op": "ping"}).get("service") != "rewardd":
            detail = (child.stderr.read() or "")[:600] if child.stderr else ""
            broker.close()
            raise RewardProtocolError(f"reward daemon did not identify itself; refusing to train: {detail}")
        return broker

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        if self.child.poll() is not None:
            raise RewardProtocolError(f"reward daemon exited with {self.child.returncode}")
        if not self.child.stdin or not self.child.stdout:
            raise RewardProtocolError("reward daemon has no pipe pair")
        self.child.stdin.write(json.dumps({**request, "nonce": self.nonce}, sort_keys=True) + "\n")
        self.child.stdin.flush()
        line = self.child.stdout.readline()
        if not line:
            detail = (self.child.stderr.read() or "")[:600] if self.child.stderr else ""
            raise RewardProtocolError(f"reward daemon closed the pipe: {detail}")
        try:
            reply = json.loads(line)
        except ValueError:
            self.close()
            raise RewardProtocolError("reward daemon sent a non-JSON frame")
        self.requests += 1
        if not isinstance(reply, dict):
            raise RewardProtocolError("reward daemon sent a non-object frame")
        if not reply.get("ok"):
            self.refusals += 1
        return reply

    def score(self, case_id: str, prediction: dict[str, Any]) -> dict[str, Any]:
        """One rollout verdict: pass, reward and a reason code, filtered by disclosure mode."""
        return self.call({"op": "score", "case_id": case_id, "prediction": prediction})

    def record(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Hand over whole scored-case rows for held-out evaluation; detail stays in the daemon."""
        return self.call({"op": "record", "rows": rows})

    def report(self) -> dict[str, Any]:
        return self.call({"op": "report"})

    def close(self) -> None:
        for stream in (self.child.stdin, self.child.stdout, self.child.stderr):
            try:
                if stream is not None and not stream.closed:
                    stream.close()
            except OSError:
                pass
        if self.child.poll() is None:
            self.child.terminate()
            try:
                self.child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait(timeout=5)

    def __enter__(self) -> "RewardBroker":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


if __name__ == "__main__":
    raise SystemExit(main())
