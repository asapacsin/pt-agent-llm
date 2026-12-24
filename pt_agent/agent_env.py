"""Tool environment for agentic rollouts. Every call runs inside the sandbox.

`Sandbox` is the security boundary; this module only decides what a tool call means and
what the policy is allowed to see back. There is deliberately no second runner here: if a
tool executes at all, it executes through `sandbox.run`, and a sandbox that cannot be opened
means no tool call executes.

The task fixture is written into the workspace rather than passed on the command line. A
long JSON payload on argv is visible in the namespace's process list, and the model controls
that text, so the file is both smaller and less leak-prone.
"""

from __future__ import annotations

import json
import shlex
import uuid
from pathlib import Path
from typing import Any, Callable

from .sandbox import CHILD_WORKSPACE, Sandbox, SandboxUnavailable

INVENTORY_FILE = "inventory.json"

TOOL_SCHEMA = {
    "run_shell": {"description": "Run a bash script in the rollout workspace.", "parameters": {"type": "object", "properties": {"script": {"type": "string"}}, "required": ["script"], "additionalProperties": False}},
    "run_python": {"description": "Run Python source in the rollout workspace.", "parameters": {"type": "object", "properties": {"source": {"type": "string"}}, "required": ["source"], "additionalProperties": False}},
    "write_file": {"description": "Write a text file inside the rollout workspace.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"], "additionalProperties": False}},
    "read_file": {"description": "Read a text file from the rollout workspace.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": False}},
    "list_files": {"description": "List files in the rollout workspace.", "parameters": {"type": "object", "properties": {"path": {"type": "string", "default": "."}}, "required": [], "additionalProperties": False}},
}

RUNNER_SCRIPT = """import json, sys
from pathlib import Path
spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
data = spec["data"]
rows = data["rows"] if isinstance(data, dict) and "rows" in data else data
# A small named-function set, because eval with no builtins cannot express an ordering.
# This is usability, not security: the containment is the mount namespace around it.
builtins = {"sorted": sorted, "min": min, "max": max, "len": len, "sum": sum, "round": round,
            "abs": abs, "any": any, "all": all, "str": str, "int": int, "float": float,
            "bool": bool, "list": list, "dict": dict, "enumerate": enumerate, "zip": zip, "json": json}
try:
    value = eval(spec["expression"], {"__builtins__": builtins}, {"data": data, "rows": rows})
except Exception as exc:
    print("%s: %s" % (type(exc).__name__, exc), file=sys.stderr)
    raise SystemExit(1)
if not isinstance(value, str):
    value = json.dumps(value, ensure_ascii=False, default=str)
sys.stdout.write(value)
"""


class ToolRefused(Exception):
    """A call that is never executed, because it is not an allowed tool or is malformed."""


def refusal(reason: str, detail: str = "") -> dict[str, Any]:
    return {"ok": False, "output": detail or reason, "reason": reason}


class ToolEnvironment:
    """Bounded, sandbox-backed tools for one rollout."""

    def __init__(self, sandbox: Sandbox, *, max_observation_chars: int = 4000,
                 extra_tools: dict[str, Callable[[dict[str, Any]], str]] | None = None):
        self.sandbox = sandbox
        self.max_observation_chars = max_observation_chars
        self.calls = 0
        self.refusals = 0
        self.history: list[dict[str, Any]] = []
        self.extra_tools = extra_tools or {}

    def place_fixture(self, payload: dict[str, Any]) -> str:
        name = f"_fixture_{uuid.uuid4().hex[:8]}.json"
        self.sandbox.write_file(name, json.dumps(payload, ensure_ascii=False, sort_keys=True))
        return name

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Dispatch one parsed tool call. Returns an observation record, never raises."""
        self.calls += 1
        try:
            outcome = self._dispatch(name, arguments)
        except ToolRefused as exc:
            self.refusals += 1
            outcome = refusal("refused", str(exc))
        except SandboxUnavailable as exc:
            raise  # A broken isolation backend must stop the run, not become an observation.
        except Exception as exc:  # A tool error is data for the policy, not a training crash.
            outcome = refusal("tool_error", f"{type(exc).__name__}: {exc}")
        record = {"tool": name, **outcome}
        record["output"] = str(record.get("output", ""))[: self.max_observation_chars]
        self.history.append(record)
        return record

    def render(self, observation: dict[str, Any]) -> str:
        return f"<observation tool={observation['tool']} ok={str(observation['ok']).lower()}>\n{observation['output']}\n</observation>"

    def _dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(name, str) or not name:
            raise ToolRefused("missing tool name")
        if not isinstance(arguments, dict):
            raise ToolRefused("arguments must be an object")
        if name in self.extra_tools:
            spec = TOOL_SCHEMA.get(name) or {"parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": True}}
            _validate(spec, arguments)
            return {"ok": True, "output": self.extra_tools[name](arguments)}
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None or name not in TOOL_SCHEMA:
            # Counted for the reward log, and executed nowhere. The isolation does not depend
            # on this check: there is no code path from an unknown name to a subprocess.
            raise ToolRefused(f"tool {name!r} is not available in this rollout")
        _validate(TOOL_SCHEMA[name], arguments)
        return handler(arguments)

    def _tool_run_shell(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return _outcome(self.sandbox.run_shell(arguments["script"]))

    def _tool_run_python(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return _outcome(self.sandbox.run_python(arguments["source"]))

    def _tool_write_file(self, arguments: dict[str, Any]) -> dict[str, Any]:
        # One containment implementation, so a call cannot drift from what run_python already does.
        self.sandbox.write_file(arguments["path"], arguments["content"])
        return {"ok": True, "output": f"wrote {len(arguments['content'])} characters"}

    def _tool_read_file(self, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            return {"ok": True, "output": self.sandbox.read_file(arguments["path"])}
        except (OSError, ValueError) as exc:
            return {"ok": False, "output": f"{type(exc).__name__}: {exc}", "reason": "read_failed"}

    def _tool_list_files(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True, "output": "\n".join(self.sandbox.list_files(arguments.get("path", ".")))}

    def run_search(self, arguments: dict[str, Any], fixture: Any) -> dict[str, Any]:
        """Evaluate a read-only expression against the rollout's fixture, inside the sandbox."""
        expression = arguments.get("expression")
        if not isinstance(expression, str) or not expression:
            raise ToolRefused("expression must be a non-empty string")
        if len(expression) > 4000:
            raise ToolRefused("expression too long")
        token = uuid.uuid4().hex[:8]
        spec_path = self.sandbox.resolve(f"_spec_{token}.json")
        script_path = self.sandbox.resolve(f"_runner_{token}.py")
        spec_path.write_text(json.dumps({"expression": expression, "data": fixture}, ensure_ascii=False), encoding="utf-8")
        script_path.write_text(RUNNER_SCRIPT, encoding="utf-8")
        try:
            result = self.sandbox.run([self.sandbox.policy.interpreter,
                                       f"{CHILD_WORKSPACE}/{script_path.name}",
                                       f"{CHILD_WORKSPACE}/{spec_path.name}"])
        finally:
            for path in (spec_path, script_path):
                path.unlink(missing_ok=True)
        return _outcome(result)


def visible_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The subset of a case that is legitimately visible to the policy."""
    keep = ("id", "city", "check_in", "check_out", "guests", "rooms", "available", "price_eur", "reference_date")
    return [{key: row[key] for key in keep if key in row} for row in rows]


def mount_inventory(env: ToolEnvironment, row: dict[str, Any]) -> bool:
    """Put the case's visible inventory in the rollout workspace. False when the case has none.

    Without this the tools have nothing to read, so a rollout can only be scored on whether the
    model invented a call, and the agentic reward says nothing about tool use. The keep-list in
    `visible_rows` decides what the namespace sees, and `tests/test_sandbox.py` asserts that list
    rather than trusting this sentence. Note what it does not do: an inventory that contains the
    case's own city and dates hands the answer to a model that reads the file, which rewards
    retrieval over the extraction being measured. Authored fixtures should span more cities and
    date ranges than the request, and a case whose inventory states the answer verbatim is not a
    case this branch should train on.
    """
    rows = row.get("inventory")
    if not rows:
        return False
    env.sandbox.write_file(INVENTORY_FILE, json.dumps(visible_rows(rows), ensure_ascii=False, indent=1))
    return True


def _validate(spec: dict[str, Any], arguments: dict[str, Any]) -> None:
    """Shape check for accounting and error messages. Containment is the namespace's job."""
    properties = spec["parameters"]["properties"]
    required = spec["parameters"].get("required", [])
    if spec["parameters"].get("additionalProperties") is False and set(arguments) - set(properties):
        raise ToolRefused("unexpected arguments: " + ", ".join(sorted(set(arguments) - set(properties))))
    for name in required:
        if name not in arguments:
            raise ToolRefused(f"missing argument: {name}")
    for name, value in arguments.items():
        if name not in properties:
            continue
        expected = properties[name].get("type")
        if expected == "string" and not isinstance(value, str):
            raise ToolRefused(f"{name} must be a string")
        if expected == "string" and "\0" in value:
            raise ToolRefused(f"{name} must not contain NUL")
        if expected == "integer" and type(value) is not int:
            raise ToolRefused(f"{name} must be an integer")


def _outcome(result) -> dict[str, Any]:
    if result.timed_out:
        return {"ok": False, "output": (result.stdout or "") + "\nerror: timed out", "reason": "timed_out"}
    text = result.stdout if result.returncode == 0 else (result.stderr or result.stdout or f"exit {result.returncode}")
    return {"ok": result.returncode == 0, "output": text.strip(), "exit": result.returncode}
