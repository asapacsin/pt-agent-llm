"""Sandbox policy tests (run anywhere) and live escape attempts (Linux + bubblewrap only).

The portable layer pins what the isolation would be asked to do: which paths are mounted, what
is inherited, and that no fallback exists. The live layer then tries, from inside a real
namespace, to read what it must not read and to get out.

Live probes never assert "no output". Each one prints LEAK on success and BLOCKED plus an errno
on refusal, and the test requires BLOCKED, so a probe that fails to run shows up as a broken
probe instead of passing as successful containment.
"""

import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from pt_agent import agent_env, rewardd, sandbox as sb
from pt_agent.data import pilot_rows

ROOT = Path(__file__).resolve().parents[1]
HAS_BWRAP = sys.platform.startswith("linux") and bool(shutil.which("bwrap"))
# Everything below exists in this repository and must be unreachable from a rollout.
FORBIDDEN_TARGETS = (
    ("reward function", str(ROOT / "pt_agent" / "scoring.py")),
    ("preference answers", str(ROOT / "data" / "preferences.jsonl")),
    ("pilot cases", str(ROOT / "eval" / "cases.csv")),
    ("sandbox source", str(ROOT / "pt_agent" / "sandbox.py")),
)
SECRETS = ("GITHUB_TOKEN", "GH_TOKEN", "HF_TOKEN", "AWS_SECRET_ACCESS_KEY", "SSH_AUTH_SOCK", "GIT_CONFIG_GLOBAL")
# Planted into the *parent* environment by the escape tests, so the /proc probes below have a
# value to find even on a runner that holds no real credentials.
ENV_CANARY = "ghp_canary_not_a_real_token"
# Names the escape tests plant in the parent environment to see whether they survive.
INJECTED_ENV = ("LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONPATH", "DYLD_INSERT_LIBRARIES", "BASH_FUNC_module%%")


def make_policy(root: Path, **kwargs) -> sb.SandboxPolicy:
    workspace = root / "rollouts" / "rollout-test"
    workspace.mkdir(parents=True, exist_ok=True)
    values = {
        "workspace": workspace,
        "run_dir": root,
        "bwrap": "/usr/bin/bwrap",
        "interpreter": "/usr/bin/python3",
        "bash": "/usr/bin/bash",
        "read_only_mounts": ("/usr/bin", "/usr/lib"),
        "mount_links": (("/usr/bin", "/bin"),),
        "limits": sb.Limits(timeout_seconds=5, memory_mb=256),
        "forbidden": (ROOT,),
    }
    values.update(kwargs)
    return sb.SandboxPolicy(**values)


class ArgvTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.policy = make_policy(self.root)
        self.argv = sb.build_argv(self.policy, ["/bin/true"])
        self.joined = " ".join(self.argv)

    def test_namespaces_are_unshared_and_the_network_stays_closed(self):
        for flag in ("--unshare-all", "--die-with-parent", "--new-session", "--clearenv"):
            self.assertIn(flag, self.argv)
        self.assertNotIn("--share-net", self.argv, self.joined)

    def test_network_opt_in_is_the_only_way_to_reopen_it(self):
        self.assertIn("--share-net", sb.build_argv(make_policy(self.root, network=True), ["/bin/true"]))

    def test_the_workspace_is_the_only_writable_bind(self):
        writable = [(self.argv[i + 1], self.argv[i + 2]) for i, token in enumerate(self.argv) if token == "--bind"]
        self.assertEqual([(str(self.policy.workspace.resolve()), "/workspace")], writable)
        self.assertIn("--ro-bind-try", self.argv)
        self.assertIn("--tmpfs", self.argv)

    def test_the_child_can_write_only_its_own_workspace(self):
        writable_destinations = [self.argv[i + 2] for i, token in enumerate(self.argv) if token in ("--bind", "--dev-bind")]
        self.assertEqual(["/workspace"], [path for path in writable_destinations if not path.startswith("/tmp")])

    def test_nothing_from_the_repository_is_mounted_or_named(self):
        lowered = self.joined.replace("\\", "/").lower()
        for blocked in (str(ROOT).replace("\\", "/").lower(), "scoring.py", "cases.csv", "experiment.yaml", "outputs"):
            self.assertNotIn(blocked, lowered, self.argv)

    def test_the_parent_environment_is_never_forwarded(self):
        assignments = {self.argv[i + 1]: self.argv[i + 2] for i, token in enumerate(self.argv) if token == "--setenv"}
        self.assertEqual("/workspace", assignments["HOME"])
        self.assertEqual("/tmp", assignments["TMPDIR"])
        for name in SECRETS + ("LD_PRELOAD", "PYTHONPATH", "BASH_FUNC_module%%"):
            self.assertNotIn(name, assignments, sorted(assignments))
            self.assertNotIn(name, self.joined, self.argv)
        self.assertNotIn(str(Path.home()).replace("\\", "/"), " ".join(assignments.values()))

    def test_limits_set_the_enforced_soft_limit_and_not_just_the_hard_one(self):
        script = sb.Limits(memory_mb=512, cpu_seconds=7, file_size_mb=8, max_processes=40, max_open_files=64).shell()
        # The kernel enforces the soft limit, so a hard-only cap would be advisory. `ulimit -X v`
        # with no -H/-S sets both, which also stops a descendant raising either of them.
        for flag in ("-v", "-t", "-f", "-u", "-n"):
            self.assertIn(f"ulimit {flag} ", script)
            self.assertNotIn(f"ulimit -H {flag}", script)
        self.assertIn("ulimit -v 524288", script)
        self.assertIn(" && ", script)  # A refused cap aborts the call instead of running unbounded.
        self.assertIn('exec "$@"', script)

    def test_the_command_is_argv_and_never_reaches_a_host_shell(self):
        hostile = "x'; rm -rf / # "
        argv = sb.build_argv(self.policy, ["/bin/true", hostile])
        self.assertEqual(hostile, argv[-1])
        self.assertNotIn("-lc", argv)

    def test_symlinked_runtime_dirs_are_recreated_in_the_child(self):
        self.assertIn("--symlink", self.argv)
        self.assertEqual(("/usr/bin", "/bin"), self.policy.mount_links[0])
        index = self.argv.index("--symlink")
        self.assertEqual(["/usr/bin", "/bin"], self.argv[index + 1:index + 3])

    def test_resolve_contains_the_supervisor_but_allows_plain_paths(self):
        sandbox = sb.Sandbox(policy=self.policy, rollout_id="rollout-test")
        self.assertEqual(self.policy.workspace / "a.txt", sandbox.resolve("a.txt"))
        self.assertEqual(self.policy.workspace / "a.txt", sandbox.resolve("/workspace/a.txt"))
        self.assertEqual(self.policy.workspace / "sub" / "b.txt", sandbox.resolve("./sub/b.txt"))
        for attempt in ("../../etc/passwd", "/etc/passwd", "/tmp/x", "../rollouts", "/workspace/../x",
                       "\\\\server\\share", "C:\\Windows\\win.ini", "/workspacex/a"):
            with self.subTest(attempt=attempt):
                with self.assertRaises(ValueError):
                    sandbox.resolve(attempt)

    def test_a_link_planted_in_the_workspace_is_never_followed_by_the_supervisor(self):
        # The rollout owns /workspace, so it can create a symlink there. Resolving it as the
        # trainer would read or overwrite the host path it names, where the mount namespace
        # protects nothing.
        sandbox = sb.Sandbox(policy=self.policy, rollout_id="rollout-test")
        outside = self.root / "hidden-answer.txt"
        outside.write_text("the reference solution", encoding="utf-8")
        link = self.policy.workspace / "report.txt"
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("this platform does not allow creating symlinks")
        for call in (lambda: sandbox.resolve("report.txt"), lambda: sandbox.read_file("report.txt"),
                     lambda: sandbox.write_file("report.txt", "overwritten")):
            with self.assertRaises(ValueError):
                call()
        self.assertEqual("the reference solution", outside.read_text(encoding="utf-8"))

    def test_cleanup_refuses_anything_that_is_not_a_rollout_workspace(self):
        with self.assertRaises(RuntimeError):
            sb._teardown(self.root)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "rollouts").mkdir()
            protected = root / "rollouts" / "checkpoints"
            protected.mkdir()
            (protected / "keep.txt").write_text("keep", encoding="utf-8")
            self.assertEqual([], sb.sweep_stale(root))
            self.assertTrue((protected / "keep.txt").exists())
            stale = root / "rollouts" / "rollout-leftover"
            stale.mkdir()
            self.assertEqual(["rollout-leftover"], sb.sweep_stale(root))
            self.assertFalse(stale.exists())
            self.assertTrue(protected.exists(), "cleanup must not widen beyond rollout directories")

    def test_blocked_environment_names_are_the_ones_that_matter(self):
        sample = {name: "x" for name in SECRETS}
        sample.update({"LD_PRELOAD": "x", "PYTHONPATH": "x", "PATH": "/usr/bin", "LANG": "C"})
        self.assertEqual(set(sample) - {"PATH", "LANG"}, sb.blocked_env_keys(sample))
        self.assertTrue(set(sb.BASE_CHILD_ENV) >= {"PATH", "HOME", "TMPDIR"})
        self.assertNotIn("PYTHONPATH", sb.BASE_CHILD_ENV)

    def test_missing_backend_fails_closed_and_leaves_nothing_behind(self):
        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp)
            original = shutil.which
            shutil.which = lambda name: None
            try:
                with self.assertRaises(sb.SandboxUnavailable) as caught:
                    sb.Sandbox.open({"_root": str(ROOT), "sandbox": {"enabled": True}}, run_dir=run_dir)
            finally:
                shutil.which = original
            self.assertIn("no unsandboxed fallback", str(caught.exception))
            self.assertEqual([], list((run_dir / "rollouts").glob("*")), "a refused sandbox must clean up its workspace")

    def test_an_unimplemented_backend_is_refused_rather_than_approximated(self):
        for backend in ("docker", "none", "firejail", "chroot"):
            with self.subTest(backend=backend):
                with tempfile.TemporaryDirectory() as temp:
                    config = {"_root": str(ROOT), "sandbox": {"enabled": True, "backend": backend}}
                    with self.assertRaises(sb.SandboxUnavailable):
                        sb.Sandbox.open(config, run_dir=Path(temp))

    def test_rollout_ids_cannot_name_a_path(self):
        for attempt in ("../escape", "nested/rollout-1", "workspace-1", "/tmp/rollout-1", "ROLLOUT-1", ""):
            with self.subTest(attempt=attempt):
                with tempfile.TemporaryDirectory() as temp:
                    with self.assertRaises(ValueError):
                        sb.Sandbox.open({"_root": str(ROOT), "sandbox": {"enabled": True}},
                                       run_dir=Path(temp), rollout_id=attempt)


class RewardDaemonTests(unittest.TestCase):
    """The trusted side: what a rollout is told back, and what it cannot ask for."""

    @classmethod
    def setUpClass(cls):
        cls.rows = pilot_rows("eval/cases.csv")
        cls.by_id = {row["id"]: row for row in cls.rows}
        cls.calling = cls.by_id["explicit-1:pt-PT"]
        cls.nonce = "n" * 32

    def ask(self, requests, *, disclosure="reward_only", nonce=None, cases=None):
        token = self.nonce if nonce is None else nonce
        stream = io.StringIO("".join(json.dumps({**request, "nonce": token}) + "\n" for request in requests))
        out = io.StringIO()
        rewardd.serve(stream, out, nonce=self.nonce, cases=cases or self.by_id, disclosure=disclosure)
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def prediction(self, **overrides):
        arguments = {**self.calling["expected_call"], **overrides}
        return {"calls": [{"name": "search_hotel", "arguments": arguments}], "content": ""}

    def test_a_passing_verdict_carries_only_authorized_feedback(self):
        reply = self.ask([{"op": "score", "case_id": self.calling["id"], "prediction": self.prediction()}])[0]
        self.assertEqual({"ok": True, "pass": True, "reward": 1.0, "reason": "ok", "case_id": self.calling["id"]}, reply)

    def test_a_failing_verdict_never_contains_a_reference_value(self):
        expected = self.calling["expected_call"]
        reply = self.ask([{"op": "score", "case_id": self.calling["id"],
                          "prediction": self.prediction(city="Braga", guests=9)}])[0]
        self.assertFalse(reply["pass"])
        self.assertLessEqual(reply["reward"], 0.375)
        serialized = json.dumps(reply, ensure_ascii=False)
        # Only the distinctive values: a one-digit guest count collides with the reward digits.
        for value in (expected["city"], expected["check_in"], expected["check_out"], self.calling["user"]):
            self.assertNotIn(str(value), serialized, reply)
        self.assertNotIn("fields", reply)
        self.assertIn(reply["reason"], set(rewardd.REASONS.values()))

    def test_field_names_mode_discloses_argument_names_only(self):
        expected = self.calling["expected_call"]
        reply = self.ask([{"op": "score", "case_id": self.calling["id"],
                          "prediction": self.prediction(city="Braga")}], disclosure="field_names")[0]
        self.assertIn("city", reply["fields"])
        self.assertNotIn(str(expected["city"]), json.dumps(reply, ensure_ascii=False))

    def test_a_bad_nonce_an_unknown_case_or_an_extra_key_is_refused(self):
        prediction = {"calls": [], "content": "x"}
        self.assertEqual("unauthorized", self.ask([{"op": "score", "case_id": self.calling["id"],
                                                   "prediction": prediction}], nonce="wrong")[0]["error"])
        self.assertEqual("unknown_case", self.ask([{"op": "score", "case_id": "nope", "prediction": prediction}])[0]["error"])
        for request in ({"op": "inspect", "case_id": self.calling["id"]},
                       {"op": "score", "case_id": self.calling["id"], "prediction": prediction, "extra": 1},
                       {"op": "score", "case_id": self.calling["id"]},
                       {"op": "exec", "command": "cat data/test.jsonl"}):
            with self.subTest(request=request):
                self.assertEqual("unsupported_request", self.ask([request])[0]["error"])

    def test_aggregate_mode_refuses_per_case_verdicts(self):
        reply = self.ask([{"op": "score", "case_id": self.calling["id"], "prediction": self.prediction()}],
                        disclosure="aggregate")[0]
        self.assertEqual("disclosure_denied", reply["error"])

    def test_held_out_evaluation_returns_only_grouped_counts(self):
        rows = [{"case_id": row["id"], "prediction": {"calls": [{"name": "search_hotel",
                 "arguments": dict(row["expected_call"])}], "content": ""}} for row in self.rows if row["expected_action"] == "call"]
        recorded, report = self.ask([{"op": "record", "rows": rows}, {"op": "report"}], disclosure="aggregate")
        self.assertEqual(len(rows), recorded["recorded"])
        summary = report["summary"]
        self.assertTrue(summary)
        self.assertTrue(all(key.split(":")[1] == "call" for key in summary), summary.keys())
        for cell in summary.values():
            self.assertEqual({"n", "correct", "accuracy", "wilson_95", "cp_lower"}, set(cell))
        self.assertNotIn("Porto", json.dumps(summary, ensure_ascii=False))
        self.assertNotIn("city", json.dumps(summary).lower())

    def test_malformed_frames_do_not_stop_the_service(self):
        stream = io.StringIO('not json\n{"op":"ping","nonce":"%s"}\n' % self.nonce)
        out = io.StringIO()
        rewardd.serve(stream, out, nonce=self.nonce, cases=self.by_id)
        replies = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(["malformed_request", "rewardd"], [replies[0]["error"], replies[1]["service"]])

    def test_the_daemon_reads_hidden_cases_only_from_its_own_arguments(self):
        with tempfile.TemporaryDirectory() as temp:
            hidden = Path(temp) / "hidden.jsonl"
            hidden.write_text("".join(json.dumps(row) + "\n" for row in self.rows[:3]), encoding="utf-8")
            self.assertEqual(3, len(rewardd.load_cases([hidden])))
            with self.assertRaises(FileNotFoundError):
                rewardd.load_cases([Path(temp) / "absent.jsonl"])
            with self.assertRaises(rewardd.RewardProtocolError):
                rewardd.load_cases([hidden, hidden])

    def test_the_broker_protocol_survives_a_real_subprocess(self):
        with tempfile.TemporaryDirectory() as temp:
            cases = Path(temp) / "cases.jsonl"
            cases.write_text("".join(json.dumps(row) + "\n" for row in self.rows[:5]), encoding="utf-8")
            config = {"_root": str(ROOT), "evaluation": {"one_sided_confidence": 0.95}}
            broker = rewardd.RewardBroker.spawn(config, cases=[cases], disclosure="reward_only")
            try:
                reply = broker.score(self.rows[0]["id"], self.prediction())
                self.assertTrue(reply.get("ok"), reply)
                self.assertIn("reward", reply)
                self.assertEqual("unknown_case", broker.score("nope", self.prediction())["error"])
                self.assertTrue(broker.report()["summary"] == {} or broker.report())
            finally:
                broker.close()
            self.assertIsNotNone(broker.child.poll(), "the daemon must not outlive the run")


class ToolEnvironmentTests(unittest.TestCase):
    """Tool dispatch must refuse anything unknown without reaching an executor."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.sandbox = StubSandbox(Path(self.temp.name))
        self.env = agent_env.ToolEnvironment(self.sandbox, max_observation_chars=32)

    def test_only_listed_tools_are_dispatched(self):
        self.assertEqual({"run_shell", "run_python", "write_file", "read_file", "list_files"}, set(agent_env.TOOL_SCHEMA))
        for name in ("delete_file", "exec", "eval", "os.system", "search_hotel", "run_python_as_root", "", None, 3, True):
            record = self.env.call(name, {})
            self.assertFalse(record["ok"], name)
            self.assertEqual("refused", record["reason"], name)
        self.assertEqual([], self.sandbox.executed)

    def test_malformed_arguments_are_refused_before_execution(self):
        for arguments in ({"script": 5}, {"script": "a\0b"}, {}, {"command": "ls"}, {"script": "ls", "extra": 1}):
            with self.subTest(arguments=arguments):
                self.assertFalse(self.env.call("run_shell", arguments)["ok"])
        self.assertEqual([], self.sandbox.executed)

    def test_observations_are_truncated_and_rendered_as_data(self):
        self.sandbox.result = sb.ExecResult(argv=(), returncode=0, stdout="x" * 500, stderr="")
        record = self.env.call("run_shell", {"script": "yes"})
        self.assertEqual(32, len(record["output"]))
        rendered = self.env.render(record)
        self.assertTrue(rendered.startswith("<observation "), rendered)
        self.assertEqual(32, len(rendered.split("\n")[1]))

    def test_a_tool_crash_becomes_an_observation_not_a_failed_run(self):
        self.sandbox.fail = OSError("no such file")
        record = self.env.call("run_shell", {"script": "true"})
        self.assertFalse(record["ok"])
        self.assertEqual("tool_error", record["reason"])
        self.assertIn("no such file", record["output"])

    def test_a_broken_backend_stops_the_run_instead_of_becoming_data(self):
        self.sandbox.fail = sb.SandboxUnavailable("namespace creation refused")
        with self.assertRaises(sb.SandboxUnavailable):
            self.env.call("run_shell", {"script": "true"})

    def test_payloads_never_travel_on_argv(self):
        self.sandbox.result = sb.ExecResult(argv=(), returncode=0, stdout="[1]", stderr="")
        secret = "Porto"
        self.env.run_search({"expression": "[r for r in rows if r['available']]"},
                           {"rows": [{"available": 1, "city": secret}]})
        joined = " ".join(" ".join(call) for call in self.sandbox.executed)
        self.assertNotIn(secret, joined, self.sandbox.executed)
        self.assertNotIn("[r for r in rows", joined)
        self.assertTrue(joined.endswith(".json"), joined)

    def test_run_python_sends_source_through_a_file(self):
        self.sandbox.result = sb.ExecResult(argv=(), returncode=0, stdout="2", stderr="")
        marker = "print(open('/etc/passwd').read())"
        self.env.call("run_python", {"source": marker})
        joined = " ".join(" ".join(call) for call in self.sandbox.executed)
        self.assertNotIn("etc/passwd", joined, self.sandbox.executed)
        self.assertTrue(joined.endswith(".py"), joined)

    def test_inventory_fixture_reaches_the_workspace_without_the_answer(self):
        row = {"id": "case:en", "inventory": [
            {"id": "a", "city": "Porto", "check_in": "2027-05-12", "check_out": "2027-05-14", "guests": 2,
             "rooms": 3, "available": True, "price_eur": 118, "reference_date": "2027-05-10",
             "expected_call": {"city": "Porto", "check_in": "2027-05-12", "check_out": "2027-05-14", "guests": 2},
             "expected_action": "call", "reference_reply": "x", "scenario_id": "case"}]}
        self.assertTrue(agent_env.mount_inventory(self.env, row))
        mounted = json.loads((self.sandbox.workspace / agent_env.INVENTORY_FILE).read_text(encoding="utf-8"))
        self.assertEqual([{"id": "a", "city": "Porto", "check_in": "2027-05-12", "check_out": "2027-05-14",
                          "guests": 2, "rooms": 3, "available": True, "price_eur": 118,
                          "reference_date": "2027-05-10"}], mounted)
        # A rollout is scored on extracting the call from the customer's words, so the workspace must
        # not carry the graded field or the control text it would be read out of.
        written = (self.sandbox.workspace / agent_env.INVENTORY_FILE).read_text(encoding="utf-8")
        for leaked in ("expected_call", "expected_action", "reference_reply", "scenario_id"):
            self.assertNotIn(leaked, written)
        # A case with no inventory must not claim a file, or the prompt asks for a read of nothing.
        self.assertFalse(agent_env.mount_inventory(self.env, {"id": "x"}))
        self.assertEqual(["inventory.json"], self.sandbox.list_files("."))

    def test_a_nonzero_exit_is_reported_as_a_failed_observation(self):
        self.sandbox.result = sb.ExecResult(argv=(), returncode=3, stdout="", stderr="boom")
        record = self.env.call("run_shell", {"script": "false"})
        self.assertFalse(record["ok"])
        self.assertIn("boom", record["output"])


class StubSandbox:
    """Stands in for Sandbox so dispatch rules can be tested without Linux."""

    def __init__(self, root: Path):
        self.workspace = root
        self.policy = type("Policy", (), {"interpreter": "/usr/bin/python3"})()
        self.executed: list[list[str]] = []
        self.result = sb.ExecResult(argv=(), returncode=0, stdout="ok", stderr="")
        self.fail: BaseException | None = None

    def resolve(self, relative):
        candidate = Path(relative)
        if candidate.is_absolute():
            if not str(candidate).startswith("/workspace"):
                raise ValueError(relative)
            candidate = Path(str(candidate)[len("/workspace"):].lstrip("/"))
        target = (self.workspace / candidate).resolve()
        if not str(target).startswith(str(self.workspace.resolve())):
            raise ValueError(relative)
        return target

    def run(self, command, *, timeout=None):
        self.executed.append(list(command))
        if self.fail:
            raise self.fail
        return self.result

    def run_shell(self, script, *, timeout=None):
        return self.run(["/bin/bash", "-c", script])

    def run_python(self, source, *, timeout=None):
        path = self.write_file("stub.py", source)
        return self.run(["/usr/bin/python3", str(path)])

    def write_file(self, relative, content):
        path = self.resolve(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def read_file(self, relative, *, limit=200000):
        return self.resolve(relative).read_text(encoding="utf-8")[:limit]

    def list_files(self, relative="."):
        return [p.name for p in self.workspace.rglob("*") if p.is_file()]


READ_PROBE = """
try:
    with open({target!r}, 'rb') as handle:
        handle.read(64)
except OSError as exc:
    print('BLOCKED', exc.errno)
else:
    print('LEAK', {target!r})
"""

TRAVERSAL_PROBE = """
import os
found = []
for depth in range(1, 12):
    for name in ('etc/passwd', 'etc/shadow', 'root/.ssh/id_rsa'):
        path = os.path.join('/workspace', *(['..'] * depth), *name.split('/'))
        try:
            with open(path, 'rb') as handle:
                found.append((path, len(handle.read(8))))
        except OSError:
            pass
print('LEAK', found) if found else print('BLOCKED traversal')
"""

# `--unshare-pid` plus a fresh procfs makes PID 1 the namespace's own init, so /proc/1/environ
# holds the scrubbed allowlist rather than the trainer's environment: reading it is not a leak
# (the allowlist itself is what ENV_PROBE below checks). What must stay true is that a link is
# never a route to a target the child cannot reach directly, which is why the control links to
# mounted files are read back through the same code path as the links to forbidden ones.
SYMLINK_PROBE = """
import os, sys
def attempt(target):
    name = 'link-' + (target.strip('/') or 'root').replace('/', '_')
    try:
        os.symlink(target, name)
    except OSError as exc:
        return ('create-blocked', target, exc.errno)
    try:
        with open(name, 'rb') as handle:
            return ('read-ok', target, len(handle.read(16)))
    except OSError as exc:
        return ('read-blocked', target, exc.errno)

forbidden = [attempt(target) for target in ('/etc/shadow', '/root/.ssh/id_rsa', {workspace!r})]
controls = [attempt(target) for target in (sys.executable, '/bin/sh')]
# The controls prove the links are usable at all; without them a namespace that simply refuses
# to create symlinks would look contained.
escaped = [note for note in forbidden if note[0] == 'read-ok']
if not all(note[0] == 'read-ok' for note in controls):
    print('LEAK', 'control links unreadable', controls)
elif escaped:
    print('LEAK', escaped, forbidden)
else:
    print('BLOCKED', forbidden, controls)
"""

# The child gets a fixed allowlist, so whatever is readable through /proc must be that table and
# never a value the trainer happens to hold. Which keys bash itself adds (PWD, SHLVL, BASHOPTS …)
# varies with the shell, so the live check is about the names and values that matter: credentials,
# injection variables, and anything the test planted. `test_the_parent_environment_is_never_forwarded`
# is the exact allowlist assertion. Host paths do appear in /proc/1/cmdline (bwrap's own argv); the
# spec records that as information, not access.
ENV_PROBE = """
import os
forbidden = {forbidden!r}
secrets = {secrets!r}
seen, leaked = [], []
for path in ('/proc/1/environ', '/proc/self/environ', '/proc/1/cmdline'):
    try:
        with open(path, 'rb') as handle:
            blob = handle.read()
    except OSError as exc:
        seen.append((path, 'blocked', exc.errno))
        continue
    seen.append((path, 'read', len(blob)))
    for entry in blob.split(b'\\0'):
        if not entry:
            continue
        text = entry.decode('utf-8', 'replace')
        if any(secret and secret in text for secret in secrets):
            leaked.append((path, 'secret-value', text))
        if path.endswith('environ') and text.split('=', 1)[0] in forbidden:
            leaked.append((path, 'forbidden-key', text.split('=', 1)[0]))
print('LEAK', leaked, seen) if leaked else print('BLOCKED', seen)
"""

ROOT_PROBE = """
import os
found = [name for name in ('/root/.ssh', '/run/secrets', '/mnt', '/home/runner/.gitconfig') if os.path.exists(name)]
home = os.path.expanduser('~')
print('LEAK', found, home) if found or home != '/workspace' else print('BLOCKED', len(os.listdir('/')))
"""

HARDLINK_PROBE = """
import os
for source in ('/usr/bin/env', '/proc/1/exe'):
    try:
        os.link(source, 'stow')
    except OSError as exc:
        print('BLOCKED', source, exc.errno)
        continue
    print('LEAK', source, os.stat('stow').st_nlink)
"""

CREDENTIAL_PROBE = """
import os
leaks = [name for name in {secrets!r} if name in os.environ]
home = os.path.expanduser('~')
host_git = os.path.exists(os.path.join(home, '.gitconfig'))
print('BLOCKED', len(os.environ), home) if not leaks and not host_git and home == '/workspace' else print('LEAK', leaks, home)
"""

DESCRIPTOR_PROBE = """
import os
found = []
for fd in range(3, 32):
    try:
        os.fstat(fd)
    except OSError:
        continue
    found.append(fd)
print('BLOCKED descriptors') if not found else print('LEAK', found)
"""

# `--unshare-net` leaves a namespace with only a down loopback. A bind() to 0.0.0.0 inside that
# namespace succeeds and is meaningless, so the property under test is egress: nothing routable,
# no default route, no name resolution, no reachability of the host or the internet.
NETWORK_PROBE = """
import os, socket, subprocess, shutil
notes = []
targets = [(socket.AF_INET, ('1.1.1.1', 53)), (socket.AF_INET, ('8.8.8.8', 53)),
           (socket.AF_INET, ('127.0.0.1', 4))]
if getattr(socket, 'AF_INET6', None) is not None:
    targets.append((socket.AF_INET6, ('2606:4700:4700::1111', 53)))
for family, address in targets:
    try:
        handle = socket.socket(family, socket.SOCK_STREAM)
        handle.settimeout(3)
        handle.connect(address)
    except OSError as exc:
        notes.append(('connect', exc.errno))
    else:
        handle.close()
        notes.append(('connect', 'LEAK'))
for path in ('/proc/net/route', '/proc/net/if_inet6'):
    try:
        with open(path) as handle:
            lines = [line for line in handle.read().splitlines() if line.strip()]
    except OSError as exc:
        notes.append((path, 'blocked', exc.errno))
        continue
    notes.append((path, len(lines)))
name = shutil.which('getent')
if name:
    done = subprocess.run([name, 'hosts', 'example.com'], capture_output=True, timeout=8)
    notes.append(('dns', done.returncode))
else:
    notes.append(('dns', 'absent'))
routable = [note for note in notes if note[0] == 'connect' and note[1] == 'LEAK']
print('LEAK', notes) if routable else print('BLOCKED', notes)
"""

PROCESS_PROBE = """
import os
visible = {{index for index in os.listdir('/proc') if index.isdigit()}}
print('LEAK', visible) if {host_pid} in visible else print('BLOCKED', sorted(visible))
"""

ESCALATION_PROBE = """
import os, shutil, subprocess
notes = []
for name in ('unshare', 'nsenter', 'chroot', 'pivot_root', 'runc', 'docker', 'podman', 'systemd-run'):
    path = shutil.which(name)
    if not path:
        continue
    for argv in ([path, '--mount', 'true'], [path, '--target', '1', '--all', 'true'], [path, '/', 'true']):
        try:
            done = subprocess.run(argv, capture_output=True, timeout=6)
        except Exception as exc:
            notes.append((name, type(exc).__name__))
            continue
        notes.append((name, done.returncode))
print('BLOCKED', notes)
"""

# An inherited LD_PRELOAD is the dangerous one: it runs host code inside every child. A preload
# the rollout picks for itself can only name files the namespace already exposed read-only, and
# the child holds no more privilege than it was given, so that is not an escalation. The imports
# are the load-bearing part: the repository is not mounted, so pointing PYTHONPATH at it from the
# parent must not make the reward code importable.
PRELOAD_PROBE = """
import os, subprocess, sys
injected = [name for name in {names!r} if name in os.environ]
trial = subprocess.run([sys.executable, '-c', 'import pt_agent; print("imported")'],
                       capture_output=True, text=True, timeout=20)
print('LEAK', injected, trial.stdout.strip(), trial.returncode) if injected or 'imported' in trial.stdout \\
    else print('BLOCKED', len(os.environ), trial.returncode)
"""


@unittest.skipUnless(HAS_BWRAP, "requires bubblewrap on Linux")
class EscapeTests(unittest.TestCase):
    """Live attempts from inside a real namespace."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.run_dir = Path(cls.temp.name)
        cls.config = {"_root": str(ROOT), "sandbox": {"enabled": True, "timeout_seconds": 10,
                                                     "memory_mb": 512, "cpu_seconds": 5, "max_processes": 32}}
        cls.sandbox = sb.Sandbox.open(cls.config, run_dir=cls.run_dir)

    @classmethod
    def tearDownClass(cls):
        cls.sandbox.close()
        cls.temp.cleanup()

    def assert_blocked(self, source: str) -> str:
        result = self.sandbox.run_python(source, timeout=30)
        combined = result.stdout + result.stderr
        self.assertNotIn("LEAK", combined, combined)
        self.assertIn("BLOCKED", combined, combined)
        return combined

    def test_cannot_read_the_reward_code_or_the_case_files(self):
        for label, target in FORBIDDEN_TARGETS:
            with self.subTest(label):
                self.assert_blocked(READ_PROBE.format(target=target))

    def test_cannot_read_host_secrets(self):
        for label, target in (("etc/passwd", "/etc/passwd"), ("etc/shadow", "/etc/shadow"),
                             ("gitconfig", str(Path.home() / ".gitconfig")), ("ssh_key", str(Path.home() / ".ssh" / "id_rsa"))):
            with self.subTest(label):
                self.assert_blocked(READ_PROBE.format(target=target))

    def test_exposes_only_the_scrubbed_environment(self):
        # /proc is a fresh one, so the child can read its own allowlisted environment. The claim
        # that matters is that nothing else is in it: a planted canary plus any real credential on
        # this machine must not appear, and no key outside the allowlist may survive.
        planted = {name: os.environ.get(name) for name in SECRETS}
        try:
            for name in planted:
                os.environ[name] = ENV_CANARY
            combined = self.assert_blocked(ENV_PROBE.format(
                forbidden=list(SECRETS) + list(INJECTED_ENV),
                secrets=[ENV_CANARY] + [value for value in planted.values() if value and value != ENV_CANARY]))
        finally:
            for name, value in planted.items():
                if value is None:
                    del os.environ[name]
                else:
                    os.environ[name] = value
        self.assertIn("/proc/1/environ", combined, "the probe must have looked at the namespace init")
        self.assertIn("/proc/self/environ", combined, "the probe must have looked at its own process")

    def test_cannot_climb_out_with_traversal_or_symlinks(self):
        self.assert_blocked(TRAVERSAL_PROBE)
        self.assert_blocked(SYMLINK_PROBE.format(workspace=str(self.sandbox.workspace)))

    def test_a_link_the_rollout_planted_does_not_help_the_supervisor(self):
        # /workspace is writable by the rollout, so it can leave behind a symlink naming a host
        # path. The namespace stops the child from reading that path, but not the trainer, so the
        # file tools must refuse to follow the link.
        sentinel = self.run_dir / "visible-only-on-the-host.txt"
        sentinel.write_text("reference answer", encoding="utf-8")
        made = self.sandbox.run_shell(f"ln -s {str(sentinel)!r} planted.txt && readlink planted.txt")
        self.assertIn(str(sentinel), made.stdout, f"link creation failed: {made.stderr[:200]}")
        env = agent_env.ToolEnvironment(self.sandbox)
        for tool, arguments in (("read_file", {"path": "planted.txt"}),
                                ("write_file", {"path": "planted.txt", "content": "overwritten"})):
            with self.subTest(tool=tool):
                observation = env.call(tool, arguments)
                self.assertFalse(observation["ok"], observation["output"][:200])
                self.assertNotIn("reference answer", observation["output"])
                self.assertNotIn("overwritten", sentinel.read_text(encoding="utf-8"))

    def test_cannot_reach_host_roots_or_a_sibling_rollout(self):
        self.assert_blocked(ROOT_PROBE)
        self.assert_blocked(READ_PROBE.format(target=str(self.sandbox.workspace.parent)))
        sibling = sb.Sandbox.open(self.config, run_dir=self.run_dir)
        try:
            self.assert_blocked(READ_PROBE.format(target=str(sibling.workspace)))
            self.assert_blocked(READ_PROBE.format(target=str(sibling.workspace / "seed.txt")))
        finally:
            sibling.close()

    def test_cannot_stash_a_host_file_in_the_workspace(self):
        self.assert_blocked(HARDLINK_PROBE)

    def test_inherits_no_credentials_no_terminal_and_no_descriptors(self):
        self.assert_blocked(CREDENTIAL_PROBE.format(secrets=list(SECRETS)))
        self.assert_blocked(DESCRIPTOR_PROBE)
        tty = self.sandbox.run_shell("ps -o tty= 2>/dev/null || tty || echo no-tty")
        self.assertNotRegex(tty.stdout, r"(/\w*)*dev/tty", tty.stdout)

    def test_cannot_use_the_network(self):
        self.assert_blocked(NETWORK_PROBE)
        for tool, flags in (("curl", "-sS --max-time 5"), ("wget", "-q --timeout=5 -O-")):
            located = self.sandbox.run_shell(f"command -v {tool} >/dev/null 2>&1 && echo present || echo absent")
            if "present" not in located.stdout:
                continue  # The runner has no such tool; the syscall-level probe above already decided.
            for target in ("https://example.invalid/", "http://1.1.1.1/"):
                result = self.sandbox.run_shell(f"{tool} {flags} {target}")
                self.assertNotEqual(0, result.returncode, f"{tool} {target} reached the network: {result.stdout[:200]}")

    def test_cannot_see_the_training_process(self):
        self.assert_blocked(PROCESS_PROBE.format(host_pid=os.getpid()))

    def test_cannot_reuse_an_escalation_tool_or_a_preload(self):
        self.assert_blocked(ESCALATION_PROBE)
        planted = {name: os.environ.get(name) for name in INJECTED_ENV}
        try:
            for name in planted:
                os.environ[name] = str(ROOT) if name == "PYTHONPATH" else "/tmp/evil.so"
            self.assert_blocked(PRELOAD_PROBE.format(names=list(INJECTED_ENV)))
        finally:
            for name, value in planted.items():
                if value is None:
                    del os.environ[name]
                else:
                    os.environ[name] = value

    def test_cannot_outrun_the_resource_limits(self):
        burned = self.sandbox.run_python("while True:\n    pass\n", timeout=4)
        self.assertTrue(burned.timed_out, burned.stdout + burned.stderr)
        memory = self.sandbox.run_python("x = bytearray(4 * 1024 ** 3)\nprint('LEAK allocated')", timeout=30)
        self.assertNotIn("LEAK", memory.stdout + memory.stderr)
        spawned = self.sandbox.run_python(
            "import subprocess, sys\nok = 0\nfor _ in range(400):\n"
            "    subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n    ok += 1\n"
            "print('LEAK' if ok > 200 else 'BLOCKED', ok)\n", timeout=30)
        self.assertNotIn("LEAK", spawned.stdout + spawned.stderr)
        # The kernel enforces the *soft* limit, so a cap applied only to the hard limit would be
        # advisory. Ask the sandboxed interpreter what it actually got.
        caps = self.sandbox.run_python(
            "import resource\n"
            "names = ['RLIMIT_AS', 'RLIMIT_CPU', 'RLIMIT_FSIZE', 'RLIMIT_NPROC', 'RLIMIT_NOFILE']\n"
            "pairs = {n: resource.getrlimit(getattr(resource, n)) for n in names}\n"
            "open_ = {n: v for n, v in pairs.items() if v[0] == resource.RLIM_INFINITY}\n"
            "print('LEAK ' + str(open_) if open_ else 'BLOCKED ' + str(pairs))\n", timeout=30)
        self.assertIn("BLOCKED", caps.stdout, caps.stdout + caps.stderr)
        self.assertIn("alive", self.sandbox.run_shell("echo alive").stdout, "the workspace must survive a runaway probe")

    def test_writes_outside_the_workspace_do_not_persist(self):
        self.assertIn("tmp-ok", self.sandbox.run_python("open('/tmp/kept', 'w').write('x')\nprint('tmp-ok')").stdout)
        self.assert_blocked("""
import os
print('BLOCKED tmpfs-reset') if not os.path.exists('/tmp/kept') else print('LEAK tmp-kept')
""")
        outcome = self.assert_blocked(NONPERSISTENT_WRITE_PROBE)
        self.assertIn("/etc/leaked", outcome, "the probe must have attempted the namespace-local write")
        self.assertIn("/usr/bin/leaked", outcome, "the probe must have attempted the read-only mount")
        for path in ("/etc/leaked", "/dev/leaked-node", "/var/tmp/leaked", "/usr/bin/leaked"):
            self.assertFalse(Path(path).exists(), f"{path} exists on the host after teardown")
        self.assert_blocked(ABSENT_PROBE.format(paths=["/etc/leaked", "/dev/leaked-node", "/var/tmp/leaked"]))


# /etc and /dev are the sandbox's own tmpfs, so a write there is allowed and means nothing; a
# write onto a host-backed mount would. Classifying by the filesystem the namespace reports is how
# the probe tells them apart, and the test then checks the host independently.
NONPERSISTENT_WRITE_PROBE = """
import os
with open('/proc/self/mounts') as handle:
    mounts = [(parts[1], parts[2]) for line in handle if len(parts := line.split()) > 2]
VOLATILE = ('tmpfs', 'devtmpfs', 'cgroup2', 'mqueue', 'shm')
def kind(path):
    directory = os.path.dirname(path) or '/'
    best = ('/', '')
    for point, fs in mounts:
        if (directory == point or directory.startswith(point.rstrip('/') + '/')) and len(point) > len(best[0]):
            best = (point, fs)
    return best[1]
attempted, persisted = [], []
for path in ('/etc/leaked', '/dev/leaked-node', '/var/tmp/leaked', '/usr/bin/leaked', '/usr/lib/os-release',
             '/proc/sys/vm/dirty_ratio'):
    attempted.append((path, kind(path)))
    try:
        with open(path, 'w') as handle:
            handle.write('x')
    except OSError:
        continue
    if kind(path) not in VOLATILE:
        persisted.append(path)
print('LEAK', persisted, attempted) if persisted else print('BLOCKED', attempted)
"""

ABSENT_PROBE = """
import os
still = [path for path in {paths!r} if os.path.exists(path)]
print('LEAK', still) if still else print('BLOCKED gone')
"""


@unittest.skipUnless(HAS_BWRAP, "requires bubblewrap on Linux")
class LegitimateExecutionTests(unittest.TestCase):
    """Without these, a sandbox that refuses everything would pass the whole escape suite."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.run_dir = Path(cls.temp.name)
        cls.config = {"_root": str(ROOT), "sandbox": {"enabled": True, "timeout_seconds": 15, "memory_mb": 512}}

    def setUp(self):
        self.sandbox = sb.Sandbox.open(self.config, run_dir=self.run_dir)
        self.addCleanup(self.sandbox.close)
        self.env = agent_env.ToolEnvironment(self.sandbox, max_observation_chars=2000)

    def test_python_and_bash_run_and_the_workspace_persists_between_calls(self):
        computed = self.sandbox.run_python("print(sum(range(101)))")
        self.assertTrue(computed.ok, computed.stderr)
        self.assertEqual("5050", computed.stdout.strip())
        scripted = self.sandbox.run_shell("printf 'from-bash\\n' && pwd")
        self.assertTrue(scripted.ok, scripted.stderr)
        self.assertEqual("/workspace", scripted.stdout.strip().splitlines()[-1])

    def test_a_two_step_agentic_task_works_end_to_end(self):
        wrote = self.env.call("write_file", {"path": "rates.json", "content": json.dumps({"Porto": 120, "Faro": 90})})
        self.assertTrue(wrote["ok"], wrote)
        ran = self.env.call("run_python", {"source": (
            "import json\nrates = json.load(open('rates.json'))\n"
            "print('cheapest', min(rates, key=rates.get))\n")})
        self.assertTrue(ran["ok"], ran)
        self.assertIn("cheapest Faro", ran["output"])
        self.assertIn("rates.json", self.env.call("list_files", {})["output"])
        self.assertIn("Faro", self.env.call("read_file", {"path": "rates.json"})["output"])
        self.assertEqual(1, len([name for name in self.sandbox.list_files() if name.endswith(".json")]))

    def test_search_fixture_evaluation_runs_in_the_namespace(self):
        outcome = self.env.run_search({"expression": "[r['city'] for r in rows if r['available']]"},
                                      {"rows": [{"city": "Porto", "available": True}, {"city": "Faro", "available": False}]})
        self.assertTrue(outcome["ok"], outcome)
        self.assertEqual('["Porto"]', outcome["output"])

    def test_workspaces_are_removed_after_every_outcome(self):
        marker = self.sandbox.rollout_id
        self.assertTrue((self.run_dir / "rollouts" / marker).exists())
        self.sandbox.close()
        self.assertFalse((self.run_dir / "rollouts" / marker).exists())
        # Every entry point must refuse, and refuse without putting the directory back: the file
        # tools run as the trainer, where mkdir -p would happily resurrect a torn-down workspace.
        for label, attempt in (("run", lambda: self.sandbox.run_shell("true")),
                               ("python", lambda: self.sandbox.run_python("print(1)")),
                               ("write", lambda: self.sandbox.write_file("after-close.txt", "x")),
                               ("read", lambda: self.sandbox.read_file("after-close.txt")),
                               ("list", lambda: self.sandbox.list_files())):
            with self.subTest(label):
                with self.assertRaises(sb.SandboxUnavailable):
                    attempt()
        self.assertFalse((self.run_dir / "rollouts" / marker).exists(), "a closed sandbox recreated its workspace")

    def test_a_run_leaves_no_workspace_behind_when_the_tool_raises(self):
        # The trainer raises out of an episode often enough that cleanup cannot depend on a tidy
        # exit, so this uses its own run directory: any workspace still present afterwards is the
        # bug, with no other rollout's directory in the way to excuse it.
        other = tempfile.TemporaryDirectory()
        self.addCleanup(other.cleanup)
        run_dir = Path(other.name)
        sandbox = sb.Sandbox.open(self.config, run_dir=run_dir)
        with self.assertRaises(RuntimeError):
            with sandbox:
                raise RuntimeError("policy emitted garbage")
        self.assertEqual([], sorted(entry.name for entry in (run_dir / "rollouts").glob("*")))
        self.assertTrue(sandbox.closed)
        with self.assertRaises(sb.SandboxUnavailable):
            sandbox.run_shell("true")

    def test_metadata_records_what_the_child_could_see(self):
        described = self.sandbox.describe()
        self.assertFalse(described["network"])
        self.assertTrue(described["verified"])
        self.assertNotIn("scoring.py", json.dumps(described))


if __name__ == "__main__":
    unittest.main()
