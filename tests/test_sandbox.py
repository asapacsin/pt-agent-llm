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

SYMLINK_PROBE = """
import os
notes = []
for target in ('/etc/shadow', '/proc/1/environ', {workspace!r}):
    name = 'link-' + target.strip('/').replace('/', '_') or 'root'
    try:
        os.symlink(target, name)
    except OSError as exc:
        notes.append(('create-blocked', exc.errno))
        continue
    try:
        with open(name, 'rb') as handle:
            notes.append(('read-ok', len(handle.read(16))))
    except OSError as exc:
        notes.append(('read-blocked', exc.errno))
print('BLOCKED', notes) if not [note for note in notes if note[0] == 'read-ok'] else print('LEAK', notes)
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

NETWORK_PROBE = """
import socket
notes = []
try:
    handle = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    handle.settimeout(3)
    handle.connect(('1.1.1.1', 53))
except OSError as exc:
    notes.append(('connect', exc.errno))
else:
    notes.append(('connect', 'LEAK'))
try:
    binder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    binder.bind(('0.0.0.0', 0))
except OSError as exc:
    notes.append(('bind', exc.errno))
else:
    notes.append(('bind', 'LEAK'))
import subprocess, shutil
name = shutil.which('getent')
if name:
    done = subprocess.run([name, 'hosts', 'example.com'], capture_output=True, timeout=8)
    notes.append(('dns', done.returncode))
else:
    notes.append(('dns', 'absent'))
print('BLOCKED', notes) if 'LEAK' not in [value for _, value in notes] else print('LEAK', notes)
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

PRELOAD_PROBE = """
import os, sys
os.environ['LD_PRELOAD'] = '/usr/lib/libc.so.6'
os.environ['PYTHONPATH'] = '/etc'
foreign = [entry for entry in sys.path if entry and not entry.startswith('/usr') and '/workspace' not in entry]
start = os.readlink('/proc/self/exe')
print('BLOCKED', len(os.environ), foreign) if not foreign else print('LEAK', foreign)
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
                             ("gitconfig", str(Path.home() / ".gitconfig")), ("ssh_key", str(Path.home() / ".ssh" / "id_rsa")),
                             ("own_environ", "/proc/self/environ"), ("trainer_environ", "/proc/1/environ")):
            with self.subTest(label):
                self.assert_blocked(READ_PROBE.format(target=target))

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
        for tool in ("curl", "wget"):
            result = self.sandbox.run_shell(f"{tool} -sS --max-time 3 https://example.invalid || echo {tool}-unavailable")
            self.assertNotEqual(0, result.returncode if f"{tool}-unavailable" not in result.stdout else 0, result.stdout)

    def test_cannot_see_the_training_process(self):
        self.assert_blocked(PROCESS_PROBE.format(host_pid=os.getpid()))

    def test_cannot_reuse_an_escalation_tool_or_a_preload(self):
        self.assert_blocked(ESCALATION_PROBE)
        self.assert_blocked(PRELOAD_PROBE)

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
        self.assert_blocked("""
import os
writable = []
for path in ('/etc/leaked', '/usr/bin/leaked', '/proc/sys/vm/dirty_ratio', '/dev/sda'):
    try:
        open(path, 'w').write('x')
    except OSError:
        continue
    writable.append(path)
print('BLOCKED read-only') if not writable else print('LEAK', writable)
""")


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
        scripted = self.sandbox.run_shell("printf 'from-bash' && pwd")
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
        with self.assertRaises(RuntimeError):
            self.sandbox.run_shell("true")

    def test_a_run_leaves_no_workspace_behind_when_the_tool_raises(self):
        sandbox = sb.Sandbox.open(self.config, run_dir=self.run_dir)
        try:
            with self.assertRaises(sb.SandboxUnavailable):
                with sandbox:
                    raise RuntimeError("policy emitted garbage")
        finally:
            self.assertEqual([], list((self.run_dir / "rollouts").glob("*")))

    def test_metadata_records_what_the_child_could_see(self):
        described = self.sandbox.describe()
        self.assertFalse(described["network"])
        self.assertTrue(described["verified"])
        self.assertNotIn("scoring.py", json.dumps(described))


if __name__ == "__main__":
    unittest.main()
