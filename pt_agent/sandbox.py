"""OS-level isolation for agent tool calls during rollouts.

Design and threat model: docs/specs/sandboxed-rollout-execution.md

Only Bubblewrap is supported. `Sandbox.open` returns a verified sandbox or raises; there
is intentionally no code path here that executes a tool call unsandboxed.
"""

from __future__ import annotations

import contextlib
import os
import posixpath
import shutil
import signal
import subprocess
import sys
import time
import uuid
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

CHILD_WORKSPACE = "/workspace"
WORKSPACE_PREFIX = "rollout-"

# Never inherited by the child. `LD_`/`PYTHON*` would redirect execution into host code and
# the rest name the credential stores this host actually keeps.
ENV_BLOCKED_PREFIXES = ("LD_", "DYLD_", "PYTHON", "BASH_FUNC", "ENV", "GIT_", "SSH_", "AWS_", "HF_", "GH_", "XDG_", "DOTNET_", "AZURE_", "GOOGLE_")
ENV_BLOCKED_SUBSTRINGS = ("TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH", "KEY", "PASSWD", "DISPLAY", "SESSION")
BWRAP_ENV_KEYS = ("PATH",)
BASE_CHILD_ENV = {
    "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME": CHILD_WORKSPACE,
    "TMPDIR": "/tmp",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONNOUSERSITE": "1",
    "PYTHONUNBUFFERED": "1",
}
# What an interpreter and bash need on a glibc system. Sources are resolved before binding,
# so a distro that symlinks /bin into /usr/bin still yields a usable child.
STANDARD_RUNTIME_DIRS = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/lib32")
NETWORK_PROBE = "exec 3<>/dev/tcp/1.1.1.1/53 && echo probe-connected || echo probe-status=$?"


class SandboxUnavailable(RuntimeError):
    """Raised when no isolation backend can be constructed. Always fatal for a run."""


@dataclass(frozen=True)
class Limits:
    timeout_seconds: float = 30.0
    memory_mb: int = 1024
    cpu_seconds: int = 20
    file_size_mb: int = 64
    max_processes: int = 128
    max_open_files: int = 512

    @classmethod
    def from_config(cls, sandbox: dict[str, Any]) -> "Limits":
        return cls(
            timeout_seconds=float(sandbox.get("timeout_seconds", 30)),
            memory_mb=int(sandbox.get("memory_mb", 1024)),
            cpu_seconds=int(sandbox.get("cpu_seconds", 20)),
            file_size_mb=int(sandbox.get("file_size_mb", 64)),
            max_processes=int(sandbox.get("max_processes", 128)),
            max_open_files=int(sandbox.get("max_open_files", 512)),
        )

    def shell(self) -> str:
        """Soft *and* hard `ulimit` settings for the first process inside the namespace.

        Both are set because the kernel enforces the soft limit: `ulimit -H` alone can leave an
        unlimited soft limit in place, which would make the memory and process caps advisory.
        With the two equal, a descendant may lower but never raise them again, since only root
        may raise a hard limit. Applied here rather than through `preexec_fn`, which is unsafe
        to use while the trainer has live threads. `&&` means a refused cap aborts the tool call
        instead of silently running unbounded.
        """
        return " && ".join((
            "ulimit -v %d" % max(16384, self.memory_mb * 1024),
            "ulimit -t %d" % max(1, self.cpu_seconds),
            "ulimit -f %d" % max(1, self.file_size_mb * 1024),
            "ulimit -u %d" % max(4, self.max_processes),
            "ulimit -n %d" % max(16, self.max_open_files),
        )) + '; exec "$@"'


@dataclass(frozen=True)
class SandboxPolicy:
    """Everything the sandbox exposes to the child, fixed before the first rollout."""

    workspace: Path
    run_dir: Path
    bwrap: str | None = None
    interpreter: str = sys.executable
    bash: str = "/bin/bash"
    read_only_mounts: tuple[str, ...] = ()
    mount_links: tuple[tuple[str, str], ...] = ()
    etc_files: tuple[str, ...] = ()
    network: bool = False
    limits: Limits = field(default_factory=Limits)
    forbidden: tuple[Path, ...] = ()

    @classmethod
    def detect(cls, config: dict[str, Any], *, run_dir: Path, workspace: Path) -> "SandboxPolicy":
        sandbox = config.get("sandbox") or {}
        backend = str(sandbox.get("backend", "bwrap"))
        if backend != "bwrap":
            raise SandboxUnavailable(f"unsupported sandbox backend {backend!r}; only 'bwrap' is implemented")
        bwrap = shutil.which(str(sandbox.get("bwrap_path") or "bwrap"))
        if not bwrap:
            raise SandboxUnavailable(
                "bubblewrap (bwrap) is not available; the rollout sandbox has no unsandboxed fallback, "
                "so agent tool calls cannot execute on this host"
            )
        if os.name != "posix" or not sys.platform.startswith("linux"):
            raise SandboxUnavailable(f"bwrap found but {sys.platform} has no Linux user namespaces")
        repo_root = Path(config.get("_root", Path.cwd())).resolve()
        extra_mounts = _configured_paths(sandbox.get("runtime_mounts") or ())
        etc_files = _configured_paths(sandbox.get("etc_files") or ())
        mounts, links, interpreter, shell = runtime_mounts(extra_mounts)
        return cls(
            workspace=workspace,
            run_dir=Path(run_dir),
            bwrap=bwrap,
            interpreter=interpreter,
            bash=shell,
            read_only_mounts=mounts,
            mount_links=links,
            etc_files=etc_files,
            network=bool(sandbox.get("network", False)),
            limits=Limits.from_config(sandbox),
            forbidden=(repo_root, Path(run_dir).resolve().parent),
        )

    def validate(self) -> None:
        """Reject sources that would silently widen the child's view of the host."""
        for candidate in (self.workspace, *self.workspace.parents):
            if candidate.is_symlink():
                raise SandboxUnavailable(f"workspace path contains a symlink: {candidate}")
        home = Path.home().resolve()
        venv = Path(sys.prefix).resolve()
        active_venv = venv != Path(sys.base_prefix).resolve()
        repo = self.forbidden[0] if self.forbidden else None
        for mount in (*self.read_only_mounts, *self.etc_files):
            source = Path(mount)
            if not source.exists():
                continue
            real = source.resolve()
            if mount in self.etc_files and not real.is_file():
                raise SandboxUnavailable(f"expected a regular file for an /etc mount: {mount}")
            # The setup script creates an editable environment inside the checkout. Allow its
            # files, while keeping ancestors and the run directory outside the child.
            venv_mount = active_venv and mount not in self.etc_files and _within(real, venv)
            contained_home_venv = venv_mount and venv != home and _within(venv, home)
            if _overlaps(real, home) and not contained_home_venv:
                raise SandboxUnavailable(f"refusing to expose {mount}, which overlaps the home directory")
            for blocked in self.forbidden:
                contained_repo_venv = blocked == repo and venv_mount and venv != repo and _within(venv, blocked)
                if _overlaps(real, blocked) and not contained_repo_venv:
                    raise SandboxUnavailable(f"refusing to expose {mount} (resolves to {real}), which overlaps {blocked}")
        if not any(_within(Path(self.interpreter), Path(m)) for m in self.read_only_mounts):
            raise SandboxUnavailable(f"interpreter {self.interpreter} is not covered by any read-only mount")


def _configured_paths(entries: Sequence[str]) -> tuple[str, ...]:
    paths = tuple(Path(entry).absolute() for entry in entries)
    for path in paths:
        if any(part.is_symlink() for part in (path, *path.parents)):
            raise SandboxUnavailable(f"configured mount contains a symlink: {path}")
    return tuple(str(path) for path in paths)


def _overlaps(first: Path, second: Path) -> bool:
    return _within(first, second) or _within(second, first)


def _within(candidate: Path, parent: Path) -> bool:
    try:
        candidate.relative_to(parent)
    except ValueError:
        return False
    return True


def runtime_mounts(extra: Sequence[str] = ()) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...], str, str]:
    """Read-only paths needed to run Python and bash, without exposing the host tree.

    Returns the bind sources, the root-level symlinks that must be recreated for them
    (a distro that ships `/bin -> /usr/bin` needs `/bin` to exist in the child, or every
    `#!/bin/sh` shebang breaks), the interpreter and the shell.
    """
    prefix = Path(sys.base_prefix).resolve()
    executable = Path(sys.executable).resolve() if sys.executable else Path("/usr/bin/python3")
    shell = Path(shutil.which("bash") or "/usr/bin/bash").resolve()
    mounts: list[str] = []
    links: list[tuple[str, str]] = []
    for candidate in (*STANDARD_RUNTIME_DIRS, *extra, prefix, Path(sys.prefix), executable.parent, shell.parent):
        path = Path(str(candidate))
        if not path.exists():
            continue
        real = path.resolve()
        if real.is_dir():
            mounts.append(str(real))
            if real != path and path.parent == Path("/") and not real.name.startswith("."):
                links.append((str(real), str(path)))
        elif real.is_file():
            mounts.append(str(real))
    for path in (executable, shell):
        if path.is_file():
            mounts.append(str(path))
    # Parent directories must be bound before their children, or the child finds an empty
    # mount point where it expects /usr/local.
    ordered = sorted(dict.fromkeys(mounts), key=lambda p: (p.count("/"), p))
    deduped_links = tuple(dict.fromkeys(links))
    return tuple(ordered), deduped_links, str(executable), str(shell)


def child_env(policy: SandboxPolicy) -> dict[str, str]:
    """The child's complete environment. The parent's is never merged in."""
    env = dict(BASE_CHILD_ENV)
    # posixpath, not pathlib: these are paths inside the namespace, on every host platform.
    env["PATH"] = f"{posixpath.dirname(policy.interpreter)}:{env['PATH']}"
    return env


def blocked_env_keys(environ: dict[str, str] | None = None) -> set[str]:
    """Names that must never reach the child, for audit and for tests."""
    source = os.environ if environ is None else environ
    return {
        key for key in source
        if key.upper().startswith(ENV_BLOCKED_PREFIXES)
        or any(token in key.upper() for token in ENV_BLOCKED_SUBSTRINGS)
    }


@dataclass(frozen=True)
class ExecResult:
    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration: float = 0.0

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


def build_argv(policy: SandboxPolicy, command: Sequence[str]) -> list[str]:
    """The bwrap invocation for `command`. Pure, so it can be asserted without Linux."""
    if policy.bwrap is None:
        raise SandboxUnavailable("no isolation backend selected")
    argv: list[str] = [
        policy.bwrap,
        "--die-with-parent",
        "--new-session",
        "--unshare-all",  # includes mount, pid, net, ipc, uts and cgroup
        "--clearenv",
        "--hostname", "agent",
        "--tmpfs", "/tmp",
        "--dev", "/dev",
        "--proc", "/proc",
        "--tmpfs", "/etc",
    ]
    if policy.network:
        # Reopening the network has to be explicit; --unshare-all already excluded it.
        argv.append("--share-net")
    for key, value in child_env(policy).items():
        argv += ["--setenv", key, value]
    for mount in policy.read_only_mounts:
        source = Path(mount).resolve()
        argv += ["--ro-bind-try", str(source), str(source)]
    for target, link in policy.mount_links:
        argv += ["--symlink", target, link]
    for name in policy.etc_files:
        source = Path(name).resolve()
        argv += ["--ro-bind-try", str(source), f"/etc/{Path(name).name}"]
    argv += [
        "--bind", str(policy.workspace.resolve()), CHILD_WORKSPACE,
        "--chdir", CHILD_WORKSPACE,
        "--",
        policy.bash, "--noprofile", "--norc", "-c", policy.limits.shell(), "bash",
        *command,
    ]
    return argv


@dataclass
class Sandbox:
    """One rollout's isolated execution environment.

    Use `Sandbox.open` and a context manager: `open` proves the namespace is real before
    returning, and `__exit__` guarantees the workspace is removed on every outcome.
    """

    policy: SandboxPolicy
    rollout_id: str
    verified: bool = False
    runs: int = 0
    _closed: bool = False
    _finalizer: Any = None

    @classmethod
    def open(cls, config: dict[str, Any], *, run_dir: Path, rollout_id: str | None = None,
            self_check: bool = True) -> "Sandbox":
        if rollout_id is None:
            rollout_id = f"{WORKSPACE_PREFIX}{uuid.uuid4().hex[:12]}"
        if not isinstance(rollout_id, str) or not rollout_id.startswith(WORKSPACE_PREFIX) or Path(rollout_id).name != rollout_id:
            raise ValueError(f"rollout id must be a plain directory name starting with {WORKSPACE_PREFIX!r}")
        rollouts = Path(run_dir) / "rollouts"
        rollouts.mkdir(parents=True, mode=0o700, exist_ok=True)
        workspace = rollouts / rollout_id
        if workspace.is_symlink():
            raise SandboxUnavailable(f"refusing to reuse a symlinked rollout directory: {workspace}")
        workspace.mkdir(mode=0o700, exist_ok=False)
        try:
            policy = SandboxPolicy.detect(config, run_dir=Path(run_dir), workspace=workspace)
            policy.validate()
            sandbox = cls(policy=policy, rollout_id=rollout_id)
            if self_check:
                sandbox.self_test()
            sandbox.verified = True
            sandbox._finalizer = weakref.finalize(sandbox, _teardown, workspace)
            return sandbox
        except BaseException:
            _teardown(workspace)
            raise

    @property
    def workspace(self) -> Path:
        return self.policy.workspace

    @property
    def closed(self) -> bool:
        return self._closed

    def self_test(self) -> None:
        """Prove the namespace before any rollout is scored, rather than trusting the flags."""
        if not self.policy.read_only_mounts:
            raise SandboxUnavailable("no runtime paths resolved; the child could not run Python")
        result = self.run_shell(NETWORK_PROBE, timeout=20.0)
        if result.timed_out or "probe-" not in result.stdout:
            raise SandboxUnavailable(f"sandbox self-check did not complete: {result.stderr[:400]}")
        if "probe-connected" in result.stdout:
            raise SandboxUnavailable("sandbox self-check reached the network; --unshare-net is not in effect")
        writable = self.run_shell("touch .write-check && rm .write-check && echo ok")
        if "ok" not in writable.stdout:
            raise SandboxUnavailable(f"workspace is not writable inside the sandbox: {writable.stderr[:400]}")
        hidden = self.run_python(
            "import os\nprint('clear' if not os.path.isdir(%r) else 'exposed')" % str(self.policy.forbidden[0])
        )
        if "clear" not in hidden.stdout:
            raise SandboxUnavailable("the repository is reachable from inside the sandbox; refusing to train")
        interpreter = self.run_python("import sys\nprint(sys.prefix)")
        if not interpreter.ok:
            raise SandboxUnavailable(f"the sandboxed interpreter is broken: {interpreter.stderr[:400]}")

    def run(self, command: Sequence[str], *, timeout: float | None = None) -> ExecResult:
        """Execute `command` as argv. Nothing is ever handed to a host shell."""
        if self._closed:
            # SandboxUnavailable, not RuntimeError: ToolEnvironment turns an ordinary tool error into
            # an observation for the policy, and a rollout that keeps asking for work after its
            # workspace was torn down must end the run instead.
            raise SandboxUnavailable("sandbox is closed; this rollout has been torn down")
        if not command or not all(isinstance(part, str) for part in command):
            raise ValueError("command must be a non-empty argv of strings")
        if any("\0" in part for part in command):
            raise ValueError("command must not contain NUL")
        self.runs += 1
        return self._execute(build_argv(self.policy, command),
                             timeout=timeout if timeout is not None else self.policy.limits.timeout_seconds)

    def run_shell(self, script: str, *, timeout: float | None = None) -> ExecResult:
        if len(script) > 100_000:
            raise ValueError("shell script too long")
        return self.run([self.policy.bash, "--noprofile", "--norc", "-c", script], timeout=timeout)

    def run_python(self, source: str, *, timeout: float | None = None) -> ExecResult:
        """Run `source` with the sandboxed interpreter, inside the rollout's workspace."""
        if len(source) > 200_000:
            raise ValueError("python source too long")
        name = f"_exec_{uuid.uuid4().hex[:8]}.py"
        path = self.write_file(name, source)
        try:
            return self.run([self.policy.interpreter, f"{CHILD_WORKSPACE}/{name}"], timeout=timeout)
        finally:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)

    def _execute(self, argv: Sequence[str], *, timeout: float) -> ExecResult:
        started = time.monotonic()
        # close_fds defaults to True and is load-bearing: it is what keeps the reward
        # daemon's pipes, the model's files and checkpoint fds unreachable from the child.
        child = subprocess.Popen(
            list(argv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env={key: os.environ.get(key, "") for key in BWRAP_ENV_KEYS},
            start_new_session=True,
        )
        timed_out = False
        try:
            stdout, stderr = child.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            with contextlib.suppress(ProcessLookupError):
                os.killpg(os.getpgid(child.pid), signal.SIGKILL)
            stdout, stderr = child.communicate()
        return ExecResult(
            argv=tuple(argv),
            returncode=child.returncode if child.returncode is not None else -signal.SIGKILL,
            stdout=stdout or "",
            stderr=stderr or "",
            timed_out=timed_out,
            duration=time.monotonic() - started,
        )

    def write_file(self, relative: str, content: str) -> Path:
        path = self.resolve(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def read_file(self, relative: str, *, limit: int = 200_000) -> str:
        return self.resolve(relative).read_text(encoding="utf-8", errors="replace")[:limit]

    def list_files(self, relative: str = ".") -> list[str]:
        root = self.resolve(relative)
        base = self.workspace.resolve()
        return sorted(str(p.relative_to(base)) for p in root.rglob("*") if p.is_file())

    def resolve(self, relative: str) -> Path:
        """Map a child-visible path onto the host workspace, refusing anything outside it.

        This is containment of the supervisor, not of the child: the child cannot reach
        outside regardless, because nothing else is mounted. Here it stops an
        attacker-chosen path from making the trainer itself open a file in the repo.
        """
        if self._closed:
            # These tools run as the trainer, outside the namespace. After teardown the directory
            # is gone, so a stray call would mkdir it back and leave a workspace behind forever.
            raise SandboxUnavailable("sandbox is closed; its workspace must not be recreated")
        candidate = str(relative).replace("\\", "/")
        if candidate == CHILD_WORKSPACE:
            candidate = ""
        elif candidate.startswith(CHILD_WORKSPACE + "/"):
            candidate = candidate[len(CHILD_WORKSPACE) + 1:]
        elif candidate.startswith("/") or len(candidate) > 1 and candidate[1] == ":":
            raise ValueError(f"path is outside the rollout workspace: {relative}")
        base = self.workspace.resolve()
        target = (base / candidate).resolve()
        if not _within(target, base):
            raise ValueError(f"path escapes the rollout workspace: {relative}")
        # A symlink the rollout created inside /workspace names a path on the *host*, where the
        # mount namespace does not apply, so resolving it as the trainer would read or overwrite
        # files the sandbox was built to hide. No component of the path may be a link.
        step = base
        for part in target.relative_to(base).parts:
            step = step / part
            if step.is_symlink():
                raise ValueError(f"workspace path passes through a symlink: {relative}")
        return target

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._finalizer is not None:
            self._finalizer.detach()
        _teardown(self.workspace)

    def __enter__(self) -> "Sandbox":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def describe(self) -> dict[str, Any]:
        """Run-metadata record of what the child was allowed to see."""
        return {
            "backend": "bwrap",
            "rollout_id": self.rollout_id,
            "network": self.policy.network,
            "read_only_mounts": list(self.policy.read_only_mounts),
            "workspace_mounted": CHILD_WORKSPACE,
            "limits": dict(self.policy.limits.__dict__),
            "verified": self.verified,
            "tool_calls": self.runs,
        }


def _teardown(workspace: Path) -> None:
    """Remove a rollout workspace and prove it is gone."""
    workspace = Path(workspace)
    if not workspace.exists():
        return
    if workspace.is_symlink() or not workspace.name.startswith(WORKSPACE_PREFIX) or workspace.parent.name != "rollouts":
        raise RuntimeError(f"refusing to remove {workspace}: not a rollout workspace directory")
    shutil.rmtree(workspace)
    if workspace.exists():
        raise RuntimeError(f"rollout workspace survived cleanup: {workspace}")


def sweep_stale(run_dir: Path, *, max_age_seconds: float = 0.0) -> list[str]:
    """Remove workspaces left behind by a run killed before it could clean up.

    Only `rollout-*` directories directly under `<run_dir>/rollouts` are eligible, so a
    mistyped `output_dir` cannot turn cleanup into a recursive delete of real data.
    """
    rollouts = Path(run_dir) / "rollouts"
    if not rollouts.is_dir():
        return []
    removed = []
    now = time.time()
    for entry in sorted(rollouts.iterdir()):
        if not entry.is_dir() or entry.is_symlink() or not entry.name.startswith(WORKSPACE_PREFIX):
            continue
        if max_age_seconds and now - entry.stat().st_mtime < max_age_seconds:
            continue
        _teardown(entry)
        removed.append(entry.name)
    return removed


def availability(config: dict[str, Any]) -> dict[str, Any]:
    """Report what a sandbox would get on this host, without creating anything."""
    sandbox = config.get("sandbox") or {}
    bwrap = shutil.which(str(sandbox.get("bwrap_path") or "bwrap"))
    mounts, links, _, _ = runtime_mounts(tuple(sandbox.get("runtime_mounts") or ()))
    return {
        "requested": bool(sandbox.get("enabled", False)),
        "backend": sandbox.get("backend", "bwrap"),
        "bwrap_path": bwrap,
        "platform_supported": os.name == "posix" and sys.platform.startswith("linux"),
        "runtime_mounts": list(mounts),
        "runtime_links": [f"{link} -> {target}" for target, link in links],
        "blocked_env_keys": sorted(blocked_env_keys()),
    }
