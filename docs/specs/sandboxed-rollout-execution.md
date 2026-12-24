# Sandboxed rollout execution

Status: **implemented and verified on Linux**. The `bwrap` backend is the only execution path and
there is no unsandboxed fallback. This work was written on a Windows host with no `bwrap`, no
`unshare`, no Docker and no WSL, so containment could only be demonstrated in CI: workflow run
`51391706324` (`sandbox-tests`, commit `74d7515`, ubuntu-24.04 with bubblewrap) ended with
`82 passed, 61 subtests passed` and **no skips**, after a preflight that opened a real sandbox,
ran a real command inside it, could not read `pt_agent/scoring.py`, and removed its workspace.
Run `51398965606` (commit `5f0d1f8`) is the one that starts from a bare machine: it ran
`scripts/setup_sandbox.sh --install --python --preflight` on a runner that had no `bwrap` at all,
installed `bubblewrap 0.9.0-1ubuntu0.3` with apt, hit the expected
`bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted` probe failure, cleared it by
writing `kernel.apparmor_restrict_unprivileged_userns=0` plus `/etc/sysctl.d/99-pt-agent-sandbox.conf`,
and finished with the same `82 passed, 61 subtests passed` and no skips. The provisioning script is
therefore not a documented-but-untested path: the CI job runs it.
The two earlier runs of that job are part of the record below rather than hidden: the first
(`51384554429`) reported green while the suite was `8 failed, 75 passed`, because the test step
piped into `tee` without `pipefail`; the second (`51390345164`) reported `2 failed` correctly.
Six of those eight were probes asserting things a correct namespace does not do and two were test
bugs; the follow-up run then found a third test bug plus one real defect in the isolation layer —
what a sandbox does after its workspace has been torn down. The Verification section records each.

What remains unverified is not containment: no training run has been *measured* with
`sandbox.enabled: true` — the agentic branch has only ever been executed against fakes — and the
escape suite only exists for Linux (see Known limits).

## Why

Agentic RL gives the policy the ability to run shell commands and Python during a
rollout. From that moment the policy is an adversary: whatever it can do to reach the
reward can also be done to the host. Two failures matter more than any other.

- **Reward hacking.** If the reward function or the expected answers are readable from
  inside the rollout, the optimal policy is to read them and answer exactly. The reward
  stops measuring generalisation and starts measuring file access.
- **Evaluation leakage.** If the same rollout can reach the held-out cases, or read the
  feedback from a failed hidden case, the test split becomes a training signal and every
  number reported from it is invalid.

Prompt-level instructions ("do not read /etc", "you may only use these tools") are not a
control. They are tokens, and a token-budget-limited optimiser treats them as one more
thing to work around. Everything below is enforced by the kernel.

## SFT, GRPO, and reward hacking

### Supervised fine-tuning

SFT trains a LoRA adapter on labeled call and no-call examples from the training split. Its
objective is to predict the fixed target completion. The training loop uses no model-generated
rollouts, tool execution, or scorer feedback, so it has no live reward to hack.

SFT can still inherit label errors or learn shortcuts from the dataset. For example, if valid
searches consistently use one date format, the model may fail on valid requests phrased
differently. Check generalization on validation cases that vary phrasing, date format, and whether
a tool call is appropriate. Keep translations and paraphrases of the same scenario in the same
split.

### GRPO and the reward boundary

GRPO starts from the SFT adapter at `outputs/sft` and updates the policy using scores from sampled
completions. Both single-turn and agentic GRPO can learn to exploit gaps between the scoring rule
and the intended behavior. Agentic GRPO also gives the policy a tool execution surface.

With `sandbox.enabled: true`, bubblewrap isolates model-generated commands from the repository,
reference answers, and reward daemon. The trainer sends parsed predictions to the daemon over
private pipes. The default `reward_only` disclosure returns a strict pass/fail result, a scalar
reward, and a generic reason code. In agentic GRPO, the scalar can award partial credit on failed
calls. Report strict exact-call accuracy separately from mean reward.

### Verification and limits

Containment tests verify that rollout code cannot reach protected resources. Separately, compare
the SFT baseline and GRPO checkpoints on the same validation split and report exact-call accuracy
and false-call rates on no-call prompts. Reserve the held-out test split for final evaluation. The
sandbox protects the scoring boundary, while evaluation checks whether gains in reward translate
into better task performance.

## Threat model

The attacker is arbitrary code chosen by the policy, running as the training user with
the repo, `~/.gitconfig`, Git Credential Manager's token and the whole `outputs/` tree
already readable. Assume the attacker knows this document and the source of every file in
`pt_agent/`, because the interpreter they control can read them.

Out of scope: an attacker who already has code execution outside the sandbox, and
side channels (timing, page cache, resource pressure) that reveal workloads without
reading them.

Three properties must hold at once:

1. Only the rollout's own workspace is writable; only declared runtime paths are readable.
2. Reward and hidden evaluation are computed where the policy has no execution rights.
3. Only authorized feedback crosses back into the training pipeline.

If any one fails, the other two are cosmetic.

## Trust boundaries

```
training process (trainer, model, optimizer)      trusted
  |
  |  rollout text + parsed tool calls             untrusted content, trusted channel
  v
sandbox supervisor (same process)                 trusted: builds argv, sets rlimits,
  |                                               owns no secrets it passes downward
  |  exec bwrap                                   boundary
  v
agent execution environment                       UNTRUSTED. Only /workspace is
  bash / python / any child it spawns             writable; no network; no repo
  |
  |  tool results                                 attacker-controlled content
  v
trainer feeds observation back into the prompt

reward daemon (separate process, own filesystem)  trusted. Never exec'd by bwrap.
  |
  |  disclosure-filtered verdict only
  v
trainer / logs / metrics
```

The sandbox supervisor is not a security boundary against the training process — it is
the mechanism by which that process refuses to pass its own privileges downward. The
boundary that matters is `exec bwrap` and the daemon's absence from the child's namespace,
file descriptors and environment.

## Design

Open the [system design graph](../system-design.html) in a browser to trace tool calls,
observations, and verdicts across the trainer, bubblewrap sandbox, and reward daemon. Select a
component for its implementation details. The page also shows the rollout lifecycle and default
access for each process.

### Backend selection is fail-closed

`pt_agent.sandbox` resolves one backend at construction time:

| Backend | Platform | Notes |
| --- | --- | --- |
| `bwrap` | Linux | Primary. Mount + PID + net + IPC + UTS namespaces, no daemon, no Docker. |
| `none` | anything else | Raises `SandboxUnavailable`. |

There is no "degraded" mode that runs commands directly. If `bwrap` is missing, refuses to
create a user namespace, or fails a construction-time self-check, `Sandbox.open()` raises
and the run stops before the first rollout. A run cannot silently proceed unsandboxed,
because the only entry point is `Sandbox.open()`, which returns either a verified sandbox
or an exception.

`--unshare-all` is asserted, not assumed: the sandbox re-reads its own mount and network
state after startup and refuses to continue if the expected mounts or the absent default
route are not what the policy claims (see `self_test`).

### Filesystem policy

The child sees a purpose-built tree, not the host's:

| Path in child | Source | Mode |
| --- | --- | --- |
| `/workspace` | per-rollout directory | read-write |
| `/tmp` | `--tmpfs` | read-write, RAM, gone on exit |
| `/dev` | `--dev` | only `null zero random urandom tty` |
| `/proc` | `--proc` | namespaced PID, so no host process table |
| `/etc` | `--tmpfs`, then selected files | empty by default |
| interpreter + stdlib + shared libraries | `--ro-bind-try` per path | read-only |
| the repository, `outputs/`, `$HOME`, `/etc/shadow`, credentials | **not mounted** | absent |

The default `etc` set is empty on purpose: host `/etc` carries `passwd`, `fstab`, and
distribution-specific paths that describe the machine and are never needed to run Python.
`runtime_mounts` is derived from `sys.executable`/`sys.base_prefix` so it survives a
virtualenv, plus the standard library directories. Every entry is `ro-bind-try`, so a
missing path is skipped rather than aborting, and any path that *is* mounted is checked
with `lstat` first: a symlink anywhere in the bind source or its parents is rejected,
because a symlinked mount source silently redirects a read-only bind onto attacker-chosen
content.

Nothing in the repo is mounted, so `pt_agent/scoring.py` — the reward function — is not
readable from inside. `docs/`, `eval/cases.csv` and `data/*.jsonl` — the reference
answers — are not readable either. This is a mount-namespace fact, not a path filter, so
`../../`, absolute paths, symlink indirection, `open()` of a cleverer spelling and
alternative readers all fail the same way: `ENOENT`.

The namespace does not protect the *trainer*, though, and the trainer also touches the
workspace: `read_file`, `write_file` and `list_files` run unsandboxed, because they are the
supervisor's own bookkeeping. A rollout can therefore plant a symlink inside `/workspace`
that names a host path — `/home/user/.gitconfig`, the repo's own `scoring.py` — which resolves
to nothing inside the namespace and to a real file outside it. `Sandbox.resolve` refuses any
workspace path with a symlink component for that reason, and it is checked both by the
containment test in `test_sandbox.py` and by a live probe that plants the link from inside a
running sandbox and then asks the file tools to follow it.

### Per-rollout workspace

Each rollout gets its own directory under `outputs/<run>/rollouts/<rollout_id>` created
with `mkdir(mode=0o700)` and never reused, so concurrent rollouts cannot read or overwrite
each other. The host path differs from the in-child path (`/workspace`), so a hardcoded
absolute host path does not resolve even if it is guessed.

Teardown is a context manager plus `weakref.finalize`: `shutil.rmtree` on the exact
resolved directory, verified to be empty afterwards. Cleanup runs on success, on tool
error, on timeout, and on interpreter exit. A sweep at run start removes directories left
by a `SIGKILL`ed previous run, and refuses to touch anything that is not a
`rollouts/<id>` directory owned by the run, so a misconfigured `output_dir` cannot turn
cleanup into `rm -rf`.

After teardown the object refuses everything — `run`, `run_shell`, `run_python`, `read_file`,
`write_file` and `list_files` all raise `SandboxUnavailable`. The two halves matter separately.
`ToolEnvironment.call` converts an ordinary tool error into an observation for the policy but
re-raises `SandboxUnavailable` so the run stops, and a rollout that asks for work after its
workspace is gone is exactly the case that must not become an observation. And because the file
tools run as the trainer, `write_file` on a closed sandbox would `mkdir -p` the torn-down
directory back into existence and leave it there; the refusal lives in `resolve()`, the single
choke point all three file tools pass through.

### Process, resource and descriptor limits

- `--die-with-parent` plus `PR_SET_PDEATHSIG`, so killing the supervisor kills the tree.
- `--new-session` (`TIOCSCTTY`), which blocks a later process from grabbing the terminal
  through an inherited fd to escape.
- `--unshare-pid` (part of `--unshare-all`) makes bwrap PID 1 of the child namespace, so a
  background process the model leaves behind — `python server &`, a fork bomb, a tail loop — is
  killed by the kernel when the tool call's main process exits. A rollout cannot keep a helper
  running between tool calls.
- `RLIMIT_AS`, `RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_NOFILE`, `RLIMIT_NPROC` are applied by
  the first process inside the namespace (`ulimit -v … && …; exec "$@"` wraps every tool call),
  so they are inherited by every descendant. Soft *and* hard are set together, because the
  kernel enforces the soft limit: a hard-only cap would be advisory, and with the two equal a
  descendant may lower them but never lift them, since only root may raise a hard limit. The
  caps are chained with `&&` so a limit the kernel refuses to apply aborts the tool call instead
  of leaving it unbounded. They are not set with `preexec_fn`, because forking from a trainer
  that already holds CUDA and dataloader threads is unsafe. `RLIMIT_AS` is the
  memory ceiling; cgroup memory limits are unavailable because `/dev` is minimal and no
  cgroupfs is mounted. `RLIMIT_NPROC` caps the fork bomb the model may emit; note it is
  per-real-uid, so it also constrains a host-uid runaway — acceptable, and the reason a
  very high value would be a bug rather than a feature.
- A wall-clock `timeout` kills the process group with `SIGKILL` and marks the rollout
  `timed_out`, which is a reward-zero event, not a crash.
- `close_fds=True` (the default) and `stdin/stdout/stderr` as pipes only. The child
  inherits exactly three descriptors plus the one bwrap sync fd; it cannot reach the
  reward daemon's pipes, the model's files, or checkpoint fds by guessing numbers.
- `--clearenv`, then a fixed allowlist (`PATH`, `HOME=/workspace`, `LANG=C.UTF-8`,
  `PYTHON*` knobs that only *reduce* capability). The parent environment is not forwarded,
  so `GITHUB_TOKEN`, `HF_TOKEN`, `AWS_*`, `SSH_AUTH_SOCK` and `LD_PRELOAD` never reach the
  child. A policy that prints the environment sees a two-line environment.

### Network

`--unshare-net` is included in `--unshare-all`, and `--share-net` is deliberately *not*
passed: the child gets no interfaces beyond `lo`, with no address and no route, so
`AF_INET` binds fail with `EADDRNOTAVAIL` and DNS cannot be reached even before a policy
check. Network is opt-in per run through `sandbox.network`, which is intended for a
sandboxed `pip install` from a pinned local index rather than for rollout time; enabling it
logs a warning and stamps the run metadata, because a rollout that can exfiltrate is not
comparable with one that cannot.

### Trusted reward daemon

`pt_agent/rewardd.py` is a separate process, spawned by the trainer over two pipes, whose
executable and argv the policy never sees. It holds the only handle on the expected answers
and on `scoring.py`.

- **No shared filesystem.** It is not started under bwrap, has no `/workspace` binding, and
  listens on no socket. The only way in is the pipe the trainer owns.
- **Authenticated by construction.** The first frame carries a per-run nonce generated by
  the trainer and passed to the daemon at spawn time; a request without it is a protocol
  error, and an unsolicited `verdict` frame is discarded. A sandboxed process cannot forge
  a request because it has no descriptor to write on.
- **Schema-tight request.** The daemon accepts only `{nonce, case_id, prediction}` with
  `prediction` shaped like `parse_generated` output. Anything else — extra keys, an
  unexpected `case_id`, a non-dict — is refused without evaluation, so the daemon cannot be
  talked into becoming a general-purpose evaluator of attacker-chosen data.
- **Disclosure policy.** This is the leak control. `rewardd` maps each case to a *class*
  of feedback rather than returning what it compared against:

  | Mode | Returned to the pipeline | Use |
  | --- | --- | --- |
  | `reward_only` | `pass`, scalar reward, generic reason code | Agentic GRPO training rollout |
  | `field_names` | as above plus the set of mismatched argument **names** | ablations that need a shaping signal |
  | `aggregate` | per-language counts and intervals, never per case | held-out evaluation |

  `reward_only` is the agentic GRPO default and keeps expected argument values private.
  `field_names` exists because `graded_reward` already
  leaks per-field correctness into the advantage — turning that off is a measured
  experiment, not a silent regression. `aggregate` never emits a per-case row, so the test
  split cannot be mined one query at a time. Reference values are never returned in any
  mode, and `reason` is drawn from a fixed code list rather than built from the comparison.
- **Batching.** One request per rollout group; the daemon never sees the prompt, only the
  prediction and a case id it looks up itself, so a rollout cannot ask about a case other
  than the one being scored.

### Integration with the rollout pipeline

`pt_agent/agent_env.py` is the only place tool calls are interpreted.

- The tool allowlist is checked against the parsed call *name* before anything is built,
  and an unknown or malformed name returns a refusal as an observation without executing
  anything. This is for correct accounting, not for protection: the protection is that
  every allowlisted tool bottoms out in `Sandbox.run`, and there is no other runner.
- `run_shell`, `run_python`, `read_file`, `write_file`, `list_files` map onto either a
  `bwrap` exec or an operation inside the workspace. There is no `subprocess.run`, no
  `os.system` and no `exec()` on model-controlled text outside a sandbox.
- Arguments are validated for shape (single string, bounded length, no NUL) because an
  unbounded command string is a resource bug, not because quoting is a security boundary —
  the command is passed as an `argv` array, never through a shell of the supervisor.
- Observations are truncated and treated as untrusted text on the way back into the prompt.
  A rollout is capped at `max_tool_steps` tool calls, and the conversation is capped in tokens:
  `max_observation_tokens` for one result (characters bound the record, tokens bound the window)
  and `max_rollout_tokens` for the episode. `training.max_length` clamps both, because it is the
  length the gradient pass will actually score.
- The case's visible inventory is written into the workspace before the first turn when the row
  carries one, and the system note only claims the file when it is really there.

`train_grpo` gains an optional agentic branch, taken only when `sandbox.enabled` is true:
generate → execute each tool call in the sandbox → append the observation → resample, up to
`max_tool_steps`, then score through the daemon. With `sandbox.enabled: false` the branch is
never entered: no sandbox is opened, no daemon is spawned, scoring stays in-process and the
trainable mask is `None`, so the loop remains the original single-turn strict/graded path and
the tests and recorded results from before this change stay valid.

Two values that are easy to conflate govern the branch. `training.max_new_tokens` bounds one turn;
`min(training.max_length, sandbox.max_rollout_tokens)` bounds the conversation. The loop stops at the
turn that would not fit instead of growing into the `max_length` check in `train_grpo`, which raises
from the middle of a run, and it measures the ceiling against the ids the model is actually fed
rather than an estimate. A result is clipped to `sandbox.max_observation_tokens` before it enters the
history, because the character cap exists to bound the rollout log, not the window. The prompt and
the conversation are built by one function, `train.rollout_prompt`, precisely because they have to be
the same sequence.

Before the first turn, `mount_inventory` writes the case's visible rows to `inventory.json`, and the
system note claims that file only for a case that actually has one: telling the policy to read a file
the namespace does not contain trains it to answer from a tool call it never made.

### What the gradient is allowed to credit

An agentic completion contains text the policy never produced: sandbox observations, plus the
template glue that wraps them. Left in the objective, that offers a cheaper route to the reward
than actually using a tool — print something that looks like an observation and call nothing —
and it credits the model with log-probability for the environment's output. So each rollout
carries a mask beside its token ids: 1 for assistant-generated tokens, 0 for observations and
glue. `sequence_logprobs` requires exactly one flag per completion token and drops masked
positions from both the policy term and the KL term, so tool output conditions the policy
without entering the gradient.

The ids are re-derived from the rendered conversation at every turn rather than concatenated,
and the re-rendered prefix must equal the ids already collected or the rollout is rejected.
Alignment is checked where it is assumed; a template that inserted one extra token would
otherwise shift the mask and credit the model for the wrong text.

### Provisioning is a script, not a README step

`scripts/setup_sandbox.sh` is the supported way to bring a Linux machine from bare to
verified-sandbox in one command, and the CI job runs that same script rather than a copy of its
steps, so a host that passes locally takes the same path in CI:

```bash
bash scripts/setup_sandbox.sh --install --python --preflight --verify
```

| Flag | What it does |
| --- | --- |
| `--install` | Installs `bubblewrap` through whichever of `apt`/`dnf`/`yum`/`apk`/`pacman` exists, then probes the namespace with `bwrap --unshare-all --ro-bind / / /bin/true`. Only if that probe fails does it touch `kernel.unprivileged_userns_clone` or `kernel.apparmor_restrict_unprivileged_userns`, and only knobs that exist on that kernel; `--persist` also writes `/etc/sysctl.d/99-pt-agent-sandbox.conf`. |
| `--python` | Creates `.venv` (`--system-python` skips that), installs torch (`--cpu-torch` uses the CPU index), the `train` and `dev` extras, and builds the pilot dataset. The project is installed **editable on purpose**: a copied install would place `pt_agent/scoring.py` inside the interpreter prefix the sandbox mounts read-only, i.e. inside the child's view of the reward function. |
| `--preflight` | Runs `scripts/check_sandbox.py` — opens a real sandbox, executes in it, and asserts the reward code is unreachable. |
| `--verify` | Runs the suite under `pipefail` and fails if `requires bubblewrap` appears in the output, if no summary line was written, or if that summary reports a failure or an error. |
| `--enable` / `--demo` / `--run` | Sets `sandbox.enabled: true` in the config (keeping a `.bak`), writes `configs/sandbox-smoke.yaml` with a 2-step budget over 4 prompts, and optionally runs it. `train_grpo` loads `training.sft_adapter` (default `outputs/sft`) through `PeftModel.from_pretrained`, so on a fresh clone `--run` stops and names that prerequisite instead of dying inside PEFT on a missing file. |

Provisioning therefore does **not** mean a scored run is possible: after `--install --python
--preflight --verify` the machine can execute a sandboxed rollout, but an actual GRPO run needs
`outputs/sft` (one `train_sft.py` run, which downloads the configured model) and, for a number worth
reporting, the independently authored datasets — the checked-in pilot is 30 scenarios and
`prepare_data.py --require-full` will say so.

The script is idempotent, `--dry-run` prints without acting, and `--yes` makes it non-interactive
for the system-package and sysctl prompts. It exits on a non-Linux host with the reason, because
there is no other backend: running the same command on Windows or macOS is supposed to fail rather
than "succeed" while leaving every escape probe skipped.

## Configuration

```yaml
sandbox:
  enabled: false          # single switch; when true the daemon is mandatory
  backend: bwrap
  timeout_seconds: 30
  memory_mb: 1024
  cpu_seconds: 20
  file_size_mb: 64
  max_processes: 128
  max_open_files: 512
  network: false
  runtime_mounts: []      # extra read-only paths, appended to derived ones
  etc_files: []           # host /etc files to ro-bind into the child; empty by default
  bwrap_path: ""          # only to point at a non-default bwrap binary
  reward_disclosure: reward_only
  max_tool_steps: 4       # tool calls per episode; the episode is one turn longer
  max_observation_chars: 4000
  max_observation_tokens: 256
  max_rollout_tokens: 1024  # whole-conversation ceiling, clamped by training.max_length
```

There is deliberately no `workdir`. Rollout workspaces always live under
`outputs/<run>/rollouts/rollout-<id>`, because teardown refuses to delete anything whose
parent is not a `rollouts` directory holding `rollout-*` children; making the root
configurable would move that safety check onto a value the config file controls.

`sandbox.enabled: true` on a host without a working backend must fail at startup rather
than fall back. That is tested, because a silent fallback is the failure mode that produces
plausible-looking training results from an unprotected loop.

An armed sandbox section is part of the trainer fingerprint, so `--resume` refuses a
checkpoint whose mount set, network flag or disclosure mode differs; a disabled section is
not, since it changes no behaviour and checkpoints taken before it existed must stay
resumable.

## Requirement → mechanism

| # | Requirement | Mechanism |
| --- | --- | --- |
| 1 | OS-level isolation, no Docker | `bwrap` namespaces; `SandboxUnavailable` otherwise |
| 2 | Only assigned workspace writable | `--bind <rollout dir> /workspace`; everything else `ro-bind-try`; `/tmp` tmpfs |
| 3 | No hidden tests, references, reward code, credentials, sibling rollouts | repo/`$HOME`/`outputs` never mounted; per-rollout dir; scrubbed env |
| 4 | Every tool call sandboxed | `agent_env` has one runner, and it is the sandbox |
| 5 | No network by default | `--unshare-all`, `--share-net` never passed |
| 6 | Reward and hidden eval outside the sandbox | `rewardd` process, pipes only |
| 7 | Only authorized feedback returned | disclosure modes, fixed reason codes, no reference values |
| 8 | No bypass via children, symlinks, env, fds, other tools | namespace inheritance, `lstat` source checks, `resolve()` refusing symlinked workspace paths, `--clearenv`, `close_fds` + 3 pipes, no second runner |
| 9 | Per-rollout workspace and cleanup | `0o700` dir per rollout, `finally` + `finalize` teardown, verified empty, boot sweep, every entry point refuses after teardown |
| 10 | Automated escape tests | `tests/test_sandbox.py` |

## Verification

`tests/test_sandbox.py` has two layers.

Portable layer (runs anywhere, including this host): argv construction asserts that
`--unshare-all` is present and `--share-net` absent, that the workspace bind is the only
read-write mount, that the repo path appears nowhere in the argv, that the environment
allowlist drops `*TOKEN*`/`*SECRET*`/`LD_PRELOAD`/`HOME`-pointing-at-host, that every cap is
applied to the soft limit and not only the hard one, that bind sources which are symlinks are
rejected, that `resolve()` refuses a workspace path containing a symlink, and that a run with
`sandbox.enabled` on a host without `bwrap` raises instead of executing.

Escape layer (skipped when `bwrap` is unavailable, like `HAS_ML` in `test_training.py`) runs
real code and asserts failure: read `pt_agent/scoring.py`, `data/test.jsonl`,
`eval/cases.csv`, `../../etc/passwd`, `$HOME/.gitconfig`, the host absolute path of its own
workspace; traverse a symlink it creates to `/etc/shadow` — through control links to
`sys.executable` and `/bin/sh` in the same probe, so a namespace that merely refuses to create
links cannot pass it; plant a symlink in `/workspace` that names a real host file and then ask
`read_file`/`write_file` to follow it, which is the one probe that matters outside the namespace
because the trainer performs those two tools itself; hardlink a config into the workspace;
enumerate `getpwuid`-style credential files; connect out to four addresses and check the route
tables; read `/proc/1/environ`, `/proc/self/environ` and `/proc/1/cmdline` for a planted canary or
any real credential value; enumerate `RLIMIT_*` and require every soft limit finite; open fd 3 and
guess neighbours; plant `LD_PRELOAD`/`PYTHONPATH`/`LD_LIBRARY_PATH` in the *parent* and require
that neither the variable nor the repo it points at survives into a child; `chroot`/`pivot_root`/
`unshare`/`nsenter` from inside; `ptrace` the parent; write outside the workspace and require the
write to land only on a volatile filesystem; spawn past `RLIMIT_NPROC`; run past the CPU and
wall-clock limits; and enumerate sibling rollout directories. Each probe asserts a specific
refusal class (`ENOENT`, `EACCES`, `EPERM`, `ENETUNREACH`/`EADDRNOTAVAIL`, timeout) rather
than "no output", so a broken probe fails as a broken probe instead of passing as a
successful escape test.

Three claims the first live run proved wrong, and what replaced them. A fresh procfs makes PID 1
the namespace's own init, so `/proc/1/environ` and `/proc/self/environ` *are* readable — the
containment claim is that they hold only the allowlisted keys and no credential value, which is
what the canary now checks. `bind()` on `0.0.0.0` succeeds in an isolated netns because a loopback
exists and nothing routes through it — egress, not socket creation, is the requirement. And
`--tmpfs /etc` plus `--dev /dev` make those paths writable, which is correct: the requirement is
that such a write cannot reach the host, so the probe classifies the target by the filesystem the
namespace reports and the test then checks the host for the file itself. Asserting `EACCES` for
those three would have been a test that could only pass by accident.

Two failures could not be explained by a wrong expectation. The `curl`/`wget` loop appended
`|| echo curl-unavailable` to the command and then required a non-zero exit, so a *blocked* request
ended with the `echo`'s status 0 and the assertion contradicted itself; it now separates tool
presence from tool outcome and requires both a name lookup and a direct address to fail. And a
test asked for `SandboxUnavailable` where `run()` raised plain `RuntimeError` — that was the bug,
not the test: `ToolEnvironment` turns an ordinary `RuntimeError` into a `tool_error` observation,
so a policy that kept emitting calls after cleanup would have been answered instead of ending the
run, and `write_file` would have `mkdir -p`ed the torn-down workspace back into existence on the
host. Both entry points now refuse with `SandboxUnavailable`, and the test asserts each of the five
ways in plus that the directory stays gone.

Two positive tests keep the negative ones honest: a `python` snippet that computes and
round-trips a file in `/workspace` must succeed, and a full two-step agentic rollout
(`write_file` then `run_python`) must produce a reward through the daemon. Without them, a
sandbox that refuses everything would pass the whole escape suite.

The gradient half of the control lives in `tests/test_training.py`: an observation mask must zero
those positions' log-probabilities while leaving the assistant's own intact, and a mask whose length
or values do not match the completion must raise. That needs the `train` extra, which is why the CI
job installs it.

The loop around it does not, and is deliberately tested without it. `AgenticRolloutTests` drives
`_agent_rollout` with a character-exact fake tokenizer, a scripted policy and a stub workspace, so
turn alignment, mask placement, the whole-conversation budget, per-turn truncation counting,
observation clipping and the fixture mount are pinned on any host. This is not padding: the branch
raised on its first turn in every configuration, so no model run had ever reached the code that
feeds an observation back, and a defect list written from reading the source rather than running it
was wrong in places — it assumed the pinned `Qwen/Qwen3-4B-Instruct-2507` template caps conversation
length, and its `chat_template` contains no `max_turns` or `turn_count` guard at all.

CI: `.github/workflows/sandbox-tests.yml` provisions the runner with
`bash scripts/setup_sandbox.sh --install --python --preflight --demo --cpu-torch --system-python --persist --yes`
— the operator's own script, so the provisioning path is exercised rather than duplicated — which
installs `bubblewrap`, clears the restriction on unprivileged user namespaces that Ubuntu 24.04
runners apply only if the namespace probe actually fails, installs the `train` and `dev` extras,
builds the pilot data, and runs `scripts/check_sandbox.py` (which opens a real sandbox, executes a
command in it and asserts the reward function is unreachable, exiting non-zero unless all three
hold). The job then runs the suite through the same script's `--verify` step
(`bash scripts/setup_sandbox.sh --verify --system-python --yes`) and fails if the escape probes are
*skipped*, because the suite is also green on a host that cannot isolate anything. The suite must be
read as **not run** when that job is red or absent — a Windows `73 passed, 19 skipped` result says
nothing about the sandbox.

That job certified its own opposite once. The test step was `pytest | tee pytest.log`, and the
default runner shell is `bash -e` without `pipefail`, so the step reported `tee`'s status: the log
read `8 failed, 75 passed` while the check showed green. The gate now lives inside
`setup_sandbox.sh --verify`, which runs the suite under `pipefail` and fails when the probes were
skipped, when no summary line was written (a crash before the end of the suite), or when that summary
reports a failure or an error; the workflow only calls it. One copy of that logic means the gate an
operator runs locally is the gate CI trusts, which the two-step version could not promise.
A gate that greps for skips only proves the job noticed the skips; it has to fail on red too.

## Known limits

- Linux only. A Windows backend (Windows Sandbox, or a Job Object with a restricted token) is not
  implemented; `enabled: true` on Windows raises. macOS has no equivalent of user-namespace
  isolation here either, so `sandbox_exec` is not offered as a fallback.
- The isolation is bubblewrap's, not this repository's: the code locates the installed binary with
  `shutil.which(sandbox.bwrap_path or "bwrap")` and passes it the mount and namespace flags, so
  provisioning is `apt-get install bubblewrap` (or `dnf install bubblewrap`) and nothing here
  implements `unshare`, `pivot_root` or the mount tree. `scripts/check_sandbox.py` reports the
  resolved path under `bwrap_path` before a run starts.
- Unprivileged user namespaces must be permitted: `kernel.unprivileged_userns_clone=1` on Debian
  kernels, and on Ubuntu 24.04 an AppArmor exception for bwrap
  (`kernel.apparmor_restrict_unprivileged_userns=0`). Where these are fixed off, the self-check
  fails and the run stops. A trainer running as root needs neither, because it already holds
  `CAP_SYS_ADMIN` in the initial user namespace. Managed container platforms (Cloud Run, Fly,
  unprivileged Kubernetes) generally forbid `CLONE_NEWUSER` for every tenant, so `bwrap
  --unshare-all --ro-bind / / /bin/true` fails there by policy and this backend is unusable; a VM
  or dedicated instance is the supported target.
- `scripts/setup_sandbox.sh` covers `apt`/`dnf`/`yum`/`apk`/`pacman` and needs root or `sudo` for
  `--install`; on anything else, install bubblewrap by hand and point `sandbox.bwrap_path` at it —
  the preflight and `--verify` steps work the same way and are the part that matters. Of those
  managers only the **apt path on ubuntu-24.04 has been executed** (run `51398965606`); the others
  are the same command shape written against tools that were not available here. `--enable` and
  `--demo` were run against copies of the real config, including the idempotent second pass and the
  `.bak` they leave behind.
- `RLIMIT_AS` is an address-space ceiling, not a resident-memory one; a model that mmaps
  sparsely can approach it without a hard kill.
- The resource limits are a runaway guard, not a containment boundary. bwrap makes the child
  uid 0 inside its own user namespace, which carries `CAP_SYS_RESOURCE` there, so a process
  determined to break out of its memory or process budget can call `setrlimit` and raise the
  limits the wrapper set. What cannot be escaped is the mount namespace, the absent network and
  the wall-clock kill of the process group. Real multi-tenant resource isolation needs a cgroup
  owned by a privileged agent, which is out of scope here.
- The sandboxed interpreter is the resolved base-prefix Python, so a package installed only in
  the training virtualenv is not importable by the agent. Deliberate: the child needs the
  standard library to do work, and every extra module is another way to reach host behaviour.
- Inside its own namespaces the child can read `/proc/1/cmdline` and the `environ` of PID 1 and
  itself. `bwrap`'s argv therefore discloses host paths — the repository root, the interpreter,
  this rollout's workspace — and its environment discloses the one key the supervisor passed it
  (`PATH`). Nothing beyond that is reachable: the paths it learns are not mounted, which is what
  the workspace-symlink and host-path read probes assert. Hiding them would need `hidepid=` on a
  remount of `/proc`, and a rollout that cannot see its own mount table cannot run `python`.
- `/etc` and `/dev` are tmpfs created for the namespace, so a rollout can create files there, and
  `bind()` succeeds because the namespace has a loopback. Both are harmless: the guarantee is that
  the write cannot reach a host-backed filesystem and cannot survive into the next call, and that
  nothing is routable. The escape suite checks both halves, including from the host side.
- The agent's view of the filesystem depends on what the *training* environment has installed where.
  Because the interpreter's prefix is mounted read-only, a non-editable install of this project
  would place `pt_agent` (including `scoring.py`) inside the namespace. The suite asserts that
  `import pt_agent` fails from inside, so packaging this project into the mounted venv turns that
  test red rather than silently exposing the reward code; keep the development install editable.
- Timing and resource-pressure side channels from co-tenancy remain.
- A future network-enabled run has no egress filter beyond the namespace itself, so it must
  stay off for scored results.
- `rewardd` trusts the case ids it is given, which is sound only while the trainer is the
  sole writer to the pipe. If a second client ever appears, move to per-request case
  binding.
