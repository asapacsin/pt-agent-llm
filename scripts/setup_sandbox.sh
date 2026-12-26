#!/usr/bin/env bash
# Provision and prove the rollout sandbox on a Linux machine.
#
# Isolation itself comes from the distro's bubblewrap; this script installs it, makes unprivileged
# user namespaces usable, wires the project's python environment, and then *proves* the result with
# the same preflight and escape suite the CI job uses. It is idempotent: run it again after a reboot
# or on a fresh box and it only does what is still missing. Nothing here falls back silently — a box
# that cannot create a namespace exits non-zero, because a sandbox that is quietly absent would
# produce plausible-looking training results from an unprotected loop.
#
#   bash scripts/setup_sandbox.sh --install --python --preflight --verify
#   bash scripts/setup_sandbox.sh --all --cpu-torch --yes     # what the CI job runs
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="configs/experiment.yaml"
VENV="$REPO/.venv"
SMOKE_CONFIG="$REPO/configs/sandbox-smoke.yaml"
SYSCTL_FILE="/etc/sysctl.d/99-pt-agent-sandbox.conf"
DRY=0 ASSUME_YES=0 CPU_TORCH=0 SYSTEM_PYTHON=0 PERSIST=0 RUN_DEMO=0
STEPS=()

log() { printf '%s\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }
run() { if (( DRY )); then printf 'dry-run: %s\n' "$*"; else "$@"; fi; }
confirm() {
  (( ASSUME_YES )) && return 0
  printf '%s [y/N] ' "$1"
  local answer; read -r answer || answer=""
  case "$answer" in [yY]*) return 0 ;; *) return 1 ;; esac
}

usage() {
  cat <<'USAGE'
usage: bash scripts/setup_sandbox.sh [flags]

  --install         install bubblewrap and make unprivileged user namespaces usable
  --python          create .venv, install torch plus the train and dev extras, build the dataset
  --preflight       open a real sandbox, execute inside it, assert the reward code is unreachable
  --verify          run the full suite and fail if any sandbox probe was skipped
  --all             --install --python --preflight --verify
  --enable          set sandbox.enabled: true in the config (writes a .bak next to it)
  --demo            write a two-step agentic config and print the command; --run executes it
  --config PATH     config to preflight and --enable (default configs/experiment.yaml)
  --venv PATH       virtualenv location (default .venv in the repository)
  --system-python   use the active interpreter instead of creating a venv
  --cpu-torch       install the CPU-only torch wheel (what a machine without a GPU wants)
  --persist         keep the kernel setting across reboots via /etc/sysctl.d
  --run             execute the training command produced by --demo
  --yes             non-interactive: accept the system-package and sysctl prompts
  --dry-run         print what would run
USAGE
}

while (( $# )); do
  case "$1" in
    --install|--python|--preflight|--verify|--enable|--demo) STEPS+=("$1") ;;
    --all) STEPS+=(--install --python --preflight --verify) ;;
    --config) CONFIG="${2:?--config needs a path}"; shift ;;
    --venv) VENV="${2:?--venv needs a path}"; shift ;;
    --cpu-torch) CPU_TORCH=1 ;;
    --system-python) SYSTEM_PYTHON=1 ;;
    --persist) PERSIST=1 ;;
    --run) RUN_DEMO=1 ;;
    --yes) ASSUME_YES=1 ;;
    --dry-run) DRY=1 ;;
    -h|--help) usage; exit 0 ;;
    *) log "unknown flag: $1"; usage; exit 2 ;;
  esac
  shift
done

if (( ${#STEPS[@]} == 0 )); then usage; exit 2; fi
case "$CONFIG" in /*) ;; *) CONFIG="$REPO/$CONFIG" ;; esac

SUDO=""
if [ "$(id -u)" != "0" ] && [[ " ${STEPS[*]} " == *" --install "* ]]; then
  have sudo || { log "--install needs root, or sudo"; exit 1; }
  SUDO="sudo"
fi

needs_linux() {
  case "$(uname -s)" in
    Linux) return 0 ;;
    *) log "$(uname -s) has no user-namespace isolation for this backend."
       log "The sandbox is fail-closed by design: run this on a Linux VM or dedicated instance."
       log "A managed container platform usually forbids CLONE_NEWUSER for every tenant, so it"
       log "cannot host this backend at all; that is the platform's policy, not a bug here."
       exit 1 ;;
  esac
}

resolve_python() {
  if (( SYSTEM_PYTHON )); then PY="${PYTHON:-python3}"; else PY="$VENV/bin/python"; fi
}

probe_namespace() {
  timeout 60 "$1" --unshare-all --ro-bind / / /bin/true 2>&1
}

# Unprivileged user namespaces are switched off two different ways on two different distros, and
# only one of the knobs exists on any given kernel. Both are touched only after the probe has
# actually failed, so a host that needs nothing is left alone.
fix_userns() {
  local bwrap="$1" changed=0 knob want
  log "namespace probe failed: $2"
  for knob in /proc/sys/kernel/unprivileged_userns_clone /proc/sys/kernel/apparmor_restrict_unprivileged_userns; do
    [ -e "$knob" ] || continue
    want=0
    case "$knob" in *userns_clone) want=1 ;; esac
    [ "$(cat "$knob" 2>/dev/null || echo "$want")" = "$want" ] && continue
    log "setting ${knob##*/} to $want"
    confirm "write $knob?" || { log "declined; the sandbox will refuse to start"; exit 1; }
    run $SUDO sh -c "echo $want > $knob" && changed=1
  done
  if (( PERSIST )) && (( changed )); then
    run $SUDO tee "$SYSCTL_FILE" >/dev/null <<'CONF'
# pt-agent-llm rollout sandbox: bwrap needs unprivileged user namespaces.
kernel.unprivileged_userns_clone = 1
kernel.apparmor_restrict_unprivileged_userns = 0
CONF
    log "persisted to $SYSCTL_FILE"
  fi
  if out="$(probe_namespace "$bwrap")"; then
    log "namespace probe passed after adjusting the kernel setting"
  else
    log "still failing: $out"
    log "This host cannot create a user namespace, so the sandbox cannot run here and the trainer"
    log "will refuse to start rather than execute unsandboxed."
    exit 1
  fi
}

install_backend() {
  needs_linux
  local manager=""
  if have apt-get; then manager=apt
  elif have dnf; then manager=dnf
  elif have yum; then manager=yum
  elif have apk; then manager=apk
  elif have pacman; then manager=pacman
  else log "no supported package manager (apt-get/dnf/yum/apk/pacman)"; exit 1; fi

  if have bwrap; then
    log "bubblewrap already present: $(command -v bwrap) ($(bwrap --version 2>&1 | head -1))"
  else
    log "installing bubblewrap with $manager"
    confirm "install system packages with $manager?" || { log "declined; nothing changed"; exit 1; }
    case "$manager" in
      apt) run $SUDO apt-get update -qq
           run $SUDO apt-get install -y --no-install-recommends bubblewrap ;;
      dnf|yum) run $SUDO "$manager" -y install bubblewrap ;;
      apk) run $SUDO apk add --no-cache bubblewrap ;;
      pacman) run $SUDO pacman --noconfirm -S bubblewrap ;;
    esac
  fi
  have bwrap || { log "bwrap is not on PATH after installing; set sandbox.bwrap_path to its location"; exit 1; }
  local bwrap out
  bwrap="$(command -v bwrap)"
  if out="$(probe_namespace "$bwrap")"; then
    log "namespace probe passed"
  else
    fix_userns "$bwrap" "$out"
  fi
}

install_python() {
  needs_linux
  resolve_python
  if (( ! SYSTEM_PYTHON )); then
    if [ -x "$PY" ]; then
      log "reusing $VENV"
    else
      log "creating $VENV"
      run "$(have python3 && echo python3 || echo python)" -m venv "$VENV"
    fi
  fi
  run "$PY" -m pip install --upgrade pip
  if (( CPU_TORCH )); then
    run "$PY" -m pip install --index-url https://download.pytorch.org/whl/cpu torch
  else
    run "$PY" -m pip install "torch>=2.6"
  fi
  # Editable on purpose: a non-editable install copies pt_agent, including scoring.py, into the
  # interpreter prefix the sandbox mounts read-only, which would expose the reward function.
  run "$PY" -m pip install -e "$REPO[train,dev]"
  ( cd "$REPO" && run "$PY" scripts/prepare_data.py )
  log "python environment ready: $("$PY" --version 2>&1)"
}

preflight() {
  needs_linux
  resolve_python
  log "preflight against $CONFIG"
  ( cd "$REPO" && run "$PY" scripts/check_sandbox.py --config "$CONFIG" )
}

verify() {
  needs_linux
  resolve_python
  local log_file status summary
  log_file="$(mktemp)"
  # pipefail is the point: without it the pipeline reports tee's status, which is how a CI job once
  # certified a red containment suite as green.
  set +e
  ( cd "$REPO" && set -o pipefail && "$PY" -m pytest -q -rs 2>&1 | tee "$log_file" )
  status=$?
  set -e
  if grep -q "requires bubblewrap" "$log_file"; then
    log "sandbox probes were SKIPPED here: containment is unverified on this host"
    rm -f "$log_file"; exit 1
  fi
  summary="$(grep -E "^[0-9]+ (passed|failed|error)" "$log_file" | tail -1 || true)"
  rm -f "$log_file"
  [ -n "$summary" ] || { log "pytest produced no summary line, so it did not finish"; exit 1; }
  case "$summary" in *failed*|*error*) log "suite is red: $summary"; exit 1 ;; esac
  log "suite green with the probes executed: $summary"
  (( status == 0 )) || exit "$status"
}

enable_config() {
  needs_linux
  resolve_python
  run "$PY" - "$CONFIG" <<'PY'
import pathlib, re, sys
import yaml

path = pathlib.Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
block = re.search(r"(?m)^sandbox:\n(.*?)(?=^\S|\Z)", text, re.S)
if block is None:
    sys.exit(f"no top-level `sandbox:` block in {path}")
if re.search(r"(?m)^  enabled: true", block.group(1)):
    print("sandbox.enabled is already true")
    sys.exit(0)
backup = path.with_suffix(path.suffix + ".bak")
backup.write_text(text, encoding="utf-8")
updated = (text[:block.start(1)]
           + re.sub(r"(?m)^  enabled: false", "  enabled: true", block.group(1))
           + text[block.end(1):])
path.write_text(updated, encoding="utf-8")
if yaml.safe_load(updated)["sandbox"]["enabled"] is not True:
    path.write_text(text, encoding="utf-8")
    sys.exit("edit did not take effect; restored from " + str(backup))
print(f"set sandbox.enabled: true (backup: {backup})")
PY
}

demo() {
  needs_linux
  resolve_python
  run "$PY" - "$CONFIG" "$SMOKE_CONFIG" <<'PY'
import pathlib, sys
import yaml

src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
config = yaml.safe_load(src.read_text(encoding="utf-8"))
config["sandbox"]["enabled"] = True
config["training"].update(max_steps=2, grpo_samples=2, rollout_log_steps=0, save_steps=0, logging_steps=1)
config["data"]["max_train_examples"] = 4
dst.write_text(
    "# Generated by scripts/setup_sandbox.sh --demo: a short agentic run to exercise the sandbox\n"
    "# end to end. Plumbing, not a result: two steps over four prompts says nothing about quality.\n"
    + yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
print(f"wrote {dst}")
PY
  log "agentic smoke run: $PY scripts/train_grpo.py --config configs/sandbox-smoke.yaml --output-name sandbox_smoke"
  log "(downloads the configured model unless cached; add --run to execute it here)"
  # train_grpo loads `sft_adapter` (default outputs/sft) through PeftModel.from_pretrained, so a
  # fresh clone has nothing to start from; say so instead of letting PEFT fail on a missing file.
  local adapter
  if (( DRY )); then
    log "needs $REPO/outputs/sft/adapter_config.json first: $PY scripts/train_sft.py --config $CONFIG"
  else
    adapter="$("$PY" - "$SMOKE_CONFIG" <<'PY'
import pathlib, sys
import yaml

path = pathlib.Path(sys.argv[1]).resolve()
config = yaml.safe_load(path.read_text(encoding="utf-8"))
adapter = config["training"].get("sft_adapter", "outputs/sft")
start = pathlib.Path(adapter) if pathlib.Path(adapter).is_absolute() else path.parent.parent / adapter
print(start / "adapter_config.json")
PY
)"
    if [ -f "$adapter" ]; then
      log "starting adapter present: $adapter"
    else
      log "GRPO starts from an SFT adapter and this repository has none yet: $adapter"
      log "run it first (this downloads the configured model): $PY scripts/train_sft.py --config $CONFIG"
      if (( RUN_DEMO )); then exit 1; fi
    fi
  fi
  if (( RUN_DEMO )) && (( ! DRY )); then
    ( cd "$REPO" && "$PY" scripts/train_grpo.py --config "$SMOKE_CONFIG" --output-name sandbox_smoke )
    log "the isolation record for that run is in outputs/sandbox_smoke/"
  fi
}

for step in "${STEPS[@]}"; do
  case "$step" in
    --install) install_backend ;;
    --python) install_python ;;
    --preflight) preflight ;;
    --verify) verify ;;
    --enable) enable_config ;;
    --demo) demo ;;
  esac
done
log "done."
