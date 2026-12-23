"""Shared training mechanics: example order, optimizer steps, logs and resumable checkpoints.

The checkpoint, cosine schedule and logging design follows minimind
(https://github.com/jingyaogong/minimind, commit 6c774d8), reimplemented here.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Iterator

from .model import artifact_metadata, require_ml, save_metadata

STATE_FILE = "trainer_state.pt"
# Settings that change only what is written to disk, so a resumed run may change them.
OUTPUT_ONLY = {"output_dir", "logging_steps", "save_steps", "save_total_limit", "rollout_log_steps"}


def lr_factor(schedule: str, warmup: float, progress: float) -> float:
    """Multiplier on the base learning rate at a progress fraction in (0, 1]."""
    if progress < warmup:
        return progress / warmup
    if schedule == "constant":
        return 1.0
    return 0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, (progress - warmup) / (1 - warmup))))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoints(directory: Path) -> list[tuple[int, Path]]:
    """Completed checkpoints, oldest first; partial saves have a different name."""
    found = [(int(path.name[5:]), path) for path in directory.glob("step-*") if path.name[5:].isdigit()]
    return sorted(found)


def _rng_state(torch) -> dict[str, Any]:
    import numpy as np
    name, keys, position, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), position, has_gauss, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng(torch, state: dict[str, Any]) -> None:
    import numpy as np
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


class Trainer:
    """Drives one run. Create it before loading the model, then call `start`."""

    def __init__(self, config: dict, method: str, output: Path, *, data_file: Path, adapter: str | Path | None, resume: bool):
        self.torch, *_ = require_ml()
        cfg = config["training"]
        self.config, self.method, self.output = config, method, output
        self.directory = output / "checkpoints"
        self.seed = int(cfg["seed"])
        self.epochs = int(cfg["epochs"])
        self.max_steps = int(cfg.get("max_steps", 0))
        self.accumulation = max(1, int(cfg["gradient_accumulation_steps"]))
        self.base_lr = float(cfg["learning_rate"])
        self.schedule = cfg.get("lr_schedule", "constant")
        self.warmup = float(cfg.get("warmup_ratio", 0.0))
        self.logging_steps = int(cfg.get("logging_steps", 0))
        self.save_steps = int(cfg.get("save_steps", 0))
        self.save_total_limit = int(cfg.get("save_total_limit", 3))
        self.rollout_log_steps = int(cfg.get("rollout_log_steps", 0))
        if self.schedule not in ("constant", "cosine"):
            raise ValueError(f"lr_schedule must be constant or cosine, not {self.schedule!r}")
        if not 0 <= self.warmup < 1:
            raise ValueError("warmup_ratio must be at least 0 and below 1")

        # Every value here must match for a resumed run to continue the same experiment.
        # load_model separately checks the model revision recorded with the checkpoint.
        weights = [Path(adapter) / name for name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")] if adapter else []
        sandbox_cfg = config.get("sandbox") or {}
        self.fingerprint = {
            "method": method,
            "dataset": _sha256(Path(data_file)),
            "max_train_examples": int(config["data"].get("max_train_examples", 0)),
            "starting adapter": {path.name: _sha256(path) for path in weights if path.exists()},
            **{f"model.{key}": value for key, value in config["model"].items() if key != "revision"},
            **{f"training.{key}": value for key, value in cfg.items() if key not in OUTPUT_ONLY},
            # An armed sandbox is part of the experiment: resuming with a wider mount set or
            # the network reopened is not the same run. Disabled settings change no behaviour,
            # so leaving them out keeps checkpoints taken before this section existed resumable.
            **({f"sandbox.{key}": value for key, value in sandbox_cfg.items()} if sandbox_cfg.get("enabled") else {}),
        }
        self.epoch = self.position = self.steps = self.pending = 0
        self.order: list[int] | None = None
        self.totals: dict[str, float] = {}
        self.logged: dict[str, float] = {}
        self.elapsed = 0.0
        self._boundary = 0  # Steps at the last point where nothing was half done.
        self.checkpoint: Path | None = None
        self._state: dict[str, Any] | None = None

        existing = _checkpoints(self.directory)
        if resume:
            if not existing:
                raise SystemExit(f"Nothing to resume: no checkpoint in {self.directory}")
            self.checkpoint = existing[-1][1]
            self._state = self.torch.load(self.checkpoint / STATE_FILE, map_location="cpu", weights_only=True)
            saved = self._state["fingerprint"]
            changed = sorted(key for key in saved.keys() | self.fingerprint.keys() if saved.get(key) != self.fingerprint.get(key))
            if changed:
                raise SystemExit(f"Cannot resume {self.checkpoint}: these changed since it was saved: {', '.join(changed)}")
        elif existing:
            raise SystemExit(f"{self.directory} holds checkpoints from an earlier run. Pass --resume to continue it, or move that directory away to start again.")

    def start(self, model, tokenizer, optimizer, *, policy: str, examples: int, batch_size: int = 1) -> None:
        """Attach the loaded model and, when resuming, restore state. Call last: it sets random state."""
        self.model, self.tokenizer, self.optimizer, self.policy = model, tokenizer, optimizer, policy
        self.examples, self.batch_size = examples, max(1, batch_size)
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        self.output.mkdir(parents=True, exist_ok=True)
        if self._state:
            state, self._state = self._state, None
            optimizer.load_state_dict(state["optimizer"])
            for name in ("epoch", "position", "order", "steps", "totals", "logged", "elapsed"):
                setattr(self, name, state[name])
            self._boundary = self.steps
            _restore_rng(self.torch, state["rng"])
            for partial in self.directory.glob(".step-*.tmp"):
                shutil.rmtree(partial)
        for name in ("train_log.jsonl", "rollouts.jsonl"):
            self._rewind_log(self.output / name)
        if self.torch.cuda.is_available():
            self.torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        self._clock = time.time() - self.elapsed

    def _rewind_log(self, path: Path) -> None:
        """Drop entries written after the point this run continues from (all, for a new run)."""
        if not path.exists():
            return
        kept = []
        for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
            try:
                if json.loads(line)["step"] <= self.steps:
                    kept.append(line)
            except json.JSONDecodeError:
                continue  # A line cut short when the earlier process died.
        path.write_text("".join(kept) if self.steps else "", encoding="utf-8")

    def batches(self) -> Iterator[list[int]]:
        """Yield example indices, continuing mid-epoch after a resume."""
        while self.epoch < self.epochs and not self.reached_max_steps():
            if self.order is None:
                self.order = self.torch.randperm(self.examples).tolist()
            while self.position < len(self.order):
                batch = self.order[self.position:self.position + self.batch_size]
                self.position += len(batch)
                yield batch
                if self.reached_max_steps():
                    return
            self.epoch, self.position, self.order = self.epoch + 1, 0, None

    def reached_max_steps(self) -> bool:
        return bool(self.max_steps) and self.steps >= self.max_steps

    def add(self, **values: float) -> None:
        """Accumulate run totals; logs report the change since the previous entry."""
        for name, value in values.items():
            self.totals[name] = self.totals.get(name, 0) + value

    def backward(self, loss) -> None:
        (loss / self.accumulation).backward()
        self.pending += 1

    def due(self, pending: int) -> bool:
        """Whether enough batches are waiting for an update, or the epoch is over."""
        return pending > 0 and (pending >= self.accumulation or self.position >= len(self.order))

    def step_if_due(self) -> None:
        if self.due(self.pending):
            self.step()

    def step(self, *, rollout: dict[str, Any] | None = None, boundary: bool = True) -> None:
        """Apply one update. Pass boundary=False while the same rollouts will be reused,
        which delays saving until a resumed run could continue without them."""
        lr = self.base_lr * lr_factor(self.schedule, self.warmup, self._progress())
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        norm = float(self.torch.nn.utils.clip_grad_norm_(self.parameters, 1.0))
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.steps, self.pending = self.steps + 1, 0
        self.elapsed = time.time() - self._clock
        if self.logging_steps and self.steps % self.logging_steps == 0:
            self._log(lr, norm)
        if boundary or self.reached_max_steps():
            previous, self._boundary = self._boundary, self.steps
            if rollout and self._crossed(self.rollout_log_steps, previous):
                self._append("rollouts.jsonl", {"step": self.steps, **rollout})
            if self._crossed(self.save_steps, previous):
                self._save_checkpoint()

    def _crossed(self, interval: int, previous: int) -> bool:
        """Whether a multiple of the interval was reached since the previous boundary."""
        return bool(interval) and self.steps // interval > previous // interval

    def _progress(self) -> float:
        # Counted in examples because GRPO skips groups, so its step count is unknown.
        progress = (self.epoch * self.examples + self.position) / (self.epochs * self.examples)
        return max(progress, (self.steps + 1) / self.max_steps) if self.max_steps else progress

    def _append(self, name: str, row: dict[str, Any]) -> None:
        with (self.output / name).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _log(self, lr: float, norm: float) -> None:
        now = {**self.totals, "seconds": self.elapsed}
        window = {name: value - self.logged.get(name, 0) for name, value in now.items()}
        self.logged = now

        def ratio(name: str, count: str) -> float | None:
            return window.get(name, 0) / window[count] if window.get(count) else None

        row = {
            "step": self.steps, "epoch": self.epoch, "loss": ratio("loss", "loss_count"), "learning_rate": lr,
            "grad_norm": norm, "tokens_per_second": window.get("tokens", 0) / max(window["seconds"], 1e-6),
            "peak_cuda_memory_bytes": self.torch.cuda.max_memory_reserved() if self.torch.cuda.is_available() else None,
        }
        if self.method == "grpo":
            row.update({
                "mean_reward": ratio("reward", "rollouts"), "strict_pass_rate": ratio("passed", "rollouts"),
                "mean_completion_length": ratio("tokens", "rollouts"), "truncation_rate": ratio("truncated", "rollouts"),
                "kl_to_reference": ratio("kl", "kl_tokens"), "clip_fraction": ratio("clipped", "reused_tokens"), "groups": self.group_counts(window),
            })
        self._append("train_log.jsonl", row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    def group_counts(self, source: dict[str, float] | None = None) -> dict[str, dict[str, int]]:
        """GRPO groups by language and strict outcome."""
        counts: dict[str, dict[str, int]] = {}
        for name, value in (self.totals if source is None else source).items():
            if name.startswith("group:"):
                _, language, outcome = name.split(":")
                counts.setdefault(language, {"all_correct": 0, "mixed": 0, "all_wrong": 0})[outcome] = int(value)
        return counts

    def _save_checkpoint(self) -> None:
        destination = self.directory / f"step-{self.steps}"
        partial = self.directory / f".step-{self.steps}.tmp"
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        self.model.save_pretrained(partial, selected_adapters=[self.policy])
        # Records the resolved base revision, which load_model reuses for this adapter.
        save_metadata(partial, artifact_metadata(self.config, self.model, self.tokenizer, self.seed, f"{self.method} checkpoint {self.steps}"))
        self.torch.save({
            "fingerprint": self.fingerprint, "optimizer": self.optimizer.state_dict(), "rng": _rng_state(self.torch),
            **{name: getattr(self, name) for name in ("epoch", "position", "order", "steps", "totals", "logged", "elapsed")},
        }, partial / STATE_FILE)
        os.replace(partial, destination)
        if self.save_total_limit:
            # Evaluated checkpoints are candidates for selection, so they are never pruned.
            unevaluated = [path for _, path in _checkpoints(self.directory) if not any(path.glob("metrics_*.json"))]
            for path in unevaluated[:-self.save_total_limit]:
                shutil.rmtree(path)

    def finish(self, metrics: dict[str, Any]) -> Path:
        """Save the final adapter and the run record."""
        self.elapsed = time.time() - self._clock
        if not self.steps:
            print(f"Warning: this {self.method} run made no updates, so the saved adapter equals the starting one. "
                  "In GRPO this means every group had identical rewards.", flush=True)
        tokens = int(self.totals.get("tokens", 0))
        cuda = self.torch.cuda.is_available()
        self.model.save_pretrained(self.output, selected_adapters=[self.policy])
        self.tokenizer.save_pretrained(self.output)
        metadata = artifact_metadata(self.config, self.model, self.tokenizer, self.seed, self.method)
        metadata["metrics"] = {
            "optimizer_steps": self.steps, **metrics, "wall_seconds": self.elapsed,
            "gpu_hours": self.elapsed / 3600 if cuda else None, "tokens_per_second": tokens / max(self.elapsed, 1e-6),
        }
        if metadata["gpu"]:
            metadata["peak_cuda_memory_bytes"] = self.torch.cuda.max_memory_reserved()
        save_metadata(self.output, metadata)
        return self.output
