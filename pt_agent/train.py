"""Small transparent SFT, DPO, SimPO and verifiable-reward GRPO loops."""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .config import rooted
from .data import read_jsonl
from .model import disable_dropout, encode_prompt, encode_target, load_model, require_ml, seed_everything
from .scoring import graded_reward, parse_generated, score_prediction
from .trainer import Trainer

REFERENCE = "sft_reference"


def _device(model):
    return next(model.parameters()).device


def _ids(torch, values: list[int], device):
    return torch.tensor(values, dtype=torch.long, device=device).unsqueeze(0)


def trim_completion(ids: list[int], eos_id: int) -> list[int]:
    """Keep tokens through the first EOS; batched generation pads after it."""
    return ids[:ids.index(eos_id) + 1] if eos_id in ids else list(ids)


def sequence_logprobs(model, pairs: list[tuple[list[int], list[int]]], pad_id: int):
    """Score (prompt, completion) pairs in a single right-padded forward.

    Returns per-token log-probabilities and a 0/1 mask, both shaped
    (pairs, tokens after the shortest prompt). Prompt and padding positions are
    zero in both.
    """
    torch, *_ = require_ml()
    device = _device(model)
    if not pairs or not all(prompt for prompt, _ in pairs) or not any(completion for _, completion in pairs):
        raise ValueError("Scoring needs nonempty prompts and at least one completion token")
    start = min(len(prompt) for prompt, _ in pairs)
    width = max(len(prompt) + len(completion) for prompt, completion in pairs)
    input_ids = torch.full((len(pairs), width), int(pad_id), dtype=torch.long, device=device)
    attention_mask = torch.zeros_like(input_ids)
    mask = torch.zeros((len(pairs), width), device=device)
    for index, (prompt, completion) in enumerate(pairs):
        sequence = prompt + completion
        input_ids[index, :len(sequence)] = torch.tensor(sequence, dtype=torch.long, device=device)
        attention_mask[index, :len(sequence)] = 1
        mask[index, len(prompt):len(sequence)] = 1
    # The last prompt token predicts the first completion token.
    logits = model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=width - start + 1).logits[:, :-1, :]
    mask = mask[:, start:]
    logps = logits.float().log_softmax(-1).gather(-1, input_ids[:, start:].unsqueeze(-1)).squeeze(-1)
    return logps * mask, mask


def completion_logprobs(model, prompt_ids: list[int], completions: list[list[int]], pad_id: int):
    """Score several completions of one prompt; see `sequence_logprobs`."""
    return sequence_logprobs(model, [(prompt_ids, completion) for completion in completions], pad_id)


def grpo_loss(logps, mask, advantages, *, old=None, clip_epsilon: float = 0.2, reference=None, kl_beta: float = 0.0):
    """Policy-gradient loss: token mean per completion, then mean over the group.

    Without `old`, the rollout is used for a single update from the policy that
    sampled it, so the importance ratio is 1 and clipping would have no effect.
    When rollouts are reused, `old` holds the sampling policy's log-probabilities
    and the ratio is clipped per token. `reference` adds a KL penalty that keeps
    the policy near its starting adapter.
    """
    torch, *_ = require_ml()
    advantages = advantages.unsqueeze(-1)
    if old is None:
        objective = advantages * logps
    else:
        ratio = (logps - old).exp()
        objective = torch.minimum(ratio * advantages, ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon) * advantages)
    if kl_beta:
        objective = objective - kl_beta * token_kl(logps, reference)
    return -((objective * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)).mean()


def token_kl(logps, reference):
    """Nonnegative per-token estimate of the policy's KL from the reference."""
    gap = reference - logps
    return gap.exp() - gap - 1


def _optimizer(model, config):
    torch, *_ = require_ml()
    train_cfg = config["training"]
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("No trainable parameters found; verify the adapter configuration")
    return torch.optim.AdamW(params, lr=float(train_cfg["learning_rate"]), weight_decay=0.0)


def _limit(rows: list[dict], count: int) -> list[dict]:
    return rows if not count else rows[:count]


@contextmanager
def _reference_policy(model, policy: str):
    """Score with the frozen starting adapter, then return to the trained one."""
    torch, *_ = require_ml()
    with torch.no_grad():
        model.set_adapter(REFERENCE)
        try:
            yield
        finally:
            model.set_adapter(policy)


def _load_policy(config: dict, trainer: Trainer, adapter: Path, *, reference: bool, force_cpu: bool):
    """Load the trained adapter (from a checkpoint when resuming) and the frozen starting one."""
    model, tokenizer = load_model(config, adapter=trainer.checkpoint or adapter, train=True, force_cpu=force_cpu)
    policy = model.active_adapters[0]
    if reference:
        model.load_adapter(str(adapter), adapter_name=REFERENCE, is_trainable=False)
        model.set_adapter(policy)
    # Policy and frozen-reference scores must not include adapter dropout.
    disable_dropout(model)
    model.train()
    return model, tokenizer, policy


def train_sft(config: dict, *, output_name: str = "sft", adapter: str | None = None, data_path: str | None = None, force_cpu: bool = False, resume: bool = False):
    cfg = config["training"]
    data_file = Path(data_path) if data_path else rooted(config, config["data"]["train"])
    trainer = Trainer(config, "sft", rooted(config, cfg["output_dir"]) / output_name, data_file=data_file, adapter=adapter, resume=resume)
    seed_everything(trainer.seed)
    rows = _limit(read_jsonl(data_file), int(config["data"].get("max_train_examples", 0)))
    model, tokenizer = load_model(config, adapter=trainer.checkpoint or adapter, train=True, force_cpu=force_cpu)
    pairs = [(list(encode_prompt(tokenizer, row)), encode_target(tokenizer, row)) for row in rows]
    for row, (prompt, target) in zip(rows, pairs):
        if len(prompt) + len(target) > int(cfg["max_length"]):
            raise ValueError(f"{row['id']}: tokenized example exceeds max_length={cfg['max_length']}")
    trainer.start(model, tokenizer, _optimizer(model, config), policy=model.active_adapters[0], examples=len(rows), batch_size=int(cfg.get("batch_size", 1)))
    for indices in trainer.batches():
        batch = [pairs[index] for index in indices]
        logps, mask = sequence_logprobs(model, batch, tokenizer.pad_token_id)
        # Average tokens within each example, so examples weigh the same at any batch size.
        losses = -logps.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)
        trainer.backward(losses.sum() / trainer.batch_size)
        trainer.add(loss=float(losses.detach().sum()), loss_count=len(batch), tokens=sum(len(prompt) + len(target) for prompt, target in batch))
        trainer.step_if_due()
    totals = trainer.totals
    return trainer.finish({"mean_loss_per_example": totals["loss"] / totals["loss_count"], "train_examples": len(rows), "examples_seen": totals["loss_count"], "training_tokens": totals["tokens"]})


def train_preferences(config: dict, method: str, *, output_name: str | None = None, force_cpu: bool = False, resume: bool = False):
    if method not in {"dpo", "simpo"}:
        raise ValueError(method)
    torch, *_ = require_ml()
    cfg = config["training"]
    data_file = rooted(config, config["data"]["preferences"])
    adapter = rooted(config, cfg.get("sft_adapter", "outputs/sft"))
    trainer = Trainer(config, method, rooted(config, cfg["output_dir"]) / (output_name or method), data_file=data_file, adapter=adapter, resume=resume)
    seed_everything(trainer.seed)
    prefs = read_preferences(data_file)
    model, tokenizer, policy = _load_policy(config, trainer, adapter, reference=method == "dpo", force_cpu=force_cpu)
    beta = float(cfg.get("beta", 0.1))
    gamma = float(cfg.get("simpo_gamma", 0.5))
    trainer.start(model, tokenizer, _optimizer(model, config), policy=policy, examples=len(prefs))
    for (index,) in trainer.batches():
        row = prefs[index]
        prompt, chosen, rejected = (list(row[field]) for field in ("prompt_ids", "chosen_ids", "rejected_ids"))
        if method == "dpo":
            with _reference_policy(model, policy):
                ref_chosen, ref_rejected = completion_logprobs(model, prompt, [chosen, rejected], tokenizer.pad_token_id)[0].sum(dim=-1)
        chosen_logp, rejected_logp = completion_logprobs(model, prompt, [chosen, rejected], tokenizer.pad_token_id)[0].sum(dim=-1)
        if method == "dpo":
            margin = beta * ((chosen_logp - ref_chosen) - (rejected_logp - ref_rejected))
        else:
            margin = beta * (chosen_logp / len(chosen) - rejected_logp / len(rejected)) - gamma
        loss = -torch.nn.functional.logsigmoid(margin)
        trainer.backward(loss)
        trainer.add(loss=float(loss.detach()), loss_count=1, tokens=len(prompt) + len(chosen) + len(rejected))
        trainer.step_if_due()
    totals = trainer.totals
    return trainer.finish({"mean_preference_loss": totals["loss"] / totals["loss_count"], "preference_pairs": len(prefs), "pairs_seen": totals["loss_count"], "training_tokens": totals["tokens"], "method": method})


def read_preferences(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for field in ("prompt_ids", "chosen_ids", "rejected_ids"):
                if not isinstance(row.get(field), list) or not row[field] or any(type(x) is not int for x in row[field]):
                    raise ValueError(f"{path}:{line_number}: {field} must be a nonempty token-id array")
            if row["chosen_ids"] == row["rejected_ids"]:
                continue
            rows.append(row)
    if not rows:
        raise ValueError(f"No non-equivalent preference pairs: {path}")
    return rows


def train_grpo(config: dict, *, output_name: str = "grpo", force_cpu: bool = False, resume: bool = False):
    torch, *_ = require_ml()
    cfg = config["training"]
    samples = int(cfg.get("grpo_samples", 4))
    if samples < 2:
        raise ValueError("GRPO needs at least two responses per prompt")
    reward_mode = cfg.get("grpo_reward", "strict")
    kl_beta = float(cfg.get("grpo_kl_beta", 0.0))
    update_epochs = int(cfg.get("grpo_update_epochs", 1))
    clip_epsilon = float(cfg.get("grpo_clip_epsilon", 0.2))
    if reward_mode not in ("strict", "graded"):
        raise ValueError(f"grpo_reward must be strict or graded, not {reward_mode!r}")
    if kl_beta < 0 or update_epochs < 1 or not 0 < clip_epsilon < 1:
        raise ValueError("GRPO needs grpo_kl_beta >= 0, grpo_update_epochs >= 1 and grpo_clip_epsilon between 0 and 1")
    data_file = rooted(config, config["data"]["train"])
    adapter = rooted(config, cfg.get("sft_adapter", "outputs/sft"))
    trainer = Trainer(config, "grpo", rooted(config, cfg["output_dir"]) / output_name, data_file=data_file, adapter=adapter, resume=resume)
    seed_everything(trainer.seed)
    # Exact-call reward is meaningful on complete searches. Controls stay in
    # SFT and held-out evaluation until an independently validated reply judge exists.
    rows = [row for row in _limit(read_jsonl(data_file), int(config["data"].get("max_train_examples", 0))) if row["expected_action"] == "call"]
    if not rows:
        raise ValueError("GRPO needs at least one complete-call prompt from the training split")
    model, tokenizer, policy = _load_policy(config, trainer, adapter, reference=True, force_cpu=force_cpu)
    max_new = int(cfg["max_new_tokens"])
    temperature = float(cfg.get("grpo_temperature", 0.8))
    eos_id, pad_id = tokenizer.eos_token_id, tokenizer.pad_token_id
    trainer.start(model, tokenizer, _optimizer(model, config), policy=policy, examples=len(rows))
    window: list[dict[str, Any]] = []  # Groups sampled from the current policy, awaiting an update.
    for (index,) in trainer.batches():
        row = rows[index]
        prompt = list(encode_prompt(tokenizer, row))
        prompt_tensor = _ids(torch, prompt, _device(model))
        model.eval()
        with torch.no_grad():
            generated = model.generate(input_ids=prompt_tensor, do_sample=True, temperature=temperature, num_return_sequences=samples, max_new_tokens=max_new, pad_token_id=pad_id, eos_token_id=eos_id)
        completions = [trim_completion(generated[n, len(prompt):].tolist(), eos_id) for n in range(samples)]
        if any(len(prompt) + len(completion) > int(cfg["max_length"]) for completion in completions):
            raise ValueError(f"{row['id']}: rollout exceeds max_length; reduce max_new_tokens or length")
        decoded = [tokenizer.decode(ids, skip_special_tokens=False) for ids in completions]
        parsed = [parse_generated(text) for text in decoded]
        passed = [bool(score_prediction(prediction, row)["pass"]) for prediction in parsed]
        rewards = [graded_reward(prediction, row) for prediction in parsed] if reward_mode == "graded" else [float(ok) for ok in passed]
        mean = sum(rewards) / samples
        scale = math.sqrt(sum((reward - mean) ** 2 for reward in rewards) / samples)
        outcome = "all_correct" if all(passed) else "mixed" if any(passed) else "all_wrong"
        trainer.add(**{f"group:{row['language']}:{outcome}": 1}, rollouts=samples, reward=sum(rewards), passed=sum(passed), tokens=sum(map(len, completions)), truncated=sum(eos_id not in completion for completion in completions))
        if scale < 1e-8:
            trainer.add(skipped=1)
        else:
            advantages = torch.tensor([(reward - mean) / (scale + 1e-4) for reward in rewards], device=_device(model))
            model.train()
            with _reference_policy(model, policy):
                reference, _ = completion_logprobs(model, prompt, completions, pad_id)
            window.append({"prompt": prompt, "completions": completions, "advantages": advantages, "reference": reference})
        if not trainer.due(len(window)):
            continue
        rollout = {"id": row["id"], "language": row["language"], "completions": [
            {"text": text, "parsed": prediction, "passed": ok, "reward": reward} for text, prediction, ok, reward in zip(decoded, parsed, passed, rewards)]}
        model.train()
        for update in range(update_epochs):
            for group in window:
                logps, mask = completion_logprobs(model, group["prompt"], group["completions"], pad_id)
                current = logps.detach()
                if update_epochs > 1:
                    # Nothing has been updated since sampling, so the first pass gives the old policy.
                    old = group.setdefault("old", current)
                    if update:
                        clipped = ((current - old).exp() - 1).abs() > clip_epsilon
                        trainer.add(clipped=float((clipped * mask).sum()), reused_tokens=float(mask.sum()))
                loss = grpo_loss(logps, mask, group["advantages"], old=group.get("old"), clip_epsilon=clip_epsilon, reference=group["reference"], kl_beta=kl_beta)
                trainer.backward(loss)
                trainer.add(loss=float(loss.detach()), loss_count=1, kl=float((token_kl(current, group["reference"]) * mask).sum()), kl_tokens=float(mask.sum()))
            trainer.step(rollout=rollout, boundary=update == update_epochs - 1)
            if trainer.reached_max_steps():
                break
        window = []
    totals = trainer.totals
    groups = totals["rollouts"] // samples
    return trainer.finish({"mean_sample_reward": totals["reward"] / totals["rollouts"], "zero_variance_groups_skipped": totals.get("skipped", 0), "rollout_groups": groups, "groups_by_language": trainer.group_counts(), "sampled_tokens": totals["tokens"], "rollouts_per_prompt": samples})
