"""Small transparent SFT, DPO, SimPO and verifiable-reward GRPO loops."""

from __future__ import annotations

import json
import math
import time
import copy
from pathlib import Path
from typing import Any

from .config import rooted
from .data import read_jsonl
from .model import artifact_metadata, encode_prompt, encode_target, load_model, require_ml, save_metadata, seed_everything
from .scoring import parse_generated, score_prediction


def _device(model):
    return next(model.parameters()).device


def _ids(torch, values: list[int], device):
    return torch.tensor(values, dtype=torch.long, device=device).unsqueeze(0)


def _completion_logprob(model, prompt_ids: list[int], completion_ids: list[int], *, grad: bool):
    torch, *_ = require_ml()
    device = _device(model)
    ids = _ids(torch, prompt_ids + completion_ids, device)
    with torch.set_grad_enabled(grad):
        logits = model(input_ids=ids).logits[:, :-1, :]
        labels = ids[:, 1:]
        start = len(prompt_ids) - 1
        selected = logits[:, start:, :].log_softmax(-1).gather(-1, labels[:, start:].unsqueeze(-1)).squeeze(-1)
        return selected.sum(dim=-1)


def _paired_completion_logprobs(model, prompt_ids: list[int], first_ids: list[int], second_ids: list[int], pad_id: int):
    """Score a preference pair in one padded forward to share activation memory."""
    torch, *_ = require_ml()
    device = _device(model)
    sequences = [prompt_ids + first_ids, prompt_ids + second_ids]
    lengths = [len(sequence) for sequence in sequences]
    width = max(lengths)
    input_ids = torch.full((2, width), int(pad_id), dtype=torch.long, device=device)
    attention_mask = torch.zeros((2, width), dtype=torch.long, device=device)
    for index, sequence in enumerate(sequences):
        input_ids[index, :len(sequence)] = torch.tensor(sequence, dtype=torch.long, device=device)
        attention_mask[index, :len(sequence)] = 1
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1, :]
    labels = input_ids[:, 1:]
    scores = []
    for index, completion in enumerate((first_ids, second_ids)):
        start = len(prompt_ids) - 1
        stop = start + len(completion)
        selected = logits[index, start:stop, :].log_softmax(-1).gather(-1, labels[index, start:stop].unsqueeze(-1)).squeeze(-1)
        scores.append(selected.sum().reshape(1))
    return scores[0], scores[1]


def _optimizer(model, config):
    torch, *_ = require_ml()
    train_cfg = config["training"]
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("No trainable parameters found; verify the adapter configuration")
    return torch.optim.AdamW(params, lr=float(train_cfg["learning_rate"]), weight_decay=0.0)


def _limit(rows: list[dict], count: int) -> list[dict]:
    return rows if not count else rows[:count]


def _save(model, tokenizer, output: Path, config, seed, command, metrics):
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    metadata = artifact_metadata(config, model, tokenizer, seed, command)
    metadata["metrics"] = metrics
    if metadata["gpu"]:
        torch, *_ = require_ml()
        metadata["peak_cuda_memory_bytes"] = torch.cuda.max_memory_reserved()
    save_metadata(output, metadata)


def train_sft(config: dict, *, output_name: str = "sft", adapter: str | None = None, data_path: str | None = None, force_cpu: bool = False):
    torch, *_ = require_ml()
    seed = int(config["training"]["seed"])
    seed_everything(seed)
    data_file = Path(data_path) if data_path else rooted(config, config["data"]["train"])
    rows = _limit(read_jsonl(data_file), int(config["data"].get("max_train_examples", 0)))
    model, tokenizer = load_model(config, adapter=adapter, train=True, force_cpu=force_cpu)
    model.train()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    optimizer = _optimizer(model, config)
    output = rooted(config, config["training"]["output_dir"]) / output_name
    output.mkdir(parents=True, exist_ok=True)
    max_length = int(config["training"]["max_length"])
    accumulation = max(1, int(config["training"]["gradient_accumulation_steps"]))
    epochs = int(config["training"]["epochs"])
    max_steps = int(config["training"].get("max_steps", 0))
    steps, loss_sum, examples_seen, training_tokens = 0, 0.0, 0, 0
    started = time.time()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(epochs):
        order = torch.randperm(len(rows)).tolist()
        for position, index in enumerate(order):
            row = rows[index]
            prompt = encode_prompt(tokenizer, row)
            target = encode_target(tokenizer, row)
            if len(prompt) + len(target) > max_length:
                raise ValueError(f"{row['id']}: tokenized example exceeds max_length={max_length}")
            training_tokens += len(prompt) + len(target)
            ids = _ids(torch, prompt + target, _device(model))
            labels = ids.clone()
            labels[:, :len(prompt)] = -100
            loss = model(input_ids=ids, labels=labels).loss / accumulation
            loss.backward()
            loss_sum += float(loss.detach()) * accumulation
            examples_seen += 1
            if (position + 1) % accumulation == 0 or position == len(order) - 1:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                steps += 1
                if max_steps and steps >= max_steps:
                    break
        if max_steps and steps >= max_steps:
            break
    metrics = {"optimizer_steps": steps, "mean_loss_per_example": loss_sum / max(1, examples_seen), "wall_seconds": time.time() - started, "gpu_hours": (time.time() - started) / 3600 if torch.cuda.is_available() else None, "train_examples": len(rows), "examples_seen": examples_seen, "training_tokens": training_tokens, "tokens_per_second": training_tokens / max(time.time() - started, 1e-6)}
    _save(model, tokenizer, output, config, seed, "sft", metrics)
    return output


def train_preferences(config: dict, method: str, *, force_cpu: bool = False):
    if method not in {"dpo", "simpo"}:
        raise ValueError(method)
    torch, *_ = require_ml()
    seed = int(config["training"]["seed"])
    seed_everything(seed)
    prefs = read_preferences(rooted(config, config["data"]["preferences"]))
    adapter_path = rooted(config, config["training"].get("sft_adapter", "outputs/sft"))
    model, tokenizer = load_model(config, adapter=adapter_path, train=True, force_cpu=force_cpu)
    model.eval()  # Disable adapter dropout in both the policy and frozen-reference scores.
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    policy_adapter = model.active_adapters[0]
    if method == "dpo":
        # Keep an immutable copy of the starting SFT adapter in the same base model.
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        reference_config = copy.deepcopy(model.peft_config[policy_adapter])
        model.add_adapter("sft_reference", reference_config)
        starting_state = get_peft_model_state_dict(model, adapter_name=policy_adapter)
        set_peft_model_state_dict(model, starting_state, adapter_name="sft_reference")
        for name, parameter in model.named_parameters():
            if "sft_reference" in name:
                parameter.requires_grad_(False)
        model.set_adapter(policy_adapter)
    optimizer = _optimizer(model, config)
    output = rooted(config, config["training"]["output_dir"]) / method
    output.mkdir(parents=True, exist_ok=True)
    beta = float(config["training"].get("beta", 0.1))
    gamma = float(config["training"].get("simpo_gamma", 0.5))
    accumulation = max(1, int(config["training"]["gradient_accumulation_steps"]))
    steps, loss_sum, pairs_seen, pref_tokens, started = 0, 0.0, 0, 0, time.time()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(int(config["training"]["epochs"])):
        order = torch.randperm(len(prefs)).tolist()
        for j, idx in enumerate(order):
            row = prefs[idx]
            prompt = list(row["prompt_ids"])
            chosen = list(row["chosen_ids"])
            rejected = list(row["rejected_ids"])
            pref_tokens += len(prompt) + len(chosen) + len(rejected)
            chosen_logp, rejected_logp = _paired_completion_logprobs(model, prompt, chosen, rejected, tokenizer.pad_token_id)
            chosen_mean = chosen_logp / max(1, len(chosen))
            rejected_mean = rejected_logp / max(1, len(rejected))
            if method == "dpo":
                # Reference is the frozen starting SFT policy (base + original adapter).
                with torch.no_grad():
                    model.set_adapter("sft_reference")
                    ref_chosen, ref_rejected = _paired_completion_logprobs(model, prompt, chosen, rejected, tokenizer.pad_token_id)
                    model.set_adapter(policy_adapter)
                margin = beta * ((chosen_logp - ref_chosen) - (rejected_logp - ref_rejected))
                loss = -torch.nn.functional.logsigmoid(margin).mean()
            else:
                loss = -torch.nn.functional.logsigmoid(beta * (chosen_mean - rejected_mean) - gamma).mean()
            (loss / accumulation).backward()
            loss_sum += float(loss.detach())
            pairs_seen += 1
            if (j + 1) % accumulation == 0 or j == len(order) - 1:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step(); optimizer.zero_grad(set_to_none=True); steps += 1
                if config["training"].get("max_steps", 0) and steps >= int(config["training"]["max_steps"]):
                    break
        if config["training"].get("max_steps", 0) and steps >= int(config["training"]["max_steps"]):
            break
    metrics = {"optimizer_steps": steps, "mean_preference_loss": loss_sum / max(1, pairs_seen), "wall_seconds": time.time() - started, "gpu_hours": (time.time() - started) / 3600 if torch.cuda.is_available() else None, "preference_pairs": len(prefs), "pairs_seen": pairs_seen, "training_tokens": pref_tokens, "tokens_per_second": pref_tokens / max(time.time() - started, 1e-6), "method": method}
    if method == "dpo":
        model.set_adapter(policy_adapter)
        model.delete_adapter("sft_reference")
    _save(model, tokenizer, output, config, seed, method, metrics)
    return output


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


def train_grpo(config: dict, *, force_cpu: bool = False):
    torch, *_ = require_ml()
    seed = int(config["training"]["seed"])
    seed_everything(seed)
    # Binary exact-call reward is meaningful on complete searches. Controls stay in
    # SFT and held-out evaluation until an independently validated reply judge exists.
    rows = [row for row in _limit(read_jsonl(rooted(config, config["data"]["train"])), int(config["data"].get("max_train_examples", 0))) if row["expected_action"] == "call"]
    if not rows:
        raise ValueError("GRPO needs at least one complete-call prompt from the training split")
    adapter_path = rooted(config, config["training"].get("sft_adapter", "outputs/sft"))
    model, tokenizer = load_model(config, adapter=adapter_path, train=True, force_cpu=force_cpu)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    optimizer = _optimizer(model, config)
    output = rooted(config, config["training"]["output_dir"]) / "grpo"
    output.mkdir(parents=True, exist_ok=True)
    samples = int(config["training"].get("grpo_samples", 4))
    if samples < 2:
        raise ValueError("GRPO needs at least two responses per prompt")
    max_new = int(config["training"]["max_new_tokens"])
    temperature = float(config["training"].get("grpo_temperature", 0.8))
    accumulation = max(1, int(config["training"]["gradient_accumulation_steps"]))
    steps, reward_sum, skipped, rollout_tokens, rollout_groups, pending, started = 0, 0.0, 0, 0, 0, 0, time.time()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(int(config["training"]["epochs"])):
        order = torch.randperm(len(rows)).tolist()
        for j, idx in enumerate(order):
            row = rows[idx]
            prompt = encode_prompt(tokenizer, row)
            prompt_tensor = _ids(torch, prompt, _device(model))
            model.eval()
            with torch.no_grad():
                generated = model.generate(input_ids=prompt_tensor, do_sample=True, temperature=temperature, num_return_sequences=samples, max_new_tokens=max_new, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
            completions = [generated[n, len(prompt):].tolist() for n in range(samples)]
            if any(len(prompt) + len(completion) > int(config["training"]["max_length"]) for completion in completions):
                raise ValueError(f"{row['id']}: rollout exceeds max_length; reduce max_new_tokens or length")
            decoded = [tokenizer.decode(ids, skip_special_tokens=False) for ids in completions]
            rewards = [float(score_prediction(parse_generated(text), row)["pass"]) for text in decoded]
            reward_sum += sum(rewards) / samples
            rollout_tokens += sum(len(completion) for completion in completions)
            rollout_groups += 1
            mean = sum(rewards) / samples
            variance = sum((reward - mean) ** 2 for reward in rewards) / samples
            scale = math.sqrt(variance)
            if scale < 1e-8:
                skipped += 1
                if j == len(order) - 1 and pending:
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    optimizer.step(); optimizer.zero_grad(set_to_none=True); steps += 1; pending = 0
                continue
            advantages = [(reward - mean) / (scale + 1e-4) for reward in rewards]
            # PPO-style clipping uses the policy that generated this group as the old policy.
            model.eval()
            with torch.no_grad():
                old_logps = [_completion_logprob(model, prompt, completion, grad=False) if completion else None for completion in completions]
            clip_epsilon = float(config["training"].get("grpo_clip_epsilon", 0.2))
            for completion, advantage, old_logp in zip(completions, advantages, old_logps):
                if not completion or old_logp is None:
                    continue
                logp = _completion_logprob(model, prompt, completion, grad=True)
                ratio = (logp - old_logp).exp()
                clipped = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon)
                term = -torch.minimum(ratio * float(advantage), clipped * float(advantage)) / samples / accumulation
                term.backward()
            if not any(completions):
                skipped += 1
                if j == len(order) - 1 and pending:
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    optimizer.step(); optimizer.zero_grad(set_to_none=True); steps += 1; pending = 0
                continue
            pending += 1
            if pending >= accumulation or j == len(order) - 1:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step(); optimizer.zero_grad(set_to_none=True); steps += 1; pending = 0
                if config["training"].get("max_steps", 0) and steps >= int(config["training"]["max_steps"]):
                    break
            model.eval()
        if config["training"].get("max_steps", 0) and steps >= int(config["training"]["max_steps"]):
            break
    metrics = {"optimizer_steps": steps, "mean_sample_reward": reward_sum / max(1, rollout_groups), "zero_variance_groups_skipped": skipped, "rollout_groups": rollout_groups, "sampled_tokens": rollout_tokens, "tokens_per_second": rollout_tokens / max(time.time() - started, 1e-6), "rollouts_per_prompt": samples, "wall_seconds": time.time() - started, "gpu_hours": (time.time() - started) / 3600 if torch.cuda.is_available() else None}
    _save(model, tokenizer, output, config, seed, "grpo", metrics)
    return output
