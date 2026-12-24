"""Small transparent SFT, DPO, SimPO and verifiable-reward GRPO loops."""

from __future__ import annotations

import json
import math
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .agent_env import ToolEnvironment, mount_inventory
from .config import rooted
from .data import TOOL, TOOL_NAME, read_jsonl
from .model import disable_dropout, encode_prompt, encode_target, load_model, prompt_messages, require_ml, seed_everything
from .rewardd import RewardBroker
from .sandbox import Sandbox, sweep_stale
from .scoring import graded_reward, parse_generated, score_prediction
from .trainer import Trainer

REFERENCE = "sft_reference"
AGENT_TOOLS = [
    {"type": "function", "function": {"name": "run_shell", "description": "Run a bash script in this rollout's isolated workspace.", "parameters": {"type": "object", "properties": {"script": {"type": "string", "description": "Bash script text."}}, "required": ["script"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "run_python", "description": "Run Python source in this rollout's isolated workspace.", "parameters": {"type": "object", "properties": {"source": {"type": "string", "description": "Python source text."}}, "required": ["source"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write a text file inside the workspace.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file from the workspace.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "list_files", "description": "List files in the workspace.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": [], "additionalProperties": False}}},
]
AGENT_TOOL_NAMES = {tool["function"]["name"] for tool in AGENT_TOOLS}
# The single list a rollout is both prompted with and re-rendered with. `search_hotel` has to stay
# in it: it is the call the reward scores, so a tool set that only listed the workspace tools would
# never have been asked to produce the answer.
ROLLOUT_TOOLS = [TOOL, *AGENT_TOOLS]


def _device(model):
    return next(model.parameters()).device


def _ids(torch, values: list[int], device):
    return torch.tensor(values, dtype=torch.long, device=device).unsqueeze(0)


def trim_completion(ids: list[int], eos_id: int) -> list[int]:
    """Keep tokens through the first EOS; batched generation pads after it."""
    return ids[:ids.index(eos_id) + 1] if eos_id in ids else list(ids)


def sequence_logprobs(model, pairs: list[tuple[list[int], list[int]]], pad_id: int, masks: list[list[int]] | None = None):
    """Score (prompt, completion) pairs in a single right-padded forward.

    Returns per-token log-probabilities and a 0/1 mask, both shaped
    (pairs, tokens after the shortest prompt). Prompt and padding positions are
    zero in both. `masks` overrides which completion tokens are counted, which is
    how an agentic rollout keeps tool observations out of the policy gradient.
    """
    torch, *_ = require_ml()
    device = _device(model)
    if not pairs or not all(prompt for prompt, _ in pairs) or not any(completion for _, completion in pairs):
        raise ValueError("Scoring needs nonempty prompts and at least one completion token")
    if masks is not None and len(masks) != len(pairs):
        raise ValueError("masks must have one entry per pair")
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
        if masks is not None:
            keep = masks[index]
            if len(keep) != len(completion) or any(value not in (0, 1) for value in keep):
                raise ValueError(f"mask {index} must hold one 0/1 flag per completion token")
            mask[index, len(prompt):len(sequence)] = torch.tensor(keep, dtype=mask.dtype, device=device)
    # The last prompt token predicts the first completion token.
    logits = model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=width - start + 1).logits[:, :-1, :]
    mask = mask[:, start:]
    logps = logits.float().log_softmax(-1).gather(-1, input_ids[:, start:].unsqueeze(-1)).squeeze(-1)
    return logps * mask, mask


def completion_logprobs(model, prompt_ids: list[int], completions: list[list[int]], pad_id: int, masks: list[list[int]] | None = None):
    """Score several completions of one prompt; see `sequence_logprobs`."""
    return sequence_logprobs(model, [(prompt_ids, completion) for completion in completions], pad_id, masks)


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
    # With sandbox.enabled the reward comes from the trusted daemon and every tool call runs
    # in a namespace; without it this loop is the original single-turn strict/graded path.
    agentic = bool((config.get("sandbox") or {}).get("enabled"))
    sandbox_cfg = config.get("sandbox") or {}
    broker = None
    isolation = None
    if agentic:
        if sandbox_cfg.get("network"):
            # A rollout that can reach the network can exfiltrate and can be scored only against
            # a different threat model, so this must be visible in the run record, not buried in YAML.
            print("Warning: sandbox.network is enabled; rollouts can reach the network and their "
                  "results are not comparable with sandboxed runs that cannot.", file=sys.stderr, flush=True)
        sweep_stale(trainer.output)
        broker = RewardBroker.spawn(config, cases=[data_file],
                                   disclosure=str(sandbox_cfg.get("reward_disclosure", "reward_only")))
    trainer.start(model, tokenizer, _optimizer(model, config), policy=policy, examples=len(rows))
    window: list[dict[str, Any]] = []  # Groups sampled from the current policy, awaiting an update.
    try:
        for (index,) in trainer.batches():
            row = rows[index]
            prompt = rollout_prompt(tokenizer, row, agentic=agentic)
            model.eval()
            if agentic:
                completions, decoded, tmask, stats = _agent_rollout(
                    model, tokenizer, row, prompt, samples, max_new, temperature, eos_id, pad_id, config, trainer.output)
                tool_log = stats["tools"]
                isolation = isolation or stats["isolation"]
            else:
                completions, decoded = _single_turn_rollout(
                    model, tokenizer, prompt, samples, max_new, temperature, eos_id, pad_id)
                tmask, tool_log, stats = None, [], {"calls": 0, "refusals": 0, "truncated": sum(eos_id not in completion for completion in completions)}
            if any(len(prompt) + len(completion) > int(cfg["max_length"]) for completion in completions):
                raise ValueError(f"{row['id']}: rollout exceeds max_length; reduce max_new_tokens or tool steps")
            parsed = [parse_generated(text) for text in decoded]
            if broker is None:
                passed = [bool(score_prediction(prediction, row)["pass"]) for prediction in parsed]
                rewards = [graded_reward(prediction, row) for prediction in parsed] if reward_mode == "graded" else [float(ok) for ok in passed]
            else:
                verdicts = [broker.score(row["id"], prediction) for prediction in parsed]
                if any(not verdict.get("ok") for verdict in verdicts):
                    raise RuntimeError(f"{row['id']}: the reward daemon refused a verdict: {[v.get('error') for v in verdicts]}")
                passed = [bool(verdict["pass"]) for verdict in verdicts]
                rewards = [float(verdict["reward"]) for verdict in verdicts]
            mean = sum(rewards) / samples
            scale = math.sqrt(sum((reward - mean) ** 2 for reward in rewards) / samples)
            outcome = "all_correct" if all(passed) else "mixed" if any(passed) else "all_wrong"
            trainable_tokens = sum(sum(mask) for mask in tmask) if tmask else sum(map(len, completions))
            counts = {"tool_calls": stats["calls"], "refusals": stats["refusals"], "capped": stats["capped"]} if agentic else {}
            trainer.add(**{f"group:{row['language']}:{outcome}": 1}, rollouts=samples, reward=sum(rewards), passed=sum(passed), tokens=trainable_tokens, truncated=stats["truncated"], **counts)
            if scale < 1e-8:
                trainer.add(skipped=1)
            else:
                advantages = torch.tensor([(reward - mean) / (scale + 1e-4) for reward in rewards], device=_device(model))
                model.train()
                with _reference_policy(model, policy):
                    reference, _ = completion_logprobs(model, prompt, completions, pad_id, tmask)
                window.append({"prompt": prompt, "completions": completions, "advantages": advantages,
                             "reference": reference, "tmask": tmask})
            if not trainer.due(len(window)):
                continue
            rollout = {"id": row["id"], "language": row["language"], "completions": [
                {"text": text, "parsed": prediction, "passed": ok, "reward": reward} for text, prediction, ok, reward in zip(decoded, parsed, passed, rewards)]}
            if tool_log:
                rollout["tools"] = tool_log
            model.train()
            for update in range(update_epochs):
                for group in window:
                    logps, mask = completion_logprobs(model, group["prompt"], group["completions"], pad_id, group.get("tmask"))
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
    finally:
        # The daemon is the only process that can read the expected answers, so it must not
        # outlive the run that started it, including when the loop raises.
        if broker is not None:
            broker.close()
    totals = trainer.totals
    groups = totals["rollouts"] // samples
    # `rollout_budget_stops` is the knob to read before trusting an agentic run's length numbers: an
    # episode ended by the window rather than by the model is a truncated conversation, and a high
    # count means the caps are smaller than the task, not that the policy is concise.
    return trainer.finish({"mean_sample_reward": totals["reward"] / totals["rollouts"], "zero_variance_groups_skipped": totals.get("skipped", 0), "rollout_groups": groups, "groups_by_language": trainer.group_counts(), "sampled_tokens": totals["tokens"], "rollouts_per_prompt": samples, "tool_calls": totals.get("tool_calls", 0), "tool_refusals": totals.get("refusals", 0), "rollout_budget_stops": totals.get("capped", 0),
                           **({"isolation": isolation} if isolation else {})})


def rollout_prompt(tokenizer, row: dict, *, agentic: bool) -> list[int]:
    """The prompt a rollout is conditioned on, from the same tool list `_render` re-renders with.

    Both sides have to come from here. A prompt built with the single-call tool list and a
    conversation built with the agent one are different sequences, and the alignment guard rejects
    them on turn one, which is the only reason the mismatch surfaced as an error rather than as a
    mask shifted by the whole tool block.
    """
    return list(encode_prompt(tokenizer, row, tools=ROLLOUT_TOOLS if agentic else None, agentic=agentic))


def _single_turn_rollout(model, tokenizer, prompt: list[int], samples: int, max_new: int,
                        temperature: float, eos_id: int, pad_id: int):
    """The original path: one batched generation per prompt, no tools, no observation."""
    torch, *_ = require_ml()
    with torch.no_grad():
        generated = model.generate(input_ids=_ids(torch, list(prompt), _device(model)), do_sample=True,
                                  temperature=temperature, num_return_sequences=samples,
                                  max_new_tokens=max_new, pad_token_id=pad_id, eos_token_id=eos_id)
    completions = [trim_completion(generated[n, len(prompt):].tolist(), eos_id) for n in range(samples)]
    return completions, [tokenizer.decode(ids, skip_special_tokens=False) for ids in completions]


def _agent_rollout(model, tokenizer, row: dict, prompt: list[int], samples: int, max_new: int,
                  temperature: float, eos_id: int, pad_id: int, config: dict, run_dir: Path):
    """Multi-turn rollout where every tool call runs inside its own sandbox.

    Returns (completions, decoded, trainable_masks, stats). A completion is the whole
    continuation the model conditions on, template glue and observation tokens included, so
    the sequence scored in the gradient pass is a real conversation. `trainable_masks` is 1 on
    assistant tokens and 0 elsewhere, which is what keeps tool output out of the policy
    gradient while still feeding it back as context. `prompt` must come from `rollout_prompt` with
    `agentic=True`, and the case's visible inventory is written into each workspace when it has one.
    """
    base = prompt_messages(row, agentic=True)
    sandbox_cfg = config.get("sandbox") or {}
    # `max_tool_steps` counts tool calls, and every one of them is followed by another turn, so an
    # episode is one turn longer than the budget asks for.
    steps = int(sandbox_cfg.get("max_tool_steps", 4)) + 1
    max_chars = int(sandbox_cfg.get("max_observation_chars", 4000))
    obs_tokens = int(sandbox_cfg.get("max_observation_tokens", 256))
    # The ceiling is on the whole conversation, because the whole conversation is what
    # `sequence_logprobs` scores, what the rollout log writes and what the group buffer holds.
    # `max_new_tokens` only ever bounds a single turn, so on its own it leaves the rollout growing
    # until a forward pass or the buffer gives out.
    cap = min(int(config["training"]["max_length"]),
              int(sandbox_cfg.get("max_rollout_tokens", config["training"]["max_length"])))
    if len(prompt) + max_new > cap:
        raise SystemExit(
            f"An agentic rollout needs {len(prompt)} prompt tokens plus {max_new} for one turn, but "
            f"the rollout window is {cap}. Raise training.max_length or sandbox.max_rollout_tokens, "
            "or lower training.max_new_tokens: with less room than one turn the loop ends before the "
            "model can emit a tool call, and training would learn to say nothing.")
    completions: list[list[int]] = []
    decoded: list[str] = []
    masks: list[list[int]] = []
    tools_used: list[dict[str, Any]] = []
    isolation: dict[str, Any] | None = None
    calls = refusals = truncated = capped = 0
    for _ in range(samples):
        history = list(base)
        ids = _render(tokenizer, history, base, prompt)
        tail = [0] * (len(ids) - len(prompt))
        entry = {"turns": 0, "tools": []}
        with Sandbox.open(config, run_dir=run_dir) as sandbox:
            env = ToolEnvironment(sandbox, max_observation_chars=max_chars)
            entry["workspace"] = mount_inventory(env, row)
            for step in range(steps):
                # The budget is checked against the ids the model is actually fed, not against an
                # estimate, so `max_length` cannot be crossed by a turn that ran long. The turn
                # budget is not shrunk to fit: sampling some turns at 256 tokens and others at 40
                # would make the truncation rate depend on position in the episode rather than on
                # the policy, and that rate is a number the run is judged on.
                if len(ids) + max_new > cap:
                    capped += 1
                    break
                raw = _generate(model, tokenizer, ids, max_new, temperature, pad_id, eos_id)
                if not raw:
                    break
                # A turn that never emitted its end-of-turn marker was cut off by the token budget,
                # which is what "the model could not finish the call" looks like. Counted per turn:
                # reading only the episode's last turn hid every truncation before the final one.
                if eos_id not in raw:
                    truncated += 1
                output = trim_completion(raw, eos_id)
                text = tokenizer.decode(output, skip_special_tokens=False)
                entry["turns"] += 1
                ids += output
                tail += [1] * len(output)
                history = history + [{"role": "assistant", "content": text}]
                call = _first_call(text)
                # search_hotel is the answer, not a tool to run: the episode ends there and the
                # call is scored by the daemon against the hidden case.
                if call is None or call["name"] == TOOL_NAME or step == steps - 1:
                    break
                observation = env.call(call["name"], call["arguments"])
                calls += env.calls
                refusals += env.refusals
                env.calls = env.refusals = 0
                entry["tools"].append({"tool": observation["tool"], "ok": observation["ok"],
                                      "reason": observation.get("reason", "ok"), "output": observation["output"][:500]})
                # Clipped before it enters the history, so the text the template renders, the text
                # the rollout record shows and the text the policy is conditioned on stay identical.
                rendered = _clip_to_tokens(tokenizer, env.render(observation)[:max_chars], obs_tokens)
                trial = history + [{"role": "user", "content": rendered}]
                opener = _render(tokenizer, trial, base, prompt)
                # One render per turn, and the generation-prompt variant: the opener is the closed
                # serialization with the assistant header appended, so aligning on it checks the
                # prefix and gives the ids the next turn is fed. Templates that re-serialise history
                # per turn rather than monotonically fail here and stop the run, instead of shifting
                # the mask by one token and crediting the policy for the environment's output.
                if opener[:len(ids)] != ids:
                    raise ValueError(
                        "chat template did not reproduce the rollout prefix, so trainable spans "
                        "cannot be aligned; refusing to train on a possibly mislabelled sequence")
                if len(opener) + max_new > cap:
                    # The call ran and its result is real; there is simply no room left to feed it
                    # back and still emit another turn. The episode ends without it rather than as a
                    # sequence that outgrows the window the gradient pass scores.
                    capped += 1
                    break
                tail += [0] * (len(opener) - len(ids))
                ids = opener
                history = trial
        if not ids:
            raise ValueError(f"{row['id']}: agentic rollout produced no tokens")
        if isolation is None:
            isolation = sandbox.describe()  # Same policy for every sample; recorded once for the run.
        completions.append(ids[len(prompt):])
        masks.append(tail)
        decoded.append(tokenizer.decode(ids[len(prompt):], skip_special_tokens=False))
        tools_used.append(entry)
    return completions, decoded, masks, {"calls": calls, "refusals": refusals, "truncated": truncated,
                                         "capped": capped, "tools": tools_used, "isolation": isolation}


def _render(tokenizer, history: list[dict[str, str]], base: list[dict[str, str]], prompt: list[int]) -> list[int]:
    """Re-encode the conversation so tool turns carry real template glue, not invented glue.

    `ROLLOUT_TOOLS` must be the list `rollout_prompt` built the first prompt with, because the
    opening render is checked against those ids: a tool set that differs between the two makes every
    turn a different sequence, and the guard turns that into one clear error instead of a silently
    misaligned mask.
    """
    ids = [int(token) for token in tokenizer.apply_chat_template(
        history, tools=ROLLOUT_TOOLS, tokenize=True, add_generation_prompt=True)]
    if len(history) == len(base) and ids[:len(prompt)] != list(prompt):
        raise ValueError("chat template re-render disagrees with the rollout prompt")
    return ids


def _clip_to_tokens(tokenizer, rendered: str, budget: int) -> str:
    """Shorten `rendered` until it encodes to `budget` tokens or less.

    A tool result is context, so it needs a token budget and not only a character one: the budget
    stops one verbose traceback from eating the window the policy needs to answer with, and it is
    re-measured against the real tokenizer because characters and tokens do not convert into each
    other for the CJK rows in this dataset.
    """
    for _ in range(4):
        if not rendered:
            return ""
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        if len(ids) <= budget:
            return rendered
        rendered = tokenizer.decode(ids[:budget], skip_special_tokens=True)
    return rendered


def _generate(model, tokenizer, ids: list[int], max_new: int, temperature: float, pad_id: int, eos_id: int) -> list[int]:
    torch, *_ = require_ml()
    with torch.no_grad():
        generated = model.generate(input_ids=_ids(torch, list(ids), _device(model)), do_sample=True,
                                  temperature=temperature, max_new_tokens=max_new,
                                  pad_token_id=pad_id, eos_token_id=eos_id)
    return generated[0, len(ids):].tolist()


def _first_call(text: str) -> dict[str, Any] | None:
    """The single call in a turn, if it is one the rollout knows about."""
    calls = parse_generated(text).get("calls") or []
    if len(calls) != 1 or not isinstance(calls[0], dict):
        return None
    name = calls[0].get("name")
    if name != TOOL_NAME and name not in AGENT_TOOL_NAMES:
        return None
    arguments = calls[0].get("arguments")
    return {"name": name, "arguments": arguments if isinstance(arguments, dict) else {}}
