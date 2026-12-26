# Spec: adopting training-loop features from minimind

Status: phases 1 and 2 are implemented. The phase 3 options are implemented and off by default; none has been evaluated on Qwen3-4B. The one item deferred to its own spec — multi-turn rollout with tool-output masking — is now specified and implemented in [sandboxed-rollout-execution.md](sandboxed-rollout-execution.md), off behind `sandbox.enabled`.
Source reviewed: [jingyaogong/minimind](https://github.com/jingyaogong/minimind) at commit `6c774d858ac7069e89c45c9968420438df8d0bb8` (Apache-2.0).

## Verdict

minimind is ahead of this repository in **training-loop mechanics**: correct completion masking in RL, checkpoint and resume, learning-rate scheduling, logging, and a KL anchor to the starting policy. Those are worth taking.

It is not ahead overall. It trains a model of about 64M parameters from scratch, and much of its code serves that goal. Our data checks, strict scorer, prefix-verified SFT labels and run metadata are stricter than its equivalents and stay as they are.

The comparison also exposed defects in our own GRPO loop. **Phase 1 fixes them. Do not report a GRPO result produced by code from before phase 1.**

## Defects found in our code (fixed in phase 1)

Line numbers and descriptions refer to commit `a416362`, before the fixes.

The first three were reproduced on CPU with a tiny random Qwen3 model, by running the real `train_grpo` and `load_model` with stubbed data and rewards (torch 2.16, transformers 4.57.6, peft 0.22). The fourth comes from reading the code.

| # | Defect | Evidence |
|---|---|---|
| D1 | **GRPO trains on padding.** Four completions are generated as one batch, so shorter ones are right-padded after EOS. `train.py:257` keeps that padding, and its log-probability enters the loss. `sampled_tokens` is inflated too. | In the repro, 58 of 80 completions carried padding, and 931 of 1,920 trained tokens were padding. The share on Qwen3-4B will differ. |
| D2 | **The PPO clip never acts.** Old log-probabilities are computed just before the update from the same weights, and each rollout is used once. The loss reduces to advantage-weighted log-likelihood, and the extra forward pass is wasted. | The ratio was exactly 1.0 for all 80 completions. |
| D3 | **Gradient checkpointing is off outside first-pass SFT.** `load_model` enables it only when creating a new adapter, so continued SFT, DPO, SimPO and GRPO run without it and need more memory. | Fresh adapter: `True`. Reloaded adapter: `False`. |
| D4 | **Evaluation overwrites the training record.** `evaluate` writes `run_metadata.json` into the same directory as training, which drops the training `metrics`. Evaluating a checkpoint with `--adapter` also writes over the parent run's predictions. | `cli.py`, `evaluate`; `model.py`, `save_metadata`. |

In addition, `batch_size`, `logging_steps` and `save_steps` were set in `configs/experiment.yaml` but no code read them, so there was no step logging and no intermediate checkpoint. Phase 2 added both.

## What to adopt

| Feature | minimind source | Decision |
|---|---|---|
| Mask completions after the first EOS | `train_grpo.py:120-124` | Adopt, phase 1 |
| Per-token loss averaged over completion length | `train_grpo.py:126-137` | Adopt, phase 1 |
| Compute logits only for completion positions | `rollout_engine.py:24-36` | Adopt, phase 1 |
| Atomic checkpoint with optimizer state, and resume | `trainer_utils.py:89-137` | Adopt with changes, phase 2 |
| Cosine schedule with optional warmup | `trainer_utils.py:57-63` | Adopt, phase 2 |
| Step logging and rollout dumps | `train_grpo.py:100-161` | Adopt, to local files, phase 2 |
| KL penalty against the starting policy | `train_grpo.py:97-98, 126-127` | Adopt, phase 3 |
| Partial-credit reward | `train_agent.py:189-237` | Adapt as an ablation, phase 3 |
| CISPO loss | `train_grpo.py:129-131` | Defer: see 3.3 |
| Multi-turn rollout with tool-output masking | `train_agent.py:96-157` | Adopted: see [sandboxed-rollout-execution.md](sandboxed-rollout-execution.md) |

## Phase 1: make the RL loop correct

**1.1 Trim completions.** Add `trim_completion(ids, eos_id) -> list[int]`, which keeps tokens up to and including the first EOS, or everything if there is none. Apply it straight after `generate`, before decoding, scoring, token counting and log-probabilities. Trim by EOS and never by pad ID, because the two can be the same token.

**1.2 Score per token.** Replace `_completion_logprob` with a function that takes one prompt and several completions, right-pads them, passes an attention mask, and returns per-token log-probabilities plus a completion mask. DPO and SimPO use the same function and sum the result, so their losses do not change. The GRPO loss becomes the token mean within each completion, then the mean over the group. The old-policy pass and the clip are removed: with one update per rollout the ratio is always 1, so they had no effect (D2).

This changes GRPO's gradient scale relative to the clipping threshold of 1.0, so earlier GRPO runs are not comparable.

**1.3 Skip prompt logits.** Pass `logits_to_keep` so vocabulary logits are produced only from the last prompt token onward.

**1.4 Restore gradient checkpointing.** Enable it, along with input gradients and k-bit preparation, for every `train=True` load. This alone is not enough: DPO, SimPO and GRPO switch to `model.eval()` to disable dropout, and Transformers checkpoints only in training mode. Run gradient passes in `train()` mode with LoRA dropout set to 0 for those methods, and keep `eval()` for generation.

**1.5 Separate evaluation output.** Write evaluation metadata to `eval_metadata_<split>.json`. When `--adapter` is given, write results beside that adapter.

**Acceptance**

- `trim_completion` tests cover EOS in the middle, no EOS, EOS first, and pad ID equal to EOS ID.
- A completion's log-probability is the same alone and in a padded batch, to within 1e-5 on CPU in float32.
- DPO and SimPO losses on a fixed pair match the current code to within 1e-5.
- With dropout 0, gradients match with checkpointing on and off, and a reloaded adapter reports checkpointing enabled.
- Training metrics survive a later evaluation.

These are covered by `tests/test_training.py`, except the comparison with the old DPO and SimPO code, which was run once: over 16 pairs and 2 epochs, mean losses agreed to within 1e-7 and final adapter weights to within 6e-6. The CUDA 4-bit path has not been run.

## Phase 2: checkpoints, schedule and logs

**2.1 Checkpoint and resume.** Every `save_steps` optimizer steps, write `outputs/<run>/checkpoints/step-<N>/` holding the adapter and trainer state: optimizer, step, epoch, position, the epoch's example order, metric counters, and Python, NumPy, torch and CUDA random states. Write to a temporary directory and rename it when complete. Add `--resume` to the training commands.

Differences from minimind, each deliberate:

- Save random states. minimind does not, so a resumed RL run samples different rollouts.
- Save only at optimizer-step boundaries, so no accumulated gradient is lost.
- Store the example order instead of replaying and skipping batches.
- Refuse to resume if the model revision, training config, dataset hash or starting-adapter hash differs.
- For DPO, save only the policy adapter and reload the frozen reference from the SFT adapter.

A new run refuses to start in a directory that already holds checkpoints, so an old run is never overwritten or resumed by accident.

Keep the newest `save_total_limit` checkpoints, plus any that have been evaluated. Choosing between checkpoints uses the validation split only.

**2.2 Schedule.** Add `lr_schedule: constant | cosine` and `warmup_ratio`. Cosine decays to 10% of the base rate, as in minimind. Total steps must respect `max_steps`. Progress is measured in examples consumed, because skipped GRPO groups make its step count unpredictable. The default stays `constant` until cosine is shown to help on validation.

**2.3 Logging.** Append to `outputs/<run>/train_log.jsonl` every `logging_steps` optimizer steps: step, loss, learning rate, gradient norm, tokens per second and peak memory. GRPO adds mean reward, strict pass rate, mean completion length, truncation rate, KL to the reference (estimated on groups that are trained on, at the cost of one extra forward pass each), and counts of **all-correct, mixed and all-wrong groups by language**. The research review already asks for those group counts, and today only their all-correct plus all-wrong total is saved.

Every `rollout_log_steps`, also write one prompt's completions, parsed calls and rewards to `rollouts.jsonl`. minimind uses SwanLab for tracking. We use local files, because this project runs without network services.

**2.4 Batched SFT.** Make `batch_size` work, padding to the longest row in the batch. Tokens are averaged within each example first, so a batch of 4 gives the same update as 4 accumulated batches of 1. DPO, SimPO and GRPO still take one pair or prompt at a time. Keep raising an error on over-long examples. minimind truncates them silently, which could cut a tool call in half.

**Acceptance**

- On a tiny CPU model, 10 steps straight and 5 steps plus resume give identical adapter weights for SFT, DPO and GRPO.
- Killing a run during a save leaves the previous checkpoint loadable.
- Resuming with a changed dataset fails with a clear message.
- Every key in `experiment.yaml` under `training` is read by code or removed.

These are covered by `tests/test_training.py`. With the default schedule and `batch_size: 1`, SFT, DPO and SimPO were also compared once with the phase 1 code, and the final adapter weights were identical. Exact resume was shown on CPU; some CUDA operations are not deterministic, so small differences are possible there.

## Phase 3: GRPO experiments

Each item is a config option, off by default, to be compared with phase 1 GRPO using the same data, seed and compute budget.

**3.1 KL anchor.** Add `grpo_kl_beta` (minimind uses 0.1). With `d = ref_logp - logp` per token, add `beta * (exp(d) - d - 1)` to the loss. Reuse the frozen `sft_reference` adapter that DPO already sets up, rather than loading a second model as minimind does. This matters here because GRPO sees only prompts that need a call, so nothing in its reward stops it drifting toward calling on no-call requests. The penalty is measured on those same call prompts, so it limits that drift only indirectly; the false-call check below is still needed.

**3.2 Graded reward.** Add `grpo_reward: strict | graded`. With strict 0/1 rewards, a group that is all right or all wrong teaches nothing. Graded reward separates the all-wrong groups:

| Outcome | Reward |
|---|---|
| Passes `score_prediction` | 1.0 |
| One well-formed `search_hotel` call that fails | 0.125 per exactly correct field, minus 0.125 per extra key, minimum 0 |
| No call, several calls, wrong tool or malformed | 0 |

A failed call can score at most 0.375. `score_prediction` is unchanged and remains the only evaluation metric. Do not copy minimind's rewards for text length, thinking length, or finding the answer as a substring; those can be gamed and do not measure this task.

Groups with identical rewards are still skipped. Known risk: group normalization discards absolute size, so in an all-wrong group the least-wrong call is reinforced as strongly as a correct one would be. That is why strict stays the default.

**3.3 Rollout reuse.** Add `grpo_update_epochs`, default 1. At 1, keep the phase 1 loss. Above 1, restore the clipped loss, this time per token: collect one accumulation window of prompts, store its log-probabilities, and take that many optimizer steps on it. The first pass supplies the old log-probabilities, so no extra forward is needed. Checkpoints are written only between windows. With `max_steps` set, reuse means fewer prompts are sampled for the same number of updates.

**CISPO is deferred.** At a ratio of 1 its gradient equals GRPO's, so adding it now would change nothing. minimind's default in-process engine has the same property, since it samples from the live weights. Revisit only if logs from runs with `grpo_update_epochs > 1` show the clip is often active; `train_log.jsonl` reports this as `clip_fraction`.

**Acceptance**

The first two are covered by the test suite. The third needs a GPU and the independent datasets.

- KL is 0 at the first step and positive after an update.
- Tests cover every row of the reward table, and assert that no failing call scores as high as a passing one.
- A variant is adopted only if it improves strict pt-PT validation accuracy without raising the false-call rate on validation controls. The test split is not used.

## What not to copy

| minimind part | Reason |
|---|---|
| Pretraining, tokenizer training, MoE, custom model and LoRA | We fine-tune Qwen3-4B with PEFT. |
| PPO | Adds a critic for a task whose answer can be checked exactly. |
| General reward model | Unvalidated for pt-PT replies, and adds memory. Controls stay out of GRPO until a reply judge is validated. |
| SGLang rollout server | Conflicts with the project's in-process, no-port design. |
| Multi-GPU support | The target is one RTX 4090 or 5090. |
| SFT label search, tool-call parser | Ours verifies the prompt prefix and rejects malformed calls; minimind's parser skips them. |
| Distillation | No teacher or data-provenance decision has been made. |

## Later: multi-turn agent training

`train_agent.py` is the most relevant part of minimind if the project moves on to booking, tool errors and recovery. The ideas to reuse were keeping sampled token IDs across turns instead of re-tokenizing them, masking tool output out of the loss, penalizing unfinished episodes, and capping turns. Three of the four are in place — IDs are kept across turns, observations are masked out of the gradient, and turns are capped by `sandbox.max_tool_steps` — and execution is isolated rather than simulated: see [sandboxed-rollout-execution.md](sandboxed-rollout-execution.md), which replaces the local simulator with a sandbox and a trusted reward daemon. Unfinished episodes get no separate penalty term; truncation is reported as `truncation_rate`, and an episode that never calls `search_hotel` earns reward 0, which is what the strict reward already gave it.

Still open before an agentic result can be reported: the tools are only shell and file access, so nothing exercises a booking flow that fails and recovers; `eval/` defines a single-turn contract, so no multi-turn outcome is scorable yet; and nothing has been measured with `sandbox.enabled: true` on Linux.

## Order and licensing

Ship each phase as its own pull request, in order. Phase 1 is required before any scored GRPO run. Phase 2 can be used by every method. Phase 3 needs GPU time and the independent datasets, which do not exist yet.

Reimplement these features to fit our code. If any minimind code is copied closely, keep its Apache-2.0 notice, state the changes, and record the source commit. This repository has no license file, which should be settled before copying code verbatim.

## Limits of this review

minimind was read, not trained, and no quality gain from it is claimed for this task. Its published GRPO curves use a different model, data and reward. Memory and speed effects on Qwen3-4B are unmeasured.
