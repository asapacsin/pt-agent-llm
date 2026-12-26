# Local specialist MVP checklist

Use the [specification](specs/distilled-local-specialist.md) to choose a suitable task and distill a small model that meets quality and latency requirements together. SQL is an existing candidate with execution probes. [Resources](mvp-resources.md) · [Experiment plan](../EXPERIMENTS.md)

## 1. Select the task while keeping the objective fixed

- [ ] Pilot up to three candidates with 50 development cases each. Consider hints, structured extraction, context-grounded answers or SQL. Record usefulness, teacher success, label reliability, data access, output length, review time, browser feasibility and cost.
- [ ] Select the task from recorded evidence. Write its input, output, allowed context, quality measure, ambiguity handling and difficulty coverage in a task contract.
- [ ] Freeze varied wording, edge cases and realistic challenge types. Group paraphrases, source documents and equivalent problems before splitting. Do not narrow coverage after seeing held-out results.
- [ ] Pin the teacher, a suitable 0.5B–0.8B student, tokenizer, template and decoding. Demonstrate a base completion in actual WebGPU before training.
- [ ] Record the joint gate. Final browser success must be ≥90% on primary and challenge tests, with primary success within 3 percentage points of the independently measured teacher. Warm full-response median must be ≤2 s and p95 ≤3 s on the reference M2 device.
- [ ] Define exact correctness for executable tasks or a frozen domain rubric for prose. Report rubric components, counts, intervals and failures. Retain in-scope refusals and timeouts in the denominator.

## 2. Establish trustworthy labels and evaluation

- [ ] Review 50 teacher proposals for meaning and correctness. Record yield, duplicate rate, rejection categories, teacher tokens, review effort and total cost per accepted pair.
- [ ] For prose, blind evaluation to system identity, double-review 30 cases and adjudicate disagreements. Calibrate automated rubric scores against reviewed labels. Do not use the teacher's own judgment as the sole quality evidence.
- [ ] For executable or structured tasks, test the verifier on at least 20 positive and negative cases including malformed, plausible wrong and boundary outputs. Define normalization and numeric tolerances where applicable.
- [ ] Initially collect 760 accepted cases split into 500 training, 80 validation, 140 primary test and 40 challenge cases. Reserve challenge counterparts and keep test content out of generation and tuning.
- [ ] Hash manifests, fixtures or source context, rubrics and references. Preregister comparisons and analysis before training. Keep evaluation references outside the browser build.
- [ ] Score independent teacher predictions against trusted references. Never substitute authored gold answers for teacher predictions.

## 3. Distill and improve accuracy

- [ ] Train concise final answers with response-only LoRA SFT. Do not require SQL or structured output unless the selected task needs it.
- [ ] Run a 32-example pilot, verify loss masking, checkpoint reload and truncation, then train one to two epochs.
- [ ] Compare student and teacher success, failures, length and latency on validation. Inspect weak skills and request new teacher examples from distinct training families.
- [ ] Add verified 500-pair augmentation rounds up to a provisional 5,000 within the budget. Keep validation unchanged and stop on plateau or exhausted resources.
- [ ] Review at least 30 raw validation failures, fix one demonstrated problem and retain its regression check.
- [ ] Use GRPO only after SFT provides correct samples, mixed rewards and a trustworthy scorer. Pilot 32 prompts with eight rollouts. Compare beta 0 and 0.04 if resources permit. Record skipped runs and reasons.
- [ ] Prioritize correctness in rewards. Do not reward brevity for wrong answers. Keep sampled pass@4 as a separate headroom diagnostic.
- [ ] Log loss, learning rate, gradient norm, task success, rewards, mixed groups, entropy, lengths, truncation, tokens/s, memory, GPU time and spend. Plot validation quality against time and inspect reward divergence.

## 4. Isolate scoring and executable outputs

- [ ] Keep scorer code, references, review labels, credentials and holdouts outside the worker and training reward inputs. Return scalar rewards and coarse trusted metrics.
- [ ] For executable answers, isolate execution at OS level with no network, read-only permitted fixtures, memory and scratch bounds, deadline and bounded output.
- [ ] Test hidden-file and credential canaries, denied writes, external access, timeouts and clean recovery on the actual training host. Stop scoring if containment or infrastructure fails.
- [ ] For prose and extraction, test rubric gaming, copied markers, unsupported claims and empty outputs. Validate schemas where applicable. Do not execute generated code unless the task explicitly calls for it.
- [ ] Apply corresponding task restrictions in the browser and terminate its execution worker on timeout.

## 5. Optimize complete browser responses

- [ ] Select WebLLM or ONNX Runtime Web using actual model compatibility, correctness and timing. Pin all runtime and export versions.
- [ ] Verify merged FP16 quality, export 4-bit and remeasure the same cases. Investigate new loops, output drift and accuracy loss.
- [ ] Use one greedy direct answer with task-specific stopping. Start with typical targets of ≤512 input and ≤64 output tokens, and initial limits of 1,024 and 96. Preserve information and answer usefulness when changing limits.
- [ ] Keep the model resident, use supported KV and stable-prefix caching, invalidate stale state and benchmark new questions without answer caching.
- [ ] Profile prefill, decode, CPU fallback, synchronization, GPU readbacks and worker transfers. Apply supported graph, attention and logits optimizations one at a time with quality checks.
- [ ] Test versioned shard caching, cold download, warm reload, interrupted transfer and cache invalidation. Keep generation and task execution off the UI thread.
- [ ] Enforce a three-second complete-response deadline. Count unfinished requests as quality and timing failures. Report timely-correct fraction to expose deadline misses.
- [ ] Record prompt preparation, prefill, decode, task checks and rendering against provisional budgets of 150/500/2,000/200/150 ms.

## 6. Demonstrate the objective on the final build

- [ ] Freeze model, task, runtime, prompts, rubric and decoding before final tests. Run independent teacher and selected student variants on all 180 held-out cases.
- [ ] Require ≥126/140 primary and ≥36/40 challenge passes, plus the primary teacher-gap requirement. Publish counts, 95% intervals, difficulty results and failure categories.
- [ ] Bootstrap paired task-family success differences 10,000 times. Require a positive interval to claim improvement over base. Report negative or inconclusive results.
- [ ] For positive GRPO lift, report whether 4-bit retains ≥95% of the FP16 gain over SFT. Mark undefined ratios when lift is absent. Absolute quality gates still apply.
- [ ] Run five randomized passes over 140 primary cases, 700 requests per browser, plus challenge timing. Save raw complete-response times, token lengths, errors and timeouts. Group repeated observations by task for uncertainty.
- [ ] Require warm median ≤2 s and p95 ≤3 s in Chrome. Repeat independently in Safari. Measure five fresh-cache starts at 100 Mbps and require median ≤90 s.
- [ ] Compare hosted teacher, same specialist hosted where available, and local browser results. Document missing evidence and precision or decoding differences.
- [ ] Verify zero cloud inference calls on the primary path. Report cost per correct useful answer including teacher data, review, training, export, downloads, hosting and maintenance.
- [ ] Deliver reproducible commands, hashes, manifests, exports, metrics, timing traces, review notes and invoices. Smoke-test a second task through the shared adapters.

## Existing candidate-specific evidence

- [x] SQL fixtures have eight tables, 865 rows, two seeds and clean and legacy variants with hashes.
- [x] A targeted row change exposed a constant-answer shortcut that passed both original SQL seeds.
- [x] Outer-host Bubblewrap passed SQL isolation and timeout recovery checks. Nested namespace creation was denied.
- [x] Twenty fixed SQL probes matched Python DuckDB and Chromium DuckDB-WASM. Warm SQL median was 1.6 ms, with p95 values of 5.1 and 10.1 ms across two runs.

The [saved evidence](sql-slm-mvp-smoke.json) establishes SQL execution feasibility only. Task selection, teacher quality, trained-model success and browser inference latency remain unmeasured.
