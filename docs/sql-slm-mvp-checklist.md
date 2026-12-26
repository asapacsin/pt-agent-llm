# Distilled SQL specialist checklist

Build the [specified specialist](specs/distilled-sql-specialist.md) through teacher distillation, error-focused training, short direct outputs and browser optimization. The release requires high accuracy and low latency together. [Resources](sql-slm-mvp-resources.md) · [Existing SQL measurements](sql-slm-mvp-smoke.json)

## 1. Freeze the acceptance contract

- [ ] Freeze English task scope, difficulty quotas, schema versions and allowed operations. Include missing values, ordering, aggregation and joins up to three tables. Prevent semantic family overlap between splits.
- [ ] Pin a 0.5B–0.8B student, teacher revision, tokenizers, templates and decoding. Start with Qwen2.5-Coder-0.5B-Instruct and evaluate export compatibility before training.
- [ ] Record the joint gate. The final browser model must reach ≥90% first-try execution accuracy on clean and legacy sets, remain within 3 percentage points of teacher clean accuracy, and deliver warm median ≤2 s and p95 ≤3 s on the reference M2 device. Publish raw counts and intervals.
- [ ] Freeze 140 clean tests and 40 legacy tests, including withheld clean counterparts. Reserve 80 validation cases. Do not inspect held-out outputs during tuning.
- [ ] Preregister baseline, distillation, augmentation, optional GRPO, quantization and runtime comparisons in EXPERIMENTS.md. Keep the two-week investigation and <US$20 GPU target visible. Record actual costs separately.

## 2. Finish the trusted verifier

- [x] Build eight-table, 865-row development fixtures for seeds 17 and 29, with clean and legacy names. Record hashes and stable fixed-query results.
- [x] Expose a shortcut. Both seeds had 19 unknown shipment delays. SELECT 19 passed both, while a targeted row change produced the correct count of 18.
- [x] Confirm outer-host Bubblewrap execution, hidden repo and canary, denied writes and external reads, a long-query timeout and fresh-child recovery. Nested namespace creation was denied. Repeat on the training host.
- [ ] Parse exactly one fenced query over permitted tables. Reject extra output, multiple statements, metadata, external scans, extensions and configuration changes.
- [ ] Mount only runtime and read-only fixture. Disable network and external access. Limit memory to 1 GiB, SQL to 2 s, output to 50 rows and 64 KiB, and bound scratch space. Keep expected rows, gold SQL, credentials and scorer outside the worker.
- [ ] Pass at least 20 hand-checked positive and negative comparator cases covering duplicates, NULLs, ties, column order, requested row order, numeric tolerance, empty results and invalid SQL.
- [ ] Test reward boundaries. Invalid format, policy violations and limits receive 0.0, syntax or binding errors 0.1, executable wrong answers 0.2 and exact matches 1.0. Require agreement across assigned fixtures. Stop on infrastructure failures.
- [ ] Mirror policy in DuckDB-WASM. Terminate and recreate its worker on deadline. Keep gold answers outside the deployed tab.

## 3. Distill teacher accuracy into direct SQL

- [ ] Generate 50 teacher proposals across the frozen difficulty quotas. Require semantic review, deterministic reference execution and targeted fixture checks. Record yield, review minutes, token usage, rejections and cost.
- [ ] Create 760 accepted initial pairs, allocated as 500 training, 80 validation, 140 clean test and 40 legacy test. Split semantic families before paraphrasing. Exclude development probes from scored sets.
- [ ] Store only concise final SQL as student targets. Keep the fenced output format consistent. Record teacher prompts and settings. Treat this as sequence distillation. Teacher logits are optional and require actual access.
- [ ] Run a 32-example LoRA SFT pilot with response-only loss. Check reload and truncation. Train one to two epochs and measure validation execution accuracy, format errors and output length.
- [ ] Measure independent teacher predictions on validation against trusted gold. Compare the teacher and student on the same cases and permitted context.
- [ ] Review student training failures and validation error categories. Generate new training families targeting weak operations. Do not copy validation questions. Add verified 500-pair batches, up to a provisional 5,000 training pairs within budget.
- [ ] Compare initial and augmented SFT on unchanged validation. Stop adding data on plateau or budget exhaustion. Keep the strongest checkpoint satisfying the measured browser constraints.

## 4. Apply execution feedback when it helps

- [ ] Run a 32-prompt GRPO pilot only if the SFT student produces correct samples and varying rewards. Use eight rollouts per prompt. On one GPU with TRL 0.25.1, batch 4 and accumulation 2 satisfy the default eight-generation grouping.
- [ ] Compare beta 0 and 0.04 with the same SFT checkpoint and rollout budget if resources allow. Record skipped experiments and reasons. Retain SFT when GRPO fails to improve the joint objective.
- [ ] Reward correctness first. Never reward shorter wrong SQL. Compare compactness only among verified correct candidates and recheck accuracy.
- [ ] Log every pilot step, then every 10 optimizer steps. Include loss, learning rate, gradient norm, strict accuracy, reward distribution, mixed-group fraction, entropy, KL when enabled, length, truncation, tokens/s, VRAM, elapsed time and spend.
- [ ] Plot validation accuracy and shaped reward against GPU time. Inspect divergence. Review at least 30 raw validation failures, correct one demonstrated issue and retain its regression check.

## 5. Optimize the actual browser path

- [ ] Demonstrate a real WebGPU base completion and profile it before training. Record device, runtime, GPU features, memory, prompt length and decode length.
- [ ] Merge the chosen adapter, measure FP16 accuracy, export 4-bit and remeasure. Track any new loops, formatting errors or numeric differences.
- [ ] Use one greedy direct SQL candidate, with no thinking output or automatic repair. Start with ≤512 typical input tokens and ≤64 typical output tokens, with 1,024 and 96 initial hard limits. Preserve all required schema context and raise limits if necessary, then repeat timing.
- [ ] Keep the model resident, use KV cache and test supported schema-prefix reuse. Invalidate caches correctly. Benchmark new questions without an answer cache.
- [ ] Profile prefill, decode, CPU fallback, GPU synchronization, logits readback and worker transfers. Apply supported graph and attention optimizations. Verify final-position logits behavior where configurable. Check accuracy after every change.
- [x] Establish fixed-query parity. All 20 development queries matched Python DuckDB and DuckDB-WASM in Chromium after Arrow integer-sum conversion.
- [ ] Cache versioned shards, test cold load and warm reload, interrupted downloads and stale-version invalidation. Keep model and SQL work off the UI thread.
- [ ] Enforce a 3 s total request deadline. SQL gets at most 2 s and the remaining request time. Record timeouts as quality and latency failures. Record unsupported devices separately.

## 6. Prove quality, speed and economics together

- [ ] Freeze the selected checkpoint, quantization, runtime, prompts, decoding and analysis before final evaluation. Run independent teacher and student predictions on all 180 held-out cases.
- [ ] Require ≥126/140 clean and ≥36/40 legacy correct results, plus the clean teacher-gap gate. Count in-scope refusals, invalid queries and timeouts as failures. Report by difficulty and schema with confidence intervals.
- [ ] Bootstrap paired task-family differences 10,000 times. Require an interval above zero to claim improvement over base. Report negative or inconclusive comparisons.
- [ ] When GRPO improves over SFT, report whether 4-bit retains ≥95% of the positive FP16 GRPO gain on each schema. Report the ratio as undefined when there is no positive gain. Also enforce the absolute accuracy gates.
- [ ] Run five randomized timing passes over 140 clean questions, 700 requests per browser. Report legacy timing separately. Record all raw latencies, errors and timeouts and the fraction both correct and returned within 3 s. Group repeated observations by task for uncertainty estimates.
- [ ] Require warm median ≤2 s and p95 ≤3 s in primary Chrome. Repeat in Safari and record whether it independently passes. Measure five cold starts at 100 Mbps and require median ≤90 s.
- [ ] Attribute time to prompt preparation, prefill, decode, SQL and rendering. Investigate misses against the provisional 150/500/2,000/200/150 ms stage allocations.
- [ ] Compare hosted teacher, same specialist hosted where available, and browser inference. Match scope and record precision and decoding differences. Record missing comparisons honestly.
- [ ] Verify zero cloud inference calls on the primary browser path. Calculate total cost per correct answer including teacher data, training, downloads, hosting, maintenance and any separately evaluated fallback.
- [ ] Save commands, package locks, model and fixture hashes, manifests, raw completions, metric series, timing traces and spend. Demonstrate a small JSON-extraction verifier swap after the SQL gates.

Current evidence covers development SQL only. Native queries and browser SQL work. No trained SQL model, teacher accuracy measurement or WebGPU inference timing exists yet. All unchecked requirements remain unmeasured.
