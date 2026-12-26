# Distilled browser SQL specialist

Build a 0.5B–0.8B text-to-SQL specialist that preserves teacher accuracy on a fixed task scope and returns results in a few seconds using the user's GPU. Use teacher distillation, execution feedback, short outputs, 4-bit weights and measured browser optimization together. This is the technical MVP for learning how to replace recurring hosted inference with a local specialist.

The [Pathion reference](../local-specialist-reference.md) motivates the design. Its reported timings are unverified. The targets below are project requirements, with measurements still pending. [Execution checklist](../sql-slm-mvp-checklist.md) · [Resources](../sql-slm-mvp-resources.md)

## Acceptance contract

| Dimension | Requirement |
| --- | --- |
| Scope | English questions over a fixed eight-table e-commerce schema. Include filters, aggregates, ordering, missing values and joins up to three tables. Keep the legacy-name variant as a separate stress set. Freeze supported operations and difficulty quotas before teacher generation. |
| First-try quality | Final 4-bit browser model reaches ≥90% execution accuracy on 140 clean cases and ≥90% on 40 legacy cases. On clean cases it trails the measured teacher by at most 3 percentage points. All three requirements apply. |
| Warm latency | Submit to rendered rows has median ≤2 seconds and p95 ≤3 seconds on the reference device. Measure the full supported workload, including longer queries, invalid outputs, failures and timeouts. |
| Reference device | Apple M2, 16 GB unified memory, foreground tab. Pin OS and browser builds. Chrome is the primary gate. Repeat the gate on Safari and report its support status independently. |
| Cold startup | Five fresh-cache downloads at 100 Mbps. Median model-ready time ≤90 seconds. Record download, initialization and shader compilation separately. |
| Delivery | Model and SQL execute in browser workers. One candidate per question, with no cloud request or automatic repair on the primary path. Downloaded weights and the synthetic fixture are public assets. |
| Budget | Two-week initial investigation, <US$20 paid GPU compute. Teacher, traffic and storage costs tracked separately. A missed target is a failed release gate and a useful experiment result. |

The accuracy thresholds refer to observed rates. Publish counts and 95% intervals as well. With 140 and 40 cases they do not demonstrate a population accuracy lower bound of 90%. At least 126/140 clean and 36/40 legacy cases must pass. Do not omit abstentions, timeouts, invalid queries or unsupported inputs that fall within the frozen scope. Record out-of-scope behavior separately.

## Offline pipeline

Teacher → verified direct SQL examples → student SFT → error-focused distillation → optional GRPO → merge → 4-bit export → browser profiling and evaluation.

Start with Qwen2.5-Coder-0.5B-Instruct because the current WebLLM catalog contains a compatible base build. Keep 0.5B–0.8B as the intended model class. Pin revisions, tokenizer and chat template before comparison. A larger model requires an explicit experimental comparison against the same browser quality and latency gates.

### Teacher distillation

Use one pinned strong teacher, initially GPT-4.1 if access is available. Give it the schema, question requirements and SQL dialect. Collect the final SQL answer only. Teacher reasoning settings may be used offline where supported. The student target contains no rationale or thinking trace.

Generate candidate question–SQL pairs by difficulty and operator coverage. Validate semantics against the question, run SQL twice for determinism, and check alternate fixtures and deliberate row changes. Prefer concise equivalent SQL after verifying its results. Execution agreement alone cannot establish that the English question was answered correctly.

Begin with 50 proposals to measure rejection rate, review time, prompt tokens and cost. Target 760 accepted tasks initially, split into 500 train, 80 validation, 140 clean test and 40 legacy stress cases. Split by semantic family before paraphrasing. Keep all clean counterparts of stress cases out of training and validation. Keep test questions, answers and errors out of data generation and tuning.

Fine-tune the student with response-only LoRA SFT on schema plus question → one fenced SQL query. This is sequence distillation from teacher outputs. API access does not imply teacher logits are available. Logit distillation is optional future work if a local teacher and compatible tokenization justify it.

Run the teacher independently on validation and final test questions with the same permitted schema context. Do not reuse the reference SQL as a teacher prediction. Fix final decoding settings before scoring. Report teacher failures and errors against the same trusted references.

### Improve accuracy without long inference

Review student training errors and aggregate validation error categories. Ask the teacher for additional training examples covering weak operations and schema confusion, using new question families. Validate and deduplicate them before a second SFT round. Add data in 500-pair batches up to a provisional 5,000 training pairs, stopping on validation plateau, schedule or spending limits. The initial 500 pairs are a pilot, not an assumption that they suffice for 90%.

Keep the 80-case validation set unchanged and use it for model selection. Do not copy its questions into the augmented data. Record every tuning round and reserve frozen tests for the final comparison.

Use GRPO only after SFT produces correct samples and mixed rewards. Train eight rollouts per prompt against the isolated verifier. Compare beta 0 and 0.04 under matched budgets if the remaining budget permits. Score exact correctness separately from shaped format, syntax and execution rewards. Give no reward for a shorter wrong query. First optimize correctness. Only compare length among verified correct outputs and measure any resulting accuracy change.

Deploy one direct answer. Pass@4 diagnoses training headroom and is not the shipped accuracy claim. Keep output fences consistent across training and deployment, stop at the closing fence and record over-generation. Start at a 96-token hard completion cap with a target of ≤64 tokens for typical queries. If required SQL does not fit, raise the cap and remeasure the complete workload.

## Online pipeline

Question → compact schema prompt → WebGPU student worker → format and query checks → DuckDB-WASM worker → rendered rows.

Keep the complete compact schema, keys and relationships in a stable prompt prefix. Target ≤512 input tokens, with a 1,024-token initial limit. Do not drop relevant tables or truncate the question to meet a performance number. If schema selection becomes necessary, score retrieval failures as pipeline failures and compare it with full-schema accuracy.

Use greedy decoding for the primary single-answer path. Disable any exposed reasoning mode, train direct outputs, and count all generated tokens in timing. Do not run best-of-N, a hidden teacher fallback or an unlimited repair loop. Reject invalid, disallowed or ambiguous requests with a clear result state. An executable query is not automatically semantically correct. The deployed tab does not hold gold answers.

### Runtime optimization sequence

1. Run a known base completion in real WebGPU before training. Record actual memory, prefill, decode and supported features. Compare WebLLM with ONNX Runtime Web only if both can run the chosen model correctly.
2. Merge the adapter and verify FP16 output quality. Quantize to 4-bit and measure correctness, model bytes, device memory and timing. Select by the joint acceptance contract.
3. Reuse a resident model and KV cache. Reuse the schema prefix only when supported and when cache invalidation is correct. Clear question-specific state between unrelated requests. Benchmark warm requests with new questions, without an answer cache.
4. Profile graph partitioning, CPU fallback, GPU synchronization and readbacks. Use fused attention and graph optimizations supported by the selected stack. Return only the final prompt-position logits needed for decoding where the stack permits. Verify shapes and output parity. Do not assume a runtime exposes an ONNX-specific setting.
5. Cache versioned model shards in the supported browser storage. Test fresh downloads, warm reloads, stale-version invalidation and interrupted downloads. Initialize model and SQL workers without blocking the UI.
6. Recheck accuracy after each export or optimization. Record the effect separately. Do not claim the reference case's speedup as our result.

Start with a per-request engineering budget of 150 ms for prompt preparation, 500 ms for prefill, 2,000 ms for decode, 200 ms for SQL and 150 ms for rendering and worker transfers. These sum to 3 seconds and are diagnostic allocations, not measured guarantees. At 64 output tokens, 2 seconds of decode requires 32 tokens/s. A 96-token output needs 48 tokens/s for the same allocation. Record actual prompt and output lengths with every latency sample.

Cancel work at the three-second request deadline and record a timeout as an accuracy and latency failure. The SQL worker has a two-second ceiling and must also respect the remaining request deadline. A timeout contributes at least the deadline to the latency series and always counts against the explicit timely-success rate.

## Verification and isolation

Teacher and student SQL run through a parsed single-query policy with permitted tables only. Disable network, extensions and external file access. Execute untrusted SQL in a Linux OS-isolated worker with a read-only fixture, memory and scratch limits, a deadline, and bounded output. Keep the gold SQL, expected rows, scorer and held-out files in the trusted parent. Refuse scoring if isolation fails.

Compare row multisets with duplicates and column positions preserved. Honor order when requested, define numeric tolerances, and test NULLs, ties and empty outputs. Use changed fixture rows to expose constant answers and coincidental matches. A reference query must return 1–50 rows consistently. Resource violations score zero and infrastructure failures stop the run.

In the browser, apply the same query policy, disable external access and terminate and recreate the SQL worker on timeout. The training scorer remains private. The browser's public fixture is not a secure scoring boundary.

## Evidence and experiment selection

Preregister comparisons in EXPERIMENTS.md before runs. Include the untrained student, distilled SFT, error-focused SFT, GRPO if run, selected FP16 model and selected 4-bit browser model. Select on validation, freeze the export and runtime, then evaluate the teacher and selected variants on the locked test sets.

Report paired task-family bootstrap intervals for accuracy differences using 10,000 resamples. Claim a gain over base only when its paired interval is above zero. The teacher gap is a separate measured acceptance check. The final browser model must meet absolute quality and latency targets together. For positive GRPO lift, also report whether quantization retains ≥95% of the FP16 gain over SFT. When there is no positive lift, that ratio is undefined.

Record timestamped loss, learning rate, gradient norm, strict accuracy, shaped rewards, mixed-reward group fraction, entropy, truncation, tokens/s, GPU memory, elapsed time and cost. Plot validation accuracy against GPU time and output length. Investigate rising reward with falling accuracy. Preserve at least 30 reviewed validation failures and one corrected regression.

For final browser quality use the full frozen 180-question set. For timing, run five passes over the 140 clean questions in randomized order, giving 700 requests per browser, plus a separate legacy timing report. Keep repeated observations grouped by task when reporting uncertainty. Report errors, timeouts, median, p95 and the fraction both correct and returned within three seconds. Use measured lengths and task difficulty to show where latency goes. Report browser support failures explicitly.

Compare hosted teacher, same specialist hosted where available, and the browser build. Match task scope and decoding where possible, record precision differences, and distinguish the total system improvement from a runtime-only improvement. Treat unavailable hosted comparisons as missing evidence.

## Cost and delivery

Track teacher generation, accepted-data review, training, quantization, storage, downloads and maintenance. Report hosted cost per correct answer and browser delivery cost per correct answer at stated usage and cache-hit assumptions. Local inference consumes client compute and energy. Keep cloud fallback disabled in the primary benchmark.

Deliver a reproducible generator, isolated verifier, distillation data manifest, SFT and optional GRPO commands, export configuration, browser page, raw outputs, timing traces, cost record and experiment report. The current CPU probes establish only SQL feasibility. Model accuracy, distillation quality and WebGPU latency are still unmeasured.
