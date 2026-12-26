# Distilled local specialist MVP

Build a small local model that answers a useful class of questions with near-teacher quality and very low latency. Distill a strong teacher into concise direct answers, improve errors through additional data and optional reward training, and optimize the browser runtime. The question type, domain, output format and verifier are selectable. SQL is one existing candidate.

The fixed objective is to achieve accuracy and latency together while reducing recurring hosted inference costs. The project builds expertise in distillation, evaluation, training and local deployment. It does not require a general assistant that answers every possible question.

[Checklist](../mvp-checklist.md) · [Resources](../mvp-resources.md) · [Case reference](../local-specialist-reference.md)

## Objective and acceptance

| Dimension | Requirement |
| --- | --- |
| Question type | Select a useful task through a short feasibility pilot. Support varied wording and cases within its declared capability. Freeze coverage before final data collection. |
| Quality | Final browser model passes ≥90% of primary held-out cases and ≥90% of a separately reported challenge set. Primary success trails independently measured teacher success by at most 3 percentage points. |
| Warm latency | Submit to complete usable answer has median ≤2 s and p95 ≤3 s on the reference device. Include preprocessing, generation, task checks and rendering. |
| Reference device | Apple M2 with 16 GB unified memory, foreground Chrome tab. Pin versions. Repeat on Safari and report its acceptance independently. |
| Cold load | Median ready time ≤90 s across five fresh-cache downloads at 100 Mbps. Record transfer, initialization and shader compilation. |
| Local execution | One direct answer per request, local model worker, no cloud inference or hidden repair on the primary path. Keep all generated tokens in timing. |
| Resources | Target 0.5B–0.8B student, two-week investigation and <US$20 paid GPU compute. Track teacher, review, storage and traffic costs separately. |

These are requirements awaiting evidence. The 90% threshold means correctness for executable tasks or pass against a frozen domain rubric for prose. Report the underlying rubric dimensions alongside the binary success rate. Publish counts, intervals and failure categories. Do not present rubric-based success as exact-match accuracy.

Use an initial 140-case primary test and 40-case challenge set, requiring at least 126 and 36 passes respectively. The challenge set must reflect real variations such as paraphrasing, noisy context, edge cases or unfamiliar names. Finite samples do not establish a population lower bound of 90%. Increase evidence before broader reliability claims.

Every in-scope failure, refusal and timeout stays in the denominator. Record outside-scope behavior and unsupported devices separately. Do not narrow the task after viewing test results. Changes in scope require a new manifest and fresh holdouts.

## Choose the task by evidence

Run up to three candidate pilots using 50 development cases each. No candidate is selected yet. Candidates can include the following.

| Candidate | Example question or output | Quality check |
| --- | --- | --- |
| Educational hints | Give one useful next-step hint for this exercise. | Frozen correctness, relevance, non-disclosure and usefulness rubric, checked by independent domain review. |
| Structured extraction | Extract these dates, amounts or entities into JSON. | Valid schema plus exact or normalized field correctness against reviewed labels. |
| Context-grounded questions | Answer a short question using the supplied passage. | Correctness and support in the passage using reviewed references and a frozen rubric. |
| Text-to-SQL | Answer a data question over a provided schema. | Restricted execution and semantic review against trusted results. |

Compare candidates on usefulness, data availability and rights, label reliability, teacher success, expected output length, browser support, review workload and total cost. Record measured pilot outcomes and why one task is selected. Do not choose based on a fabricated accuracy forecast. If a rubric cannot distinguish good from plausible wrong answers reliably, improve it or choose a more verifiable task.

For the selected task write a task contract covering input fields, required context, output format, task success, allowed actions, ambiguity handling, output length distribution and challenge types. Natural language outputs are allowed. SQL fences and database tables are not shared pipeline requirements.

## Shared pipeline and task interface

Offline flow is teacher → reviewed examples → student distillation → error-focused augmentation → optional reward training → merge → quantize → browser optimization.

Online flow is question and context → task prompt adapter → local model worker → task validation or execution where applicable → complete answer.

Keep task-specific work behind these interfaces.

| Interface | Responsibility |
| --- | --- |
| Dataset and split adapter | Load cases, group equivalent families, create prompts and version train, validation and holdout manifests. |
| Answer contract | Define direct output, formatting, constraints and stop behavior. |
| Verifier or rubric | Evaluate correctness or quality and return scalar reward plus trusted error categories. Keep references private. |
| Browser adapter | Render the answer and perform task-specific validation or bounded execution. |
| Evaluation report | Record primary success, challenge success, teacher gap, latency, costs and failures on the same cases. |

A browser format check cannot establish semantic correctness for arbitrary prose. Final evaluation uses the trusted offline scorer or reviewers. Gold answers, private evaluation inputs and review labels are not shipped with the browser app.

## Distill accuracy into short answers

Select one strong teacher with suitable capabilities and authorized access. GPT-4.1 is a candidate, not a fixed dependency. Select a 0.5B–0.8B student by task pilot and export compatibility. Existing Qwen2.5-Coder-0.5B WebLLM catalog evidence is specific to the SQL candidate. Compare a general instruction model for prose or extraction before choosing.

Use teacher final answers as response-only SFT targets. The teacher may use longer computation offline where supported. The student learns direct outputs without a generated rationale. This is sequence distillation. Logit distillation requires actual teacher distribution access and compatible tokenization.

Start with a 50-proposal yield pilot for the selected task. Initial accepted data allocation is 500 training, 80 validation, 140 primary test and 40 challenge cases. Group duplicates, paraphrases, shared sources and equivalent problem families before splitting. Keep challenge counterparts out of training. Independently review teacher labels. Teacher-generated answers are not automatically ground truth.

Measure the teacher independently on validation and final tests using the same permitted context and task rules. Do not reuse authored reference answers as teacher predictions. For prose, blind reviewers to system identity. Audit 30 cases with two independent reviewers and adjudicate disagreements before scaling the rubric. An LLM judge alone is insufficient evidence of preserved accuracy.

Run a 32-example LoRA pilot, check response-only loss and checkpoint reload, then train one to two epochs. Review training failures and aggregate validation categories. Generate new training families covering weak skills, without copying validation cases. Add verified 500-pair batches up to a provisional 5,000 within time and budget. Stop on plateau or budget exhaustion. There is no assumption that 500 examples guarantee 90%.

## Optional execution or rubric feedback

Use GRPO only when the reward is trustworthy and SFT produces correct samples and mixed rewards. Start with 32 prompts and eight rollouts each. Compare beta 0 and 0.04 under matched budgets if feasible. Keep SFT when reward training does not improve the joint objective.

For executable tasks use the tested task verifier. For prose, reward models or automated rubric scores need calibration against human labels and an audit of possible shortcuts. If quality cannot be scored reliably, use reviewed distillation and error-focused SFT without GRPO.

Optimize correctness before length. Never compensate for a wrong answer with a length reward. Compare concise versions only after validating preserved meaning. Pass@4 can diagnose headroom on validation but does not replace the shipped single-answer result.

Log loss, learning rate, gradient norm, primary success, reward breakdown, mixed-group fraction, entropy, truncation, token rate, memory, elapsed GPU time and spend. Plot validation quality against GPU time and output length. Review at least 30 validation failures and preserve a demonstrated correction and regression check.

## Browser optimization

Choose WebLLM or ONNX Runtime Web based on a real base-model completion, feature support and measured correctness. Pin model, tokenizer, chat template, library, quantization and browser versions.

1. Train direct output and use greedy decoding for the primary path. Disable exposed reasoning modes and stop at the task's defined boundary.
2. Merge the adapter, verify FP16 quality, export 4-bit and remeasure. Keep absolute quality targets mandatory.
3. Compact repeated instructions and context without removing information required for correct answers. Target ≤512 typical input tokens and ≤64 typical output tokens, starting with 1,024 and 96 token limits. Longer legitimate answers require revised limits and the same full-response timing gate.
4. Keep the model resident and use supported KV and stable-prefix caches. Invalidate stale state. Benchmark new questions without answer caching.
5. Profile prefill, decode, CPU fallback, GPU synchronization and readbacks. Apply supported fused attention and graph optimizations. Restrict prompt-logit materialization to required positions where configurable. Verify correctness after each change.
6. Cache versioned shards in supported browser storage. Test interruption, reload and stale-version handling. Run generation and any task execution in workers to keep the UI responsive.

Allocate an initial 150 ms for input preparation, 500 ms for prefill, 2,000 ms for decode, 200 ms for task checks and 150 ms for rendering and transfers. This totals three seconds and is an engineering budget, not measured performance. At 64 tokens, the decode allocation requires 32 tokens/s. Count all output needed for usefulness. Do not measure a partial hint or streamed fragment as a complete answer.

Cancel at the three-second request deadline and record a timeout as a quality and timing failure. Report timeout counts and the proportion both correct and complete within three seconds, so capped times cannot hide unfinished requests.

## Isolation against reward hacking

Keep scorer code, reference outputs, review labels, holdouts and credentials outside the model's execution environment. Return only scalar reward and coarse trusted metrics. Holdouts never enter the training reward service.

If answers include SQL, code, formulas or other executable material, use an OS-isolated worker with bounded time, memory, scratch and output, no network and only permitted read-only task fixtures. Require live canaries for hidden files, denied writes, external access and timeout recovery on the training host. Browser execution has a corresponding task policy and a terminable worker.

For extraction and prose, bound input and output, validate schemas where relevant, and test gaming of the rubric, copied reference markers, unsupported claims and short empty answers. Do not execute answer text merely because it contains code. Fail closed on containment errors and stop training on infrastructure failures.

## Evaluation, cost and delivery

Preregister teacher, untrained student, initial SFT, augmented SFT, optional GRPO, FP16, 4-bit and runtime comparisons. Select on validation, freeze all choices and score final holdouts once. Use 10,000 paired task-family bootstrap resamples for success differences. Claim improvement over base only if its paired 95% interval is positive. Report the measured teacher gap separately.

Evaluate all 180 held-out cases. Time five randomized passes over the 140 primary cases for 700 requests per browser, with separate challenge timings. Preserve errors, lengths, timeouts, stage timings, median, p95 and timely-correct fraction. Group repeated observations by case when estimating uncertainty. Repeat in Safari and record device support.

Compare hosted teacher, hosted specialist where available, and browser specialist at matched task scope. Record decoding and precision differences. Attribute specialization gains separately from runtime gains. For positive GRPO lift report whether quantization retains ≥95% of the FP16 improvement over SFT. That ratio is undefined without positive lift and is secondary to absolute quality.

Report cost per correct useful answer at a stated usage and cache-hit rate. Include teacher generation, review, training, export, hosting, shard downloads, maintenance and any separately evaluated cloud fallback. The primary path has no fallback. Client compute and energy still exist.

Deliver the task contract, data manifests, verifier or rubric, training commands, exports, browser adapter, metrics, raw outputs, timing traces, failure analysis and spend. Demonstrate a small second task using the same pipeline interfaces. Existing SQL probes provide candidate-specific execution evidence only. No task has yet demonstrated the model quality or browser latency objectives.
