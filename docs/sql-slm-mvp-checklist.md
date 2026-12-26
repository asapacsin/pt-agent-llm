# Local text-to-SQL MVP evaluation checklist

**Decision under review.** Use a small Qwen model and a local DuckDB verifier to learn data curation, SFT, GRPO, quantization, and browser inference. Keep the experiment to one database family and one model lineage. Aim for two weeks and less than US$20 in GPU compute. Track actual spend and time by stage.

Hardware, software, cost assumptions, and run metadata are listed in the [resource record](sql-slm-mvp-resources.md).

The repo currently contains the plan for the SQL MVP and the earlier hotel experiment harness. SQL accuracy, data yield, deployment, latency, and training performance all need MVP measurements.

## 1. Prove the verifier and lock the data

- [ ] Build an eight-table synthetic e-commerce database with roughly 300–1,000 populated rows. Version the generator, seed, schema, and database hashes. Create a second schema with legacy-style names and the same underlying data.
- [ ] Require exactly one fenced SQL query. Use a read-only connection and allow a single query over the fixture tables. Disable external access and bound execution time, memory, and result size before scoring teacher or student output.
- [ ] Verify result equality on a hand-checked pilot before generating the full dataset. Cover duplicates, NULLs, numeric types, column order, order-sensitive questions, empty results, and invalid SQL. Compare row multisets by default. Require row order when the question asks for it and use the expected column order unless a task defines a different alignment.
- [ ] Check that the proposed reward gives `0.0` for invalid format or disallowed queries, `0.1` for syntax or binding errors, `0.2` for executable queries with incorrect results, and `1.0` for an exact match. Record timeouts separately and count them as failures. Report evaluation success only for exact matches.
- [ ] Pilot a small batch of teacher-generated candidates before scaling up. Measure accepted pairs per candidate, review time per accepted pair, and cost per accepted pair. Record coverage of filters, joins, aggregates, and ordering, and categorize rejections. Use the measured yield and remaining review time to judge whether collecting 700–800 accepted pairs is feasible.
- [ ] Collect 700–800 accepted question–SQL pairs from the teacher, generating more candidates if needed. Record the model, prompt, settings, and rejection counts. Keep gold SQL that returns 1–50 rows consistently across two executions. Audit a sample for agreement between the question and SQL. Check representative tasks on a second fixture seed to catch queries that agree by coincidence.
- [ ] Freeze 140 clean test tasks and a separate 40-task legacy-schema stress set. Group paraphrases and equivalent questions before splitting. Keep any clean counterparts of stress tasks out of training and validation. Hash the split manifest and reserve a validation set for model selection and error analysis.

### Isolate query execution from reward scoring

- [ ] Run teacher- and model-generated SQL in an OS-isolated DuckDB worker. Give it a read-only copy of the selected fixture, bounded temporary storage, execution limits, and a network-disabled environment. Its interface accepts a candidate query and returns bounded rows or a sanitized error category. Stop automated scoring if the isolation self-check fails.
- [ ] Keep gold SQL, expected rows, held-out manifests, scorer code, and credentials outside the worker. Evaluate gold SQL and compare results in the trusted scorer. Return a scalar reward to the training loop, with a coarse outcome category for trusted logs. Keep held-out data outside the training reward service entirely.
- [ ] Before GRPO, verify the boundary with synthetic canaries. Check that ordinary queries succeed, non-query statements and external access are denied, protected files are unreachable, and an over-limit query is terminated with the next query starting cleanly. Use alternate fixture rows to check that a coincidental match on one dataset does not inflate strict success.

**Gate.** The verifier agrees with the hand-checked pilot. The isolation checks pass, teacher yield and review effort support the dataset target, and the frozen test manifests pass the split audit.

## 2. Establish the baseline and verify the model can ship

- [ ] Start with `Qwen/Qwen2.5-Coder-0.5B-Instruct` as the proposed baseline. Pin the model, tokenizer, chat template, and dependencies. Before committing to training, export the base through either ONNX or WebLLM, generate a completion in the target browser, and confirm DuckDB-WASM returns the expected result for a known query.
- [ ] Record four completions per validation task with fixed generation settings. Report pass@1 from the first completion and pass@4 when any of the four passes, with 95% confidence intervals. Save raw completions and classify failures by output format, SQL error, wrong rows, or resource limit.
- [ ] Use validation to diagnose headroom. If pass@4 is near zero, prioritize SFT and remeasure pass@4 before committing a full GRPO run. Verify that sampled groups contain different rewards before starting the GRPO budget.

**Gate.** Baseline scores are reproducible, and the base model can generate a completion in the chosen browser stack.

## 3. Train and run five preregistered comparisons

- [ ] Run a short LoRA SFT smoke test through TRL, then train for one to two epochs on the teacher data. Apply training loss only to the response, including the SQL fence, and retain the checkpoint and run metadata.
- [ ] Initialize GRPO from the same SFT checkpoint for both KL settings. Use eight samples per prompt for the planned comparison. Log exact-match rate, reward breakdown, fraction of rollout groups with different rewards, output lengths, elapsed GPU time, and cost. Keep evaluation prompts outside the reward data.
- [ ] Write a time-stamped JSONL metric series at a fixed optimizer-step interval. For SFT, log loss and learning rate. For GRPO, log shaped reward alongside strict match rate, reward variation, and truncation. For both, record step time, throughput, peak VRAM, and checkpoints. Evaluate a fixed validation slice at checkpoint intervals and plot strict accuracy against elapsed GPU time. A rising reward curve with flat or falling validation accuracy warrants inspecting the verifier and sampled completions.
- [ ] Write a hypothesis and pass criterion in `EXPERIMENTS.md` before each run and record the result when it finishes.

| Run | Comparison | Evidence to record |
| --- | --- | --- |
| 1 | Base pass@1 and pass@4 | First-try accuracy, best-of-four accuracy, and the failure buckets |
| 2 | SFT vs. base | Paired execution accuracy and change in format and binding errors |
| 3 | SFT + GRPO vs. SFT | Paired exact-match improvement and whether it tracks the reward trend |
| 4 | GRPO `beta=0.0` vs. `beta=0.04` | Accuracy, output diversity, and looping under matched training budgets |
| 5 | FP16 vs. 4-bit | Accuracy on both schemas, format drift, looping, and the retained gain |

- [ ] Review at least 30 raw validation failures. Fix one concrete issue in the data, prompt, or verifier and log which cases demonstrated it and how it was retested.
- [ ] Freeze the checkpoints and selection rule before scoring the held-out sets. In the final evaluation, score the base and trained checkpoints on the same tasks and report exact pass counts, pass@1, pass@4, and paired-bootstrap 95% confidence intervals for score differences. Resample by task family if a set contains related cases. Report clean and legacy-schema results separately and include sample sizes for each SQL skill measured.

**Gate.** The primary held-out comparison is the chosen trained checkpoint against the base on pass@1. Claim improvement when the paired 95% interval has a lower bound above zero. Record an inconclusive or negative result with the same evidence.

## 4. Check quantization and browser parity

- [ ] Merge the chosen adapter and export the 4-bit model with the same tokenizer and chat template. Compare FP16 and 4-bit with the same prompts and decoding settings. On each schema with a positive FP16 GRPO lift over SFT, divide the 4-bit lift over SFT by the FP16 lift over SFT. The target is at least 95% retained lift. Report all three pass rates and any new loops or format failures.
- [ ] Load the model through a Web Worker with WebGPU. Run the SQL on the matching fixture in DuckDB-WASM and apply the same query restrictions. Confirm that a cold tab downloads and caches the model and that a warm reload reuses the cache. Treat downloadable artifacts as public and keep scorer data, held-out gold answers, and service credentials out of the static build.
- [ ] Replay 20 preselected test questions in Chrome and Safari. First replay identical SQL in Python DuckDB and DuckDB-WASM to isolate execution parity. Then run browser inference and record first-try execution scores. Record runtime versions, browser support, and any differences. Keep inference and SQL execution in the tab for the static deployment.
- [ ] Measure cold time to ready and warm request-to-result latency separately. On the same prompts, record time to first token, generation time, DuckDB execution time, end-to-end time, and tokens per second. Report median and p95 with sample counts and timeouts, and record the device, browser, cache state, and connection conditions. Save raw timings so early small samples can be compared on the same test setup.

**Gate.** Record whether 4-bit clears the retention target and whether a cold browser tab can generate and verify a query from end to end. Treat model lift, compression, and browser operation as separate outcomes so each one has its own evidence.

## 5. Demonstrate that the skills transfer

- [ ] Identify the data, prompt, and verifier interfaces that a second task would replace. Smoke-test that swap using a tiny fixture from another domain, such as JSON extraction. Reuse the same training and evaluation entry points.
- [ ] Save the artifacts needed to repeat the work, including seeds, manifests, model revisions, commands, raw outputs, comparison reports, failure notes, and measured GPU spend.

## Decisions to review

- [ ] **Baseline protocol.** Use validation for the initial baseline and reserve the held-out sets for one final comparison that includes the base model. The brief originally proposed scoring the base on the test set before training.
- [ ] **Quantization reference.** Measure retention against SFT-only to isolate the GRPO gain. Also report total improvement over base.
- [ ] **Browser runtime.** Choose ONNX or WebLLM based on the base-model export and WebGPU smoke test. Record the choice before training.
- [ ] **Latency targets.** Use the browser smoke test to choose a reference device and connection. Set a cold-start target and a warm p95 response target before timing the final model. Record those targets as MVP evaluation criteria.
