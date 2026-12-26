# Local specialist resource record

[Specification](specs/distilled-local-specialist.md) · [Checklist](mvp-checklist.md)

The task remains selectable. Match resources to the selected question type and evaluation method. SQL-specific dependencies are optional unless SQL is selected. The target is ≥90% primary and challenge success, primary success within 3 percentage points of the teacher, warm median ≤2 s and p95 ≤3 s on the same final browser build.

No paid GPU, teacher API or hosting spend was incurred in the recorded readiness review. No GPU has been booked. This record supplies planning assumptions and earlier measurements, not a training quote.

## Shared resources

| Resource | Initial plan | What to record |
| --- | --- | --- |
| Task data | Up to three candidate pilots of 50 development cases, then one selected task. Start with 500 training, 80 validation, 140 primary and 40 challenge cases. | Data access and rights, source and family grouping, coverage, privacy, teacher yield, reviewed labels, split hashes and costs. |
| Teacher | A capable pinned teacher suited to the task. GPT-4.1 is one candidate if access is available. | Generation settings, tokens, independent predictions, semantic review, mistakes and cost per accepted pair. |
| Reviewer or verifier | Domain review and a frozen rubric for prose. Tested exact or normalized checks for structured and executable outputs. | Reviewer effort, double review of 30 prose cases, disagreements, adjudication, verifier negative tests and shortcut audits. |
| Student | A 0.5B–0.8B instruction model that exports correctly. Choose by pilot quality and browser support. | Model and tokenizer revisions, template, license, quality, context limits, model bytes and memory. Existing Qwen Coder evidence only establishes a SQL candidate. |
| Training | One Linux NVIDIA GPU with 24 GB VRAM as the initial fit target, ≥16 GB host RAM, ≥4 vCPUs and 40 GB disk. An available H200 can run the same pilot. | Actual driver, namespaces, peak VRAM, step time, rollout throughput, package lock, checkpoint reload and billed time. |
| Runtime | WebLLM or ONNX Runtime Web selected through real model tests. Apple M2 with 16 GB unified memory is the reference device. | Browser and OS builds, supported GPU features, cold and warm cache, prefill, decode, complete-response latency and quality. Test Chrome and Safari independently. |
| Isolation | Trusted private scorer. Linux OS isolation for generated SQL, code or formulas that must be executed. | Allowed mounts, denied network, canaries, memory, scratch, output bounds, timeout and recovery. Prose does not require executing answer text. |
| Delivery and evidence | HTTPS static app, versioned shard hosting, private artifact storage and timestamped JSONL metrics. | License terms, transfer bytes, cache hits, hosting limits, maintenance, raw outcomes, timing traces, checkpoints, invoices and hashes. |

## Task-specific additions

| Candidate | Additional resources |
| --- | --- |
| Educational hints | Exercises with correct solutions, a rubric for correctness and useful next steps, a reviewer who can detect answer leakage or misleading hints. |
| Structured extraction | Reviewed field labels, JSON schema, normalization rules, exact and partial-field metrics. |
| Context-grounded answers | Authorized passages, reviewed answers and evidence spans, checks for unsupported claims and context changes. |
| SQL | Seeded database fixtures, DuckDB, DuckDB-WASM, restricted execution and question–SQL semantic review. Existing probes can be reused. |

Data and teacher access are still needed. No trained candidate has been evaluated. Verify browser weight access and actual WebGPU before paying for a full run.

## Workload and budget

Measure yield and review time on the 50-proposal selected-task pilot. For 760 accepted pairs, 80% acceptance needs 950 proposals, 60% needs 1,267 and 40% needs 1,900. At one minute per proposal that is roughly 16, 21 or 32 reviewer-hours. Prose adjudication may take longer. Add the cost of candidate pilots and at least 30 student failure reviews.

Permit 500-pair training augmentation rounds up to a provisional 5,000 if validation improves. With validation and holdouts that becomes 5,260 accepted pairs. At 60% yield this requires about 8,767 proposals and 146 review-hours at one minute each. Measure before expanding. The initial data volume does not guarantee the target.

Core training is sequence distillation and error-focused SFT. GRPO is optional. With 500 prompts, eight samples and two arms, one pass produces 8,000 rollouts. At the diagnostic training cap of 256 tokens that is up to 2,048,000 generated tokens. Prose rewards may also need expensive review or scoring, so include that overhead.

The primary final test needs 180 answers per selected variant and 180 independent teacher predictions. Multi-sample diagnostics stay separate. Browser timing needs 700 primary requests per browser plus challenge timing. Review all final prose answers against the frozen rubric.

Plan ≤US$18 of GPU charges to leave room below US$20. Hypothetical rates of US$0.50, US$1 or US$2 per hour permit 36, 18 or 9 billed hours. These are arithmetic scenarios. Obtain the actual rate and billing minimum. Include setup, idle time, evaluation and export. Project from a measured 32-example SFT and 32-prompt GRPO pilot. Previous H200 time estimates were unbenchmarked.

Track teacher tokens, reviewers, storage and traffic separately. Estimate total cost per correct useful answer at a stated request volume. A planned 350–600 MB 4-bit download takes 28–48 seconds at 100 Mbps ideally and transfers 35–60 GB over 100 uncached loads. Actual export size must be measured.

## Candidate software stack

A Linux Python 3.12 dry run previously resolved torch 2.9.1, transformers 4.57.3, peft 0.18.0, trl 0.25.1, accelerate 1.12.0 and datasets 4.4.1. This is a candidate stack, not a validated training environment. Match PyTorch to the CUDA driver and lock the full environment after testing.

TRL 0.25.1 requires complete generation groups. On one GPU, batch 4 with accumulation 2 supplies eight generations under its default schedule. Output lengths, loss masking and stopping must match the selected task. Record any diagnostic settings that differ from deployment.

## Existing SQL-only measurements

On 2026-12-26 the workspace had Python 3.12.14, three visible logical CPUs with a two-CPU quota, an 8 GiB memory limit and 7.1 GiB free disk after probe setup. No CUDA GPU was available. Chromium exposed WebGPU but returned no adapter. A model-host request was denied by the proxy.

DuckDB 1.4.5 executed fixed probes against eight-table, 865-row fixtures with seeds 17 and 29 and legacy-name equivalents. Each clean database was 2,371,584 bytes. Twenty queries matched DuckDB-WASM package 1.32.0, engine v1.4.3, in headless Chromium 156.0.8078.79. Across two 100-call timing runs, warm SQL median was 1.6 ms and p95 was 5.1 and 10.1 ms. These exclude model inference.

Bubblewrap 0.12.0 passed the outer-host isolated SQL probe and failed nested namespace creation. Five fresh children took 81–149 ms including startup, access checks and one count query. The existing WebLLM 0.2.89 catalog lists Qwen2.5-Coder-0.5B-Instruct-q4f16_1-MLC with 944.62 MB estimated VRAM and a 4,096-token context. No model completion was measured.

[Recorded hashes and timings](sql-slm-mvp-smoke.json) · [SQL probes](../scripts/check_sql_mvp.py) · [Browser probe](../scripts/check_sql_browser.py)

## Reproduce the optional SQL checks

Run from the repository root with Python 3.12. The optional browser probe uses an installed Chromium or Playwright's Chromium. Node and npm are needed for the local bundle. Use a Linux host with Bubblewrap for the isolation probe. The probes accept only fixed development SQL and create temporary databases.

```sh
scratch=$(mktemp -d)
python -m venv "$scratch/venv"
"$scratch/venv/bin/python" -m pip install duckdb==1.4.5 playwright==1.62.0
"$scratch/venv/bin/python" -m scripts.check_sql_mvp
"$scratch/venv/bin/python" -m scripts.check_sql_mvp --isolation
npm install --prefix "$scratch" --no-save --ignore-scripts --no-audit --no-fund \
  @duckdb/duckdb-wasm@1.32.0 esbuild@0.25.12
"$scratch/venv/bin/python" -m scripts.check_sql_mvp --browser "$scratch/node_modules"
```

The [browser probe](../scripts/check_sql_browser.py) serves local assets through Playwright interception. It does one parity pass, then five timed passes. It reports WebGPU availability separately. A skipped probe supplies no evidence. Failure to create a namespace must block untrusted execution. The saved report combines separate isolation and browser runs whose database hashes matched.

A clean-environment rerun reproduced the hashes, isolation result and 20/20 browser matches. The median stayed at 1.6 ms and p95 rose to 10.1 ms. These shared-host timings are a feasibility check. Use the reference device for the latency decision.

For every model run retain the UTC timestamp, run ID, Git revision, command, seeds, package lock, GPU and driver, model and tokenizer hashes, template, decoding settings, fixture and split hashes, raw outcomes, metric file, checkpoint location, wall time and invoice. Record the hypothesis and outcome in `EXPERIMENTS.md`.
