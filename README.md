# SQL SLM MVP

A learning project for distilling a strong teacher into a 0.5B–0.8B text-to-SQL specialist that runs in a browser. Train concise direct SQL outputs, improve weak operations with verified teacher examples, and optimize 4-bit WebGPU inference. The proposed student is Qwen2.5-Coder-0.5B-Instruct.

The target is ≥90% first-try execution accuracy on the defined clean and legacy tasks, a clean score within three percentage points of the teacher, and warm median latency ≤2 seconds with p95 ≤3 seconds on the reference device. These are requirements awaiting measurements. [Technical specification](docs/specs/distilled-sql-specialist.md)

## MVP plan

1. Distill verified teacher answers. Pilot 50 proposals, validate SQL in an isolated worker and freeze independent tests. Start with 500 training examples and add verified examples for weak operations when validation justifies it.
2. Preserve accuracy with short outputs. Use response-only LoRA SFT and error-focused distillation. Test GRPO when SFT provides usable reward variation. Compare teacher and student predictions against a private trusted scorer.
3. Optimize browser delivery. Profile prefill, decode, caches and GPU transfers, export 4-bit weights, and execute generated SQL with DuckDB-WASM. Require quality and latency to pass together on the final browser build.

## Status

The first local checks passed on the synthetic database. All 20 fixed queries returned the same rows in Python DuckDB and Chromium DuckDB-WASM. A Linux isolation probe also passed. The next step is to validate the scorer and review 50 teacher proposals. Model accuracy, training cost and browser inference remain unmeasured.

The initial investigation targets two weeks and under US$20 in GPU compute. [Evaluation checklist](docs/sql-slm-mvp-checklist.md) · [Resources and reproduction steps](docs/sql-slm-mvp-resources.md) · [Raw measurements](docs/sql-slm-mvp-smoke.json) · [Experiment plan](EXPERIMENTS.md)

The earlier hotel experiment and Macau business research are documented in the project history, which links to the existing Python harness. [Project history](HISTORY.md)
