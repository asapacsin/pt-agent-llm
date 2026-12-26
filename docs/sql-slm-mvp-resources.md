# SQL MVP resource record

[Evaluation checklist](sql-slm-mvp-checklist.md) · [Raw measurements and hashes](sql-slm-mvp-smoke.json)

Use the [local specialist reference](local-specialist-reference.md) to compare hosted inference costs with browser delivery costs at matched quality. Include uncached downloads, fallback requests, device coverage and maintenance when estimating savings.

**Current spend on this review** — US$0 in paid GPU time, teacher calls and hosting. No GPU has been booked. The CPU workstation can support verifier development. A teacher, model access, a GPU host and a WebGPU test device are still needed.

## Measured inventory · 2026-12-26

| Resource | Verified here | Constraint |
| --- | --- | --- |
| CPU and disk | Linux x86-64, Python 3.12.14, 3 visible logical CPUs, **2 CPU quota**, **8 GiB memory limit**, 7.1 GiB free after setup | No CUDA device or GPU available to Chromium. Use a separate training host. |
| SQL fixture | [Generator and fixed probes](../scripts/check_sql_mvp.py), DuckDB 1.4.5, seeds 17 and 29. Each clean file was 2,371,584 bytes. | The 20 probes are development controls. There are zero reviewed SQL training or evaluation pairs. |
| Isolation | [Bubblewrap](https://github.com/containers/bubblewrap) 0.12.0 and the [existing supervisor](../pt_agent/sandbox.py). The outer host passed the namespace check. The nested sandbox stopped on a read-only UID map. | The two-second SQL timeout fired. Five subsequent child processes took 81–149 ms each, median 93 ms, including startup, access checks and a count query. This is a small sample, and the production worker is still missing. |
| Browser SQL | Node 24.22.3, npm 11.19.1, esbuild 0.25.12, Playwright 1.62.0, headless Chromium 156.0.8078.79. [DuckDB-WASM](https://duckdb.org/docs/stable/clients/wasm/overview) package 1.32.0 reported engine v1.4.3. | 20/20 probes matched native 1.4.5 on clean seed 17. Five more rounds gave median 1.6 ms and nearest-rank p95 5.1 ms over 100 warm calls. Timings cover the worker query through result delivery. |
| Model access | [WebLLM 0.2.89](https://www.npmjs.com/package/@mlc-ai/web-llm/v/0.2.89) lists `Qwen2.5-Coder-0.5B-Instruct-q4f16_1-MLC` with a 4,096-token context and 944.62 MB estimated VRAM. | No cached weights. The proxy denied the Hugging Face request with HTTP 403. WebGPU returned no adapter. The library listing does not establish export compatibility or device memory use. |
| Training tools | uv 0.13.9 resolved 66 packages for the candidate stack below in a Linux Python 3.12 dry run. | No training libraries installed by this check. No SQL checkpoint, GPU timing, accuracy curve or export. Existing hotel tests and metrics cover a different task. |

## Resources to secure, in order

| Stage | Proposed resource and sizing | Evidence required before proceeding |
| --- | --- | --- |
| Days 1–2 · verifier and data | Current CPU host, Linux user namespaces, a SQL reviewer and one teacher with structured output. [GPT-4.1](https://platform.openai.com/docs/models/gpt-4.1) is a candidate. Use only synthetic schema and data. | Isolation and comparator tests, approved teacher access, model revision, current [token rates](https://openai.com/api/pricing/), 50-candidate yield, rejection reasons and review time. |
| Day 3 · base and browser | [Qwen2.5-Coder-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) and the [WebLLM base build](https://huggingface.co/mlc-ai/Qwen2.5-Coder-0.5B-Instruct-q4f16_1-MLC). Use a machine with authorized model access or a verified cached copy. | Pin revisions, tokenizer and template hashes. Check model terms. Confirm a completion on real WebGPU and a known SQL result before training. |
| Days 4–7 · LoRA and GRPO | One Linux NVIDIA GPU, preferably 24 GB VRAM such as an L4 or RTX 4090, ≥16 GiB host RAM, ≥4 vCPUs, 40 GB free SSD. A 16 GB GPU needs a fit test. Require user namespaces or a separately isolated CPU worker. | Obtain the billing rate, granularity and storage charges. Confirm CUDA, read-only isolation, eight rollouts, measured peak VRAM, throughput, checkpoint reload and projected spend. |
| Days 8–10 · evaluation | Same host, trusted scoring process, private run directory, JSONL metrics and a local plotting tool such as Matplotlib. Keep large weights and raw completions out of Git. | Frozen task IDs, model hashes, commands and seeds. Retain per-task outcomes, confidence intervals, validation curves, failure notes and cost by stage. |
| Days 11–14 · export and device | [MLC weight conversion](https://llm.mlc.ai/docs/compilation/convert_weights.html), WebLLM, DuckDB-WASM and a WebGPU-capable Mac for Chrome and Safari. Proposed reference is an Apple M2 with 16 GB unified memory, ≥2 GB browser cache and 100 Mbps downlink. | Verify merged FP16 and 4-bit outputs, device and browser versions, model library, shard hashes, GPU features, cache behavior, memory, cold and warm timings. No reference device was available here. |
| Optional public demo | HTTPS static app on [GitHub Pages](https://docs.github.com/en/pages) and model shards on [Hugging Face Hub](https://huggingface.co/docs/hub/models-uploading). Use localhost for development. | Verify redistribution rights, CORS, cache headers, file limits and bandwidth pricing. Keep evaluation data, teacher keys and the trusted scorer private. No hosting account is required for local testing. |

## Data and review time

Plan for **760 accepted tasks** split into 500 training, 80 validation, 140 clean test and 40 legacy test tasks. Deduplicate by question family first. A 50-proposal pilot estimates the workload. Count only unique, executable and semantically reviewed pairs as accepted.

| Illustrative yield | Proposals for 760 accepted | Review at 1 minute per proposal |
| --- | ---: | ---: |
| 80% | 950 | 15 h 50 min |
| 60% | 1,267 | 21 h 7 min |
| 40% | 1,900 | 31 h 40 min |

These are scenarios. Divide 760 by the measured yield and round up. Multiply by measured minutes per proposal. Zero accepted pairs means stop and revise the generator. A single reviewer with 16 hours over the first two days would need roughly 80% yield at one minute per proposal, leaving almost no time to build the verifier. Reserve additional review days or reduce training volume before touching the holdouts. Allow another 2.5 hours for 30 model failures at five minutes each, plus time to fix and retest.

Track input, cached input and output tokens at their respective rates, including rejected generations and retries. Divide total teacher cost by accepted pairs. At 60% yield, an illustrative 800 input and 200 output tokens per proposal would require 1,013,600 input and 253,400 output tokens. Actual rates and pilot usage are unknown.

## Training stack and GPU budget

The [distilled specialist specification](specs/distilled-sql-specialist.md) defines the current joint requirements. The final browser model must achieve ≥90% execution accuracy on both schemas, a clean score within 3 percentage points of the teacher, warm median ≤2 s and p95 ≤3 s. Earlier local timings are SQL-only.

The core training work is teacher sequence distillation and error-focused SFT. GRPO is conditional on useful reward variation and remaining budget. A single 24 GB NVIDIA GPU remains the starting resource. An available H200 can run the same experiment, subject to measured rollout and verifier throughput. Earlier H200 runtime estimates in conversation were unbenchmarked.

Allow up to 5,000 training pairs through 500-pair augmentation rounds if validation improves. At 60% acceptance, 5,260 accepted pairs including validation and tests require about 8,767 proposals and 146 review hours at one minute per proposal. The two-week investigation needs selective augmentation, measured review effort and a stop on plateau. The initial 500 training pairs do not guarantee the accuracy target.

Budget teacher calls for independent predictions as well as generation. Final first-try teacher evaluation needs 180 predictions. Keep multi-sample diagnostics on validation unless preregistered otherwise. Browser timing requires 700 clean requests per browser plus separate legacy measurements.

The candidate versions below resolved together. Install on the training host only after confirming [PyTorch driver compatibility](https://pytorch.org/get-started/locally/). Repeat the dry run there, lock the full environment and test imports. The existing project training extra is for the earlier hotel pipeline.

```sh
uv pip install --dry-run --only-binary :all: --target /tmp/sql-mvp-dry-run \
  torch==2.9.1 transformers==4.57.3 peft==0.18.0 trl==0.25.1 \
  accelerate==1.12.0 datasets==4.4.1 duckdb==1.4.5
```

- **SFT.** Start with [TRL SFTTrainer](https://huggingface.co/docs/trl/v0.25.1/en/sft_trainer) and PEFT LoRA. Test 32 examples and response-only loss. Use a 1,024-token prompt ceiling, a typical target of ≤512 input tokens and an initial deployment cap of 96 output tokens. Training rollouts may use up to 256 tokens for diagnostics. Log truncation and evaluate the final deployment cap explicitly.
- **GRPO.** The [TRL 0.25.1 configuration](https://github.com/huggingface/trl/blob/v0.25.1/trl/trainer/grpo_config.py) requires complete rollout groups. On one GPU, batch 4 × accumulation 2 gives 8 generations under its default generation schedule. Batch 4 alone fails that requirement. Use a separate four-sample evaluation loop for pass@4.
- **Workload.** One pass per arm gives 2 × 500 prompts × 8 samples = 8,000 rollouts, at most 2,048,000 generated tokens. Final primary evaluation uses 180 tasks × one completion per selected variant. Record the selected variants before evaluation. Keep four-sample headroom diagnostics separate. Budget separately for validation, pilots, retries and extra fixture executions. At 93 ms per child, 8,000 serial single-fixture probes would take about 12.4 minutes. Benchmark the real worker before using this projection.
- **Observability.** TRL exposes `reward_std`, `frac_reward_zero_std` and `entropy`. Log the mixed-group fraction as one minus the zero-variance fraction. Add strict SQL matches, failure categories, output lengths, GPU timing and peak memory. Plot validation accuracy and shaped reward against elapsed GPU hours, and retain the checkpoint for each point.
- **Spending rule.** Aim for ≤US$18 planned GPU spend to leave room below US$20. At hypothetical rates of US$0.50, US$1 or US$2 per billed hour, this allows 36, 18 or 9 hours. Use billed setup, idle, training, evaluation and export time rounded to the provider minimum. After the pilot, project each remaining stage from measured seconds per step or query. Stop before exceeding the cap. Record teacher, storage and network costs separately.
- **Storage and transfer.** Reserve roughly 15 GB for CUDA and Python packages, 10 GB for caches and checkpoints, 10 GB for export intermediates and 5 GB for logs and headroom. Estimated 4-bit download is 350–600 MB. At 100 Mbps that alone takes 28–48 seconds ideally. A hundred uncached loads transfer 35–60 GB. Local inference removes server compute, while storage and traffic may still incur charges.

## Reproduce the local checks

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
