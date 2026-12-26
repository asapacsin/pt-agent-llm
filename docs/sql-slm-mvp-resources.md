# SQL SLM MVP resource record

This record accompanies the [evaluation checklist](sql-slm-mvp-checklist.md). Hardware and storage figures are planning estimates. Use measured usage from the first short run to size the full experiment.

| Stage | Resources to have ready | What to record |
| --- | --- | --- |
| Verifier and data | CPU machine with Python and DuckDB. A seeded eight-table synthetic database, a legacy-named copy, a hand-checked pilot, and teacher model access to produce 700–800 accepted text-to-SQL pairs. Separate validation data, a 140-task clean test set, and a 40-task stress set. | Generator and teacher versions, prompts, acceptance yield, review time, teacher cost per accepted pair, fixture hashes, and frozen split manifests. Keep credentials outside the repo. |
| Reward isolation | A Linux runtime that supports OS isolation for a DuckDB worker, such as Bubblewrap. Provide the worker with fixture-only access and keep the trusted scorer and its reference data outside it. | Runtime version, applied limits, canary check results, timeout cleanup, and the evidence used to approve GRPO execution. |
| Baseline, SFT, and GRPO | One CUDA-capable NVIDIA GPU with 16–24 GB VRAM as the initial sizing target. Budget about 16 GB host RAM and 25–40 GB free disk for the Python environment, weight cache, checkpoints, and exports. Pin `Qwen/Qwen2.5-Coder-0.5B-Instruct` as the proposed base, then pin its tokenizer, PyTorch, Transformers, PEFT, and TRL. | Actual hardware and software versions, peak memory, step time, throughput, billed GPU time, checkpoint size, JSONL metric series, and validation accuracy curves. Smoke-test the planned sequence length and eight-rollout configuration to size the full run. |
| 4-bit export | Disk space for the selected adapter, merged FP16 weights, export intermediates, and one quantized build. Use an ONNX/WebGPU or WebLLM export stack after the baseline compatibility check. | Weight and tokenizer revisions, export command and tool versions, quantization format, shard hashes, and measured download size. Allow roughly 350–600 MB per browser model build for planning. |
| Browser parity | A WebGPU-capable Chrome setup and a macOS/Safari test device, plus DuckDB-WASM, a worker, and the same fixture. Serve on localhost for development or HTTPS for the static demo. Budget browser cache space for the model and database. | Browser and OS versions, GPU, DuckDB and WASM versions, cache and network conditions, per-request timings, median and p95, timeouts, tokens per second, and results for the 20 replay cases. |
| Static demo and evidence | Static hosting and a model artifact host if sharing the demo. Check model redistribution terms, static asset limits, and bandwidth costs. Keep versioned manifests, results, and commands in the repo, and save large weights and raw runs in an artifact store with checksums. | Hosting limits, actual bytes transferred, artifact paths and hashes, and the commit that produced each published build. |

## Budget and run record

- **Time.** The plan targets two weeks of elapsed time. Reserve time for a hand-checked SQL pilot, review of at least 30 raw model failures, and separate Chrome and Safari checks.
- **Compute.** Aim to keep GPU spend under US$20 across the baseline, training, and ablations. Use the provider's actual billing rate and minimums. After a smoke run, project the remaining hours from measured seconds per step and include setup and idle billing. At US$0.50 per billed hour, US$20 buys 40 hours before extras. This is an arithmetic example.
- **Other costs.** Track teacher API use, artifact storage, and outbound transfer separately from the GPU budget. Record which resources can be reused across runs.
- **Each run.** Save the run ID, date, Git commit, command, seed, configuration, model and tokenizer revisions, database and split hashes, hardware, package versions, wall time, peak memory, cost, and result file. Use `EXPERIMENTS.md` for hypotheses and comparisons once runs begin.

## Current workspace snapshot

On 2026-12-26, the Codex workspace reported 3 available logical CPUs, 9.7 GiB RAM, 7.4 GiB free disk, and Python 3.12.14. A GPU was unavailable to the workspace. It can serve as the CPU environment for small DuckDB fixtures and verifier development. The planned CUDA training and full export need a separately provisioned environment.
