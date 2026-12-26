# Experiment plan

The [specification](docs/specs/distilled-local-specialist.md) defines scope and acceptance. All experiments below are planned and unrun. Pin data manifests, package versions, seeds, commands and comparison settings before starting each run.

| ID | Comparison and hypothesis | Decision |
| --- | --- | --- |
| E0 | Candidate task pilots with up to 50 development cases each. Compare usefulness, teacher quality, label reliability, data cost and browser feasibility. | Select one task and freeze its contract before final data collection. |
| E1 | Teacher vs. untrained 0.5B student. Measure the quality gap and student pass@4 on validation. | Establish actual headroom and the teacher's task reliability. No forecast is treated as a measurement. |
| E2 | Teacher-distilled SFT vs. untrained student. Reviewed direct-answer targets improve first-try task success and reduce extra output. | Select on validation task success and output length. |
| E3 | Error-focused augmentation vs. initial SFT. Additional examples for weak operations improve accuracy without increasing inference steps. | Continue 500-pair rounds only while validation improves within budget. |
| E4 | GRPO vs. strongest SFT, then beta 0 vs. 0.04 if feasible. Trusted task feedback improves quality without collapse. | Retain only an improvement that survives browser evaluation. Log a skipped run if pilot or budget fails. |
| E5 | Chosen FP16 vs. 4-bit. Compression preserves absolute accuracy and positive GRPO gain where applicable. | Require the specification's quality gates. Report ≥95% retained positive GRPO gain separately. |
| E6 | Browser runtime before and after each optimization. Prefill, caching and GPU transfer improvements reduce end-to-end latency at matched accuracy. | Require final median ≤2 s and p95 ≤3 s on the full benchmark, with no hidden retries or inference fallback. |
| E7 | Hosted teacher, hosted specialist where available, and browser specialist. Specialization and local execution reduce cost at acceptable quality. | Publish measured accuracy, latency, bytes and cost per correct answer with workload assumptions. |

Use the same frozen task families for paired comparisons. Select checkpoints, runtime and decoding on validation. Evaluate the final teacher and selected variants only after freezing choices. Claim accuracy improvement over base only when the paired 95% bootstrap interval excludes zero in the positive direction.

For each completed run append UTC date, run ID, hypothesis, Git revision, command, manifest and model hashes, hardware, metrics artifact, cost, observed result and decision. Keep negative and inconclusive outcomes.
