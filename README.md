# Local specialist MVP

Build a small distilled model that answers a useful class of questions accurately and quickly in the browser. The question type is flexible. Educational hints, structured extraction, context-grounded answers and SQL are candidates. Select a task using data feasibility, trustworthy evaluation and browser performance.

The objective is fixed. The final model should achieve ≥90% task success on primary and challenge sets, stay within three percentage points of teacher success on the primary set, and return complete answers with warm median ≤2 seconds and p95 ≤3 seconds on the reference device. These are targets awaiting measurements.

[Technical specification](docs/specs/distilled-local-specialist.md) · [Checklist](docs/mvp-checklist.md) · [Resources](docs/mvp-resources.md) · [Experiments](EXPERIMENTS.md)

## Approach

1. Pilot candidate tasks and freeze the selected capability, output contract and quality measure. Use reviewed rubrics for prose and reliable verifiers for executable or structured answers.
2. Distill strong teacher answers into a 0.5B–0.8B student using response-only SFT. Improve weak skills with additional verified examples. Apply GRPO when its reward is reliable and useful.
3. Optimize direct output, 4-bit weights, prompt length, prefill, decode and GPU transfers. Test quality and complete-response latency together.
4. Compare hosted and local quality, speed and cost per correct useful answer. Keep scoring references private and isolate executable outputs against reward hacking.

## Current progress

Existing SQL development probes passed native and browser execution checks and an outer-host isolation check. These are candidate-specific measurements. No task has demonstrated the model quality or browser inference targets yet. [SQL evidence](docs/sql-slm-mvp-smoke.json)

The initial investigation targets two weeks and <US$20 in GPU compute, with teacher, review and delivery costs recorded separately. The repository retains its existing name while its task scope remains flexible.

[Case reference](docs/local-specialist-reference.md) · [Project history](HISTORY.md)
