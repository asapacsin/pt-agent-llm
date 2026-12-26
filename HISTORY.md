# Project history

The repository started as `pt-agent-llm`, an experiment in European Portuguese hotel-availability tool calls. English and Traditional Chinese versions supported comparison. The included pilot covers 30 scenarios and their translations. A 95% first-try success rate was a research target and remains unestablished by the pilot.

## Why the business direction ended

The Macau research examined six workflows for a standalone small-model SFT and GRPO product. The hospitality group covered supplier credit and invoice reconciliation, event and MICE quotation, and reservation changes. The other group covered financial compliance, public tender pre-checks, and GBA/Lusophone trade and customs. Simulated buyer reviews rejected the offers. The follow-up analysis found that each candidate failed within the assumptions and cost limits studied. Depending on the workflow, existing staff or software competed on cost, transaction volume limited savings, or integration and maintenance cost more than the savings could support. The findings apply to the modeled offers and assumptions. Actual customer demand and adjacent product designs remain untested.

The project pivoted to learning how to train, verify, quantize, and self-host a small model. SQL supplied the first development probes. The current objective is a distilled local specialist with high task quality and low browser latency. The task can be hints, extraction, context-grounded answers, SQL or another verifiable capability selected through a feasibility pilot. [Evaluation checklist](docs/mvp-checklist.md)

## Engineering lessons carried forward

- Keep translations and paraphrases together when splitting data. Freeze the test set and select models on validation.
- Track strict task success separately from shaped reward. Inspect raw failures and verify gains on independent cases.
- Keep scoring data outside the model's execution environment. Record the model revision, data version, and run settings.

The earlier Python training and evaluation harness remains in `pt_agent/`, `scripts/`, and `tests/`. Its [data format](data/README.md), [evaluation contract](eval/README.md), [training-loop spec](docs/specs/minimind-training-adoption.md), and [sandbox spec](docs/specs/sandboxed-rollout-execution.md) document that implementation. The original business proposals, evidence, reviews, and detailed README are preserved in Git at commit `1729852`.
