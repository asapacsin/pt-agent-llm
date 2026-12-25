# Evidence for a bilingual supplier-credit assistant

**Question.** Does a published SFT → GRPO pipeline on a model no larger than 35B total cross 95% on a relevant tool task? What can the evidence support in Macau?

**Answer.** Yes, for an English price-lookup and calculation task. In Wang's public technical report [W1], the same small model gave an exact total in 0, 98 and 99 of 100 cases at the base, SFT and SFT → GRPO stages. All tuned episodes included two executable calls. The threshold is met from the **base** to the complete pipeline. SFT already crossed 95%. The report cannot establish that GRPO is necessary. The strongest reason for caution comes from the same authors' external evaluation. The appropriate next application is a tightly bounded, human-reviewed paid-line calculation inside a larger evidence workflow. [Business rationale and local sources](README.md) · [Future validation](implementation.md)

## The qualifying result

[W1, p. 1, “GroundedToolBench-mini: in-domain execution”](https://github.com/Criss-Wang/agentic-post-training/blob/4e3ed69b28a9c81936cb9bb03f1dfd601b78a8cf/REPORT.pdf) reports a single interactive attempt per English task with at most four turns. The authors provide their own task, code and outputs. It is a publicly released technical report with no peer review or independent replication established.

| Qwen3-0.6B stage | Exact totals | Errors | Reported 95% Wilson interval | Successful calls per 200 expected | Valid action rate |
|---|---:|---:|---:|---:|---:|
| Prompted base | 0/100 | 100 | 0.0–3.7% | 0% | 0% |
| SFT LoRA | 98/100 | 2 | 93.0–99.4% | 100% | 100% |
| SFT → online GRPO LoRA | 99/100 | 1 | 94.6–99.8% | 100% | 100% |

The tool metric divides executed calls marked successful by two times the number of episodes. The exact metric checks the final monetary answer, which can theoretically be guessed. Neither certifies every argument. The same model, prompt protocol, greedy decoder, executor, four-turn cap and test seed 31415 are used across stages. The evaluation controller defaults to 96 tokens per turn even though the YAML mentions 64. Untagged base outputs fail parsing. The comparison measures learning a bespoke protocol as well as using tools.

A seeded hidden price list has eight products. The input specifies a product and quantity 2–9. The required actions are `get_price(item)`, `multiply(price,quantity)` and a final dollar amount. Training and evaluation use different seeds. The release's disjoint-signature unit test checks a 16 vs 16 sample. There is one prompt template and only **48 distinct user strings** across 100 evaluation transcripts by inspection of the released RL JSON. Different hidden prices make these tasks distinct. There is no independent business-domain split, language holdout or evidence of general robustness. The lower confidence limit is below 95%.

**Training.** The run manifest records an L40S, 606,142,464 parameters in the SFT setup, 10,092,544 trainable. The dense 0.6B model has no routed experts. The authors used rank 16, alpha 32 LoRA with 512 synthetic trajectories and 128 Glaive rows for 12 steps. Online GRPO continues that adapter, expanding 256 fresh tasks into 768 states. It samples eight completions per prompt for 30 steps. The state reward awards 0.10 for parsing, 0.15 more for the correct action and 0.75 more for exact grounded arguments or answer. A malformed opening can get 0.02. Ten groups had zero variance. This is state-level training. Evaluation is interactive. The reported 9.8 s SFT and 66.4 s GRPO apply to these short runs only.

**Precision verified from the release.** The [manifest](https://github.com/Criss-Wang/agentic-post-training/blob/4e3ed69b28a9c81936cb9bb03f1dfd601b78a8cf/artifacts/modal/run_manifest.json) names a 4-bit model, which could mislead a reader about evaluation. The [SFT loader](https://github.com/Criss-Wang/agentic-post-training/blob/4e3ed69b28a9c81936cb9bb03f1dfd601b78a8cf/scripts/train_sft.py) selects Unsloth bitsandbytes 4-bit. The exact quantisation subtype is unreported here. For GRPO and evaluation, [resolve_base_model and load_transformers_model](https://github.com/Criss-Wang/agentic-post-training/blob/4e3ed69b28a9c81936cb9bb03f1dfd601b78a8cf/src/slm_tool_rl/modeling.py) map the Unsloth name to canonical **Qwen/Qwen3-0.6B**. [Configuration](https://github.com/Criss-Wang/agentic-post-training/blob/4e3ed69b28a9c81936cb9bb03f1dfd601b78a8cf/configs/modal_experiment.yaml) requests BF16. [GRPO](https://github.com/Criss-Wang/agentic-post-training/blob/4e3ed69b28a9c81936cb9bb03f1dfd601b78a8cf/scripts/train_grpo.py) reloads SFT as trainable. [Evaluation](https://github.com/Criss-Wang/agentic-post-training/blob/4e3ed69b28a9c81936cb9bb03f1dfd601b78a8cf/scripts/evaluate.py) loads the BF16 base with the appropriate PEFT adapter. The [orchestrator](https://github.com/Criss-Wang/agentic-post-training/blob/4e3ed69b28a9c81936cb9bb03f1dfd601b78a8cf/modal_app.py) invokes this evaluator for all three stages. This identifies the configured evaluation precision. Individual adapter tensor dtypes and the exact upstream model revision are unreported. There is no 99% result for 4-bit serving.

**Decisive failure.** In [published RL record eval-0031](https://github.com/Criss-Wang/agentic-post-training/blob/4e3ed69b28a9c81936cb9bb03f1dfd601b78a8cf/artifacts/modal/rl.json) the returned price is 21.59, yet the model sends 1.59 to the calculator and returns 3.18 instead of 43.18 for two items. Both tools executed. Give software exclusive control of price, units, currency, prior offsets and rounding. Let the model propose a source line, document references, quantity and disposition. This deliberate change needs a new test. [Base](https://github.com/Criss-Wang/agentic-post-training/blob/4e3ed69b28a9c81936cb9bb03f1dfd601b78a8cf/artifacts/modal/base.json) · [SFT](https://github.com/Criss-Wang/agentic-post-training/blob/4e3ed69b28a9c81936cb9bb03f1dfd601b78a8cf/artifacts/modal/sft.json) · [Scorer](https://github.com/Criss-Wang/agentic-post-training/blob/4e3ed69b28a9c81936cb9bb03f1dfd601b78a8cf/src/slm_tool_rl/evaluation.py)

## Counterevidence and other research

Each row uses its own endpoint and population. No pooled estimate is appropriate. Only W1 supports the required numerical crossing for the chosen model.

| Source and locator | Model, setup, population | What was reported and how to use it |
|---|---|---|
| W1 p. 2, BFCL v4 external transfer | Same 0.6B, merged BF16 adapters, four English slices of 25, native handler | Simple Python 88% → 12% → 16%. Both tuned stages scored 0/25 in each multi-turn slice. This is strong evidence against transferring 99% to new tools. |
| [W2](https://github.com/Criss-Wang/agentic-post-training/blob/e2f8397ca488ef5d6b815c552121b10523d9d481/REPORT.md), executive summary | Revised Qwen3-1.7B, 100 BFCL subset cases. Larger context, different data, loss and reward | The updated version explicitly retains the earlier shopping result. Its SFT and GRPO category counts sum to 34 and 35 correct on BFCL (our sum, no official aggregate). The two versions share provenance. |
| [S](https://github.com/Ashish-Soni08/lexsi-escalation-safe-agent/blob/d83c7e96f7154f14b6b967e8af00d8582099fe79/paper/main.pdf), Tables 1 and 5 | Tiny Aya Global 3.35B, English/Hindi requests, English tools, 204 solvable unseen tasks derived from 320 minus 116 blocked. Exact evaluation dtype unclear. | Clean SFT 89.2% vs safe GRPO v4.1 99.0% legitimate success. Different SFT histories, multiple training rounds, 91.8% on sealed solvable cases and 25.9% escalation on unseen blocked cases. Supports separate safety gates. CC-BY-NC 4.0 rules out relying on this licence for commercial use. |
| [N](https://github.com/NVlabs/Tool-N1/blob/f9b48492c7894dcdfeb0431def8bda24249a4e9c/paper.pdf), §5.3.2 Table 3 | Qwen2.5-Instruct, 5,518 filtered ToolACE training instances. Table does not separately identify parameter size, evaluation N, precision or language mix. | BFCL average 82.71% reasoning SFT, 83.17% split SFT/RL, 83.24% RL alone. Matched data budget, changing stage allocation. Supports testing simpler alternatives. |
| [T](https://github.com/zangdo/toolforge-pt/blob/04a49fc8f6e1042b295988378b2af189ab9351e9/docs/REPORT.md), §§2–5 | Qwen2.5-3B-Instruct, BF16 LoRA SFT then eight-sample GRPO, Glaive v2, 111 held-out tool and abstention prompts | Pass@1 45.0% → 75.7% → 76.6% BF16. FP8 serving 77.5% on the same examples. The FP8 result cannot be assigned to Qwen3. |
| [Z](https://github.com/Laiba-zaheer20/ToolRL-Schema-Robustness/blob/591759e6537068450bcdeafb275b3f4c92490237/docs/RL_PROJECT_REPORT.pdf), Table 3 | Qwen2.5-1.5B, FP16 training, 597 API-Bank items per condition. Independent SFT and cold GRPO arms | SFT vs GRPO 49.7% vs 55.7% clean, 42.6% vs 51.5% unseen perturbations. Test supplier-specific wording and schema changes. This comparison cannot establish a sequential pipeline. |

### Model choice and cost

[Qwen3 Technical Report, Tables 1–2](https://github.com/QwenLM/Qwen3/blob/7a2f61ffc7a20d47efcd2bf97f6f2bf52729042e/Qwen3_Technical_Report.pdf) distinguishes dense and MoE models. [Qwen's licence statement](https://github.com/QwenLM/Qwen3/blob/7a2f61ffc7a20d47efcd2bf97f6f2bf52729042e/README.md) reports Apache 2.0 for open weights. Recheck the exact model, derivative, data and runtime terms before distribution.

| Nominal total / active scale | BF16 or FP16 | FP8 or INT8 | 4-bit | Decision |
|---|---:|---:|---:|---|
| Qwen3-0.6B / dense ~0.6B | 1.2 GB | 0.6 GB | 0.3 GB | Select BF16 for the first test. Only documented qualifying configuration in this comparison. |
| Qwen3-1.7B / dense ~1.7B | 3.4 GB | 1.7 GB | 0.85 GB | No qualifying comparable result established. |
| Qwen3-30B-A3B / nominal ~3B active, 8 of 128 experts | 60 GB | 30 GB | 15 GB | Fits the total-parameter rule. No qualifying comparable result established. |

Ideal weight-only decimal GB = nominal parameter count × bits / 8. All experts count toward the ceiling and storage. Dense active figures indicate scale, not measured FLOPs. Additional memory is required for scale factors, embeddings, adapters, activations, optimiser, runtime and KV cache. Peak serving memory, latency, throughput and price per correct business request are unreported for W1. Test BF16 first. FP16, FP8 E4M3, INT8 weight-only and bitsandbytes NF4 serving are proposals subject to hardware support, independent accuracy checks and full cost comparison. A lower bit width alone does not justify switching.

## Search scope and bibliography

Focused review of accessible original papers, reports, source and published outputs. Search on 24 December 2026 covered selected 2024–26 ACL Anthology metadata and GitHub repository searches for function calling, tool execution, GRPO, BFCL and the commercial workflow. Up to 100 repository names per query, overlapping results and purposive full-text selection. Some publisher, government and filing sites were inaccessible. We used primary project releases and identified secondary Macau mirrors. We did not run any benchmark, inspect private ledgers or validate customer demand. The skill's audit script was unavailable, so local checks covered required fields, identifiers, links and calculations. This is a targeted review with possible publication and access bias.

* W1 — Zhenlin Wang (release commit attribution), 2026. *Training a 0.6B model for grounded multi-turn tool use in one afternoon*. Public report, 3 August, original version linked above.
* W2 — Zhenlin Wang, 2026. *Generalizable tool use in a sub-4B model: SFT, online GRPO, and BFCL*. Same project's revision.
* S — Ashish Soni, 2026. *Asked for a Number, It Picked a Lock: Training a Small Tool-Using Agent Not to Bypass Access Controls*. Public paper.
* N — Shaokun Zhang, Yi Dong, Jieyu Zhang, Jan Kautz, Bryan Catanzaro, Andrew Tao, Qingyun Wu, Zhiding Yu and Guilin Liu, 2025. *Nemotron-Research-Tool-N1: Exploring Tool-Using Language Models with Reinforced Reasoning*. arXiv:2505.00024.
* T — zangdo (repository attribution), 2026. *ToolForge-PT Technical Report*. Public report.
* Z — Laiba Zaheer and Syeda Marjan Fatima, undated project report. *Reproducing and Stress-Testing ToolRL: Does Reinforcement-Learned Tool Calling Survive Tool-Schema Changes?*

[Evidence matrix](evidence-matrix.csv) · [Executed searches](search-log.csv) · [Selected exclusions](excluded-sources.csv) · [BibTeX](references.bib)
