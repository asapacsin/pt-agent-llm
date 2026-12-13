# Research Direction Review

## Decision

The research direction is worth a controlled proof of concept, but it is not yet justified as a dependable, general purpose enterprise reservation agent. Published work supports the feasibility of improving narrow, verifiable tool calling with small models. It does not establish that the proposed Qwen3.5-2B or Qwen3.5-4B model, after direct GRPO training, will reliably complete a Portuguese hotel booking from start to finish.

Treat the project as a study of **whether direct GRPO improves a small multilingual model’s Portuguese tool use on a specified workflow, and at what measured reliability and training cost**. Do not describe reliable enterprise substitution as an expected outcome before the experiments.

## Objective

For a defined set of hotel reservation requests in European Portuguese, measure whether a Qwen3.5-2B model, and then optionally Qwen3.5-4B, can identify when tools are needed, select the right API, produce valid arguments, ask for missing details, handle tool results and errors, obtain the customer’s confirmation, and finish with the correct simulated booking state and a clear Portuguese response.

Compare the base model, a prompted baseline, supervised fine-tuning (SFT), direct GRPO, and SFT followed by GRPO on the same held-out tasks. Report first-attempt success, full-workflow success, argument and execution accuracy, unsafe or duplicate actions, abstention when details are missing, Portuguese response quality, latency, and training cost. Test unseen request wording and held-out task combinations separately.

## What the engineering evidence says

| Evidence | Result | What it establishes |
|---|---|---|
| TinyAgent, a task-specific function-calling system | The fine-tuned 1.1B model reached 78.89% on its demonstrated planning task. It was trained on 80,000 examples for three epochs and used retrieval and in-context examples. | Small models can work well on a restricted tool set when provided substantial task-specific training and supporting system components. It does not establish direct GRPO, Portuguese coverage, or booking reliability. [Paper](https://aclanthology.org/2024.emnlp-demo.9/) |
| ToolRL, GRPO experiments | Qwen2.5-3B improved from 33.04% raw BFCL V3 accuracy to 52.98% with the paper’s GRPO cold-start setup. Its results also varied across evaluation subsets, and small-model multi-turn performance remained weak. | GRPO on a 3B model is technically plausible for verified tool-call rewards. It does not guarantee a gain on Qwen3.5 or Portuguese booking tasks. [NeurIPS paper](https://papers.nips.cc/paper_files/paper/2025/file/97c5b2707228e7e3fb67e4ecc2e0e607-Paper-Conference.pdf) |
| ACEBench, English and Chinese tool use | The reported Qwen2.5-3B baseline scored 17.6% overall on English and 21.6% on Chinese. Qwen2.5-7B scored 51.8% and 57.8%. The benchmark’s agent category was substantially harder for small models than its basic tool-call category. | Separate English and Chinese evaluations are practical, and model size and task complexity materially affect results. These older model scores do not predict the results of Qwen3.5. [Benchmark paper](https://arxiv.org/html/2501.12851v3) |
| Qwen3.5-2B model card | The published card reports 43.6% on BFCL V4 and 48.8% on τ²-Bench. | There is a current-model general-agent baseline, but these figures alone do not establish dependable hotel booking or Portuguese performance. [Model card](https://huggingface.co/Qwen/Qwen3.5-2B) |
| Qwen3.5-4B model card | The published card reports 50.3% on BFCL V4 and 79.9% on τ²-Bench. | The 4B candidate is a reasonable backup or comparison if compute permits. Benchmark scores are setup-specific and should not be treated as production booking success. [Model card](https://huggingface.co/Qwen/Qwen3.5-4B) |

## English and Chinese feasibility

There is enough published bilingual evaluation infrastructure to test tool selection, arguments, unsupported requests, and multi-turn agent tasks in both English and Chinese. ACEBench includes dedicated English and Chinese sets. The published results also show why a successful single tool call is an inadequate reliability claim: small models fall off sharply on complex and agent tasks.

Use English and Chinese as **controlled benchmark languages**, evaluated with identical tool schemas, task states, and scoring. This can reveal language effects and provide reproducible reference points. It cannot substitute for the Portuguese evaluation that is central to this project.

## Portuguese feasibility

A European Portuguese tool-calling dataset, a 2,700-conversation Portuguese fine-tuning example, and a translated BFCL Portuguese evaluation set now exist. The BFCL-PT-PT set covers single-turn categories. It is machine translated, keeps API definitions and expected function answers in English, drops examples that fail checks, and warns that its results are not directly comparable with the original English benchmark. A published Portuguese model reports roughly similar scores on that Portuguese BFCL set and English BFCL, which is encouraging for narrow tool selection and arguments. These results do not cover a full hotel booking dialogue or validate GRPO. [AMALIA model card and evaluation details](https://huggingface.co/jgalego/amalia-desenrasca-9b), [BFCL-PT-PT dataset notes](https://huggingface.co/datasets/jgalego/bfcl-pt-pt)

The main feasibility gap is therefore end-to-end Portuguese workflow evidence. Build a small hotel simulator with executable, checkable outcomes and a held-out set of multi-turn Portuguese requests. Include incomplete requests, date and occupancy constraints, unavailable rooms, tool failures, revised preferences, declined offers, duplicate booking attempts, and confirmation before booking. Keep training tasks and reward-checker cases separate from final tests, including paraphrases and combinations that the model did not see in training.

## Recommended research scope

1. Verify that the exact base checkpoint and inference stack support the tool-call representation used by the simulator. Test the base model on the task set before committing to GRPO.
2. Compare base, prompting, SFT, direct GRPO, and SFT plus GRPO. Use the same training budget, reward checker, validation data, and untouched test set where the comparison permits.
3. Use BFCL-PT-PT for single-turn diagnosis. Use ACEBench English and Chinese for bilingual benchmark comparison if the current model and tool format are supported. Evaluate the hotel workflow in a separate Portuguese simulator.
4. Run repeated seeds or otherwise report uncertainty. Show the raw number of successful and failed workflows alongside rates. Define “reliable” with an acceptance threshold before reviewing test results.
5. Limit any claim to the workflow, language, simulator, model version, and test distribution actually evaluated. Keep any live enterprise integration as a later validation stage.

## Recommendation

**Technical feasibility is moderate for a proof of concept and uncertain for the stated reliability target.** Qwen3.5-2B or 4B is capable enough to justify testing structured tool use. Existing work shows both substantial gains under task-specific post-training and substantial remaining errors, especially on multi-turn tasks. Direct GRPO on the proposed Qwen checkpoints and complete European Portuguese bookings remains an open experiment. An enterprise-grade reliability claim is not supported until the project establishes a predefined success threshold and meets it on an adequately sized, independent end-to-end test set.

The research contribution can be meaningful even if direct GRPO loses to SFT. A valid result would identify which training route achieves the best Portuguese workflow completion, generalization, and compute trade-off at this model scale.

