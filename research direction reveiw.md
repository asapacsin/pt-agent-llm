# PT-Agent-LLM · Can Qwen3-4B make the right hotel search call?

**Current objective.** Given one European Portuguese request and one available function, can `Qwen/Qwen3-4B-Instruct-2507` produce the correct `search_hotel` call on the first attempt at least 95% of the time? Measure incorrect calls on requests that should receive a reply separately. The original reservation study below is a longer-term question.

Berkeley reports **95.50%** for this checkpoint in function-calling mode on BFCL v4 Python Simple AST. The 400 examples each supply one function. The benchmark checks function structure and arguments. The same checkpoint scored 93.75% in prompting mode on that column. Preserve the native tool interface and record parser settings. The hotel task needs its own measurement. [BFCL results](https://github.com/ShishirPatil/gorilla/blob/gh-pages/data_non_live.csv) · [Questions](https://github.com/ShishirPatil/gorilla/blob/main/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_simple_python.json)

## First experiment

The [pilot cases](eval/cases.csv) use a proposed read-only search contract for six cities and one to six guests. The date is fixed to Monday 10 May 2027 in Lisbon. The four answer columns hold the expected arguments. Empty columns mean the model should respond without calling. Each row has equivalent pt-PT, English and Traditional Chinese prompts. Only the selected prompt, common system instructions and tool schema reach the model.

| Cases per language | Test | Scoring |
|---|---|---|
| 20 searches | Four each for explicit details, date and name formats, relative dates, calendar boundaries and corrections | Exactly one native call with the correct name, keys, JSON types and values. Ignore key order. Reject extra calls, invented fields and duplicate keys. |
| 10 no-call controls | Missing or ambiguous details, invalid dates or capacity, withdrawn requests and unsupported tasks | Require a nonempty reply without a tool call. Review the text separately for a helpful clarification or explanation. |

For example, in `correction-1` the customer changes the departure from 14 to 15 May. The one accepted call is

```json
{"name":"search_hotel","arguments":{"city":"Porto","check_in":"2027-05-12","check_out":"2027-05-15","guests":2}}
```

Run the in-process [Python evaluator](scripts/evaluate.py) from the repository root. It loads the named checkpoint and its native tokenizer/tool template directly through Transformers; it does not use an HTTP server or port. The included 30-case multilingual pilot is diagnostic only. The scripts require separately authored `data/train.jsonl`, `data/validation.jsonl`, and `data/test.jsonl` before a full experiment; they deliberately do not expand the small pilot into artificial independent examples.

```sh
python scripts/prepare_data.py
python scripts/evaluate.py --split pilot --run baseline --language all
```

The runner generates one fresh response per prompt at temperature zero. It records the first response and failure reason and saves predictions and metrics locally. It never executes a reservation. Inspect unparsed text and all no-call replies. Record checkpoint revision, precision, Transformers version and chat template with each run.

**Decision rule.** Use the pilot for debugging. For the final test, lock the prompt and model first. Collect 400 independent, unseen, valid pt-PT requests from the target distribution, with native review of the expected arguments. Keep all translations and paraphrases of a scenario in the same split. Add 100 separately sampled no-call controls and report the number of unwanted calls. Keep training data disjoint. Report **380/400** as 95% observed accuracy. Require **388/400** to support a one-sided 95% exact binomial lower bound of at least 95%. Report each language separately. The paired translations are controls for differences in language.

## Which training method fits one hotel search?

**Start with the released checkpoint. If it misses the target on validation, train on correct examples with supervised fine-tuning (SFT). Try direct preference optimization (DPO) first for recurring wrong choices. Use group relative policy optimization (GRPO) as the online reinforcement learning comparison.** This ordering reflects the short, fully specified task and a single GPU. I found no controlled comparison establishing a winner on this checkpoint and pt-PT hotel requests.

GRPO was attractive because a simulator can check the result of a whole booking without a human judge or a separately trained critic. One search gives us a stronger label up front. We know the correct four arguments before generating anything. SFT can teach those directly. DPO can contrast the right call with an actual mistake, while GRPO has to sample alternatives during training to discover which decisions earn different rewards.

### Evidence from tool-calling research

Kakao measured a large gain on slot filling after applying DiaTool-DPO to its SFT model on FunctionChat-Bench. Slot accuracy rose from **63.9% to 91.7%** (+27.8 percentage points), relevance from **82.6% to 91.3%** (+8.7 points) and the benchmark's Call score from **84.3% to 85.7%** (+1.4 points). Check which outcome improved before applying a reported DPO gain to exact first-call accuracy. DiaTool-DPO uses a dialogue-specific objective. [FunctionChat-Bench results](https://github.com/kakao/diatool-dpo#performance)

ToolForge-PT compared DPO, SimPO and GRPO starting from a single Qwen2.5-3B-Instruct SFT checkpoint, with BF16 inference on the same 111 Glaive examples. The table reports the authors' pass@1 and breaks out correct calls and correct abstentions using their counts and abstention recall. [ToolForge-PT technical report, sections 2–5](https://github.com/zangdo/toolforge-pt/blob/main/docs/REPORT.md)

| Training | Overall pass@1 | Correct on 59 call requests | Correct on 52 no-call requests |
|---|---:|---:|---:|
| SFT | 75.7% | 48/59 | 36/52 |
| SFT → DPO | 46.8% | 0/59 | 52/52 |
| SFT → SimPO | 76.6% | 47/59 | 38/52 |
| SFT → GRPO | 76.6% | 47/59 | 38/52 |

DPO declined every request in that run. SimPO, a length-normalized preference objective, and GRPO tied overall. Each corrected two additional no-call requests and lost one correct call relative to SFT. This is a single community report using one configuration per method, with different training budgets. For a head-to-head comparison of offline losses here, use the same pairs for DPO and SimPO and count wrong refusals on valid requests.

In the CAMÕES European Portuguese pilot, the Qwen3.5-9B SFT checkpoint and its successor trained with DPO plus an SFT loss both scored **20/20** on tool calling, including **16/16** exact calls and **4/4** no-call cases. The preference stage improved pt-PT versus pt-BR discrimination from **52/70 to 53/70**. The small tool suite was already at its ceiling before preference training. [CAMÕES cycle 3, sections 1–3](https://github.com/serraoafonso/projeto_camoes/blob/main/docs/PHASE2_CYCLE3_RESULTS.md)

NVIDIA compared three versions of Mistral-NeMo-Minitron 4B. Their preference method was **reward-aware preference optimization (RPO)**. The results support testing preference pairs and leave the effect of plain DPO open. [When2Call results](https://github.com/NVIDIA/When2Call#results)

| 4B training condition | When2Call normalized multiple-choice accuracy ↑ | BFCL Live AST accuracy ↑ | BFCL irrelevance accuracy ↑ |
|---|---:|---:|---:|
| Original SFT baseline | 47.8% | 57.9% | 41.1% |
| When2Call SFT | 67.8% | 51.7% | 67.5% |
| When2Call RPO | 69.1% | 54.0% | 77.4% |

RPO gained 9.9 percentage points over dataset SFT on rejecting irrelevant tools. It still trailed the original baseline by 3.9 points on BFCL Live AST. This is why a lower false-call rate must be checked alongside accuracy on valid searches. The public files contain 3,652 test questions, 15,000 SFT rows and 9,000 preference pairs. These are file counts, and the results table omits per-score denominators. [Test data](https://github.com/NVIDIA/When2Call/tree/main/data/test) · [Training data](https://github.com/NVIDIA/When2Call/tree/main/data/train)

| Method | What was observed | What it means here |
|---|---|---|
| Targeted preference pairs | iTool targets parameter errors with fine-grained preference pairs. [iTool](https://aclanthology.org/2025.emnlp-main.701/) | Test pairs where only the corrected date, guest count or decision to ask differs. |
| GRPO with verifiable rewards | Suri et al. report 3B When2Call accuracy rising from 36.5% to 65.2% using uncertainty-weighted GRPO. Zhang et al. report 4B ComplexFuncBench per-call accuracy rising from 49.6% to 61.6% with iterative GRPO and targeted training trajectories. [Clarification study](https://aclanthology.org/2026.findings-acl.2028/) · [Fathom-4B](https://aclanthology.org/2026.emnlp-main.305/) | Strong reasons to test online learning on difficult examples. Each study changed more than the optimizer. Different scoring and models prevent ranking these results against the NVIDIA table. |
| Other online methods | NVIDIA's GDPO experiment on Qwen2.5-1.5B shows higher training rewards than GRPO with separate correctness and format rewards. RLOO compares one answer with the mean of its peers. Standard PPO trains a value function. [GDPO curves](https://github.com/NVlabs/GDPO/blob/main/imgs/tool_rl_gdpo.png) · [RLOO](https://github.com/huggingface/trl/blob/main/docs/source/rloo_trainer.md) · [PPO](https://github.com/huggingface/trl/blob/v0.18.2/docs/source/ppo_trainer.md) | One exact-match objective leaves little reason to split rewards. RLOO also needs several answers. PPO adds value training for a one-step decision. Defer these until the simpler comparison identifies a specific limitation. |

If future logs contain only individual good/bad labels without matching pairs, consider KTO. The HiTEC study uses checklist-generated negative examples for parameter errors. Our current labels already supply a correct answer for each request, which makes paired training simpler. [HiTEC](https://aclanthology.org/2025.findings-acl.841/)

For iTool, the clarification study, Fathom-4B and HiTEC, the claims come from ACL Anthology abstracts. The linked project reports give the other comparisons. Performance on our 95% hotel target remains unmeasured.

### How to choose with our own data

1. **Diagnose first.** Run the same model, tool template and parser on all validation cases. Fix parsing errors before training. If the baseline already meets both accuracy and the predeclared false-call limit, keep it. Use separate training requests and hold back the final 400 searches and 100 controls.
2. **Teach the correct output.** Fine-tune on verified calls plus native Portuguese clarification and refusal examples. Balance incomplete requests with complete ones so declining every request cannot be rewarded. Keep an SFT-only checkpoint. [TRL tool SFT](https://github.com/huggingface/trl/blob/main/docs/source/sft_trainer.md#tool-calling-with-sft)
3. **Test offline preferences.** From that checkpoint, collect errors on training prompts only. Pair each with the correct response to the identical prompt and schema. For “Somos dois em Faro de 6 a 8 de setembro de 2027. Afinal saímos a 9”, prefer the call with `check_out=2027-09-09` over the stale `2027-09-08`. If occupancy is missing, prefer “Para quantas pessoas?” over an invented guest count. Skip equivalent calls and formatting-only differences. Use the frozen SFT checkpoint as reference. [DPO authors' recipe](https://github.com/eric-mitchell/direct-preference-optimization) · [TRL tool DPO](https://github.com/huggingface/trl/blob/main/docs/source/dpo_trainer.md#tool-calling-with-dpo)
4. **Test online learning.** Start a separate GRPO run from the same SFT checkpoint. Sample four completions per training prompt at nonzero temperature. Give one point for exactly one correct call and zero otherwise on valid searches. The executable scorer on controls checks unwanted calls and nonempty replies, not semantic quality. A generic reply can pass. Until a semantic checker is validated, keep no-call examples in supervised training and evaluate their text manually. Never reward JSON formatting alone.
5. **Check whether GRPO has useful comparisons.** Log all-correct, mixed and all-wrong groups by case family. With a binary reward, four correct answers or four mistakes give no within-group ranking signal. If successes dominate, focus on harder training prompts. If failures dominate, add verified demonstrations. A published knowledge-graph experiment observed reward collapse, so check held-out performance throughout training. [TRL reward diagnostics](https://github.com/huggingface/trl/blob/main/docs/source/grpo_trainer.md) · [Sun and Kazakov](https://aclanthology.org/2026.emnlp-main.443/)
6. **Choose on validation.** Compare unchanged Qwen, SFT, SFT followed by DPO, and SFT followed by GRPO. Include continued SFT on the same hard prompts to isolate the benefit of additional training. For a direct optimizer comparison give each branch the same eligible prompt pool, shared no-call supervision, adapter settings and GPU-hour cap. Count candidate generation and reference scoring. Report actual sampled tokens, peak VRAM, wall time, first-attempt exact matches, wrong fields and false calls. Use paired differences across the same cases and repeat with multiple training seeds. Report any differences in data coverage. Keep the least costly method meeting both targets and confirm once on the untouched test.

## Single-GPU training

QLoRA freezes 4-bit weights and trains small adapters. It can be used with SFT, DPO or GRPO. For DPO on one card, cache the frozen reference log probabilities for a fixed dataset with `precompute_ref_log_probs=True`. Recompute after changing the reference checkpoint, template or training pairs. DPO still processes two completions per pair. GRPO generates fresh completions as the model changes. [TRL memory configuration](https://github.com/huggingface/trl/blob/main/trl/trainer/dpo_config.py)

Both the 24 GB RTX 4090 and the 32 GB RTX 5090 are plausible for adapter training. Unsloth records 60 conversational fine-tuning steps on one T4 with this checkpoint at 4-bit, and 100 GRPO steps on a T4 with the related **4B Base** model on math. Their exact-checkpoint tool notebooks provide configurations. Peak memory for this hotel workload remains unmeasured. [Conversational training](https://github.com/unslothai/notebooks/blob/main/nb/Qwen3_%284B%29-Instruct.ipynb) · [Base GRPO](https://github.com/unslothai/notebooks/blob/main/nb/Qwen3_%284B%29-GRPO.ipynb) · [Tool SFT](https://github.com/unslothai/notebooks/blob/main/nb/Qwen3_%284B%29-Tool_Calling.ipynb) · [Tool GRPO](https://github.com/unslothai/notebooks/blob/main/nb/Qwen3_%284B%29-GRPO-Tool_Use.ipynb)

For a first fit check use 2,048 total tokens, LoRA rank 16, gradient checkpointing and a microbatch of one. For GRPO try four sampled completions with a 256-token output cap, a compatible generation batch divisible by four and in-process generation. About 4 billion parameters at four bits need roughly 2 GB for packed weights alone. A full mixed-precision Adam run at 16 bytes per parameter would need roughly 64 GB before activations. Use the longest training examples and monitor `nvidia-smi --query-gpu=memory.used,memory.total --format=csv -l 1` through generation, backward and at least ten optimizer steps. Record PyTorch peak reserved memory alongside device usage. Keep space for the generation cache before increasing batch size.

## Longer-term study · Complete hotel reservations

**Build a supervised booking prototype. Keep final booking authority in the application.** PT means European Portuguese (pt-PT). The customer should be able to ask for a room, change the dates, review the final price and either confirm or walk away. The measure of success is what happened to the reservation and what the customer was told.

**中文摘要**　這個研究要驗證，20 億或 40 億參數的模型能否用歐洲葡萄牙語完成飯店預訂。先測試模型能否問清需求、查房和報價，再由程式核對顧客確認的日期、房型與總價，防止重複訂房。英文和繁體中文使用相同情境做對照。目前的證據支持受控實驗，還不足以讓模型自主下單。

### Decision by task

| Capability | Feasibility at 2B–4B | What would change the decision |
|---|---|---|
| Extract dates and occupancy, ask for missing details, search and explain a quote | Plausible first use for Qwen3.5-2B with a short tool list and schema validation | Measure exact arguments and whether the model asks before guessing. Compare with 4B on the same cases. |
| Keep the latest offer straight after corrections, declines or tool errors | Uncertain at both sizes. Test Qwen3.5-4B early to see what extra capacity buys. | Verify the entire dialogue, including cases that should end without a reservation. |
| Commit a live booking without supervision | Insufficient evidence in Portuguese, English or Chinese | Require independent workflow results, enforced transaction controls and separate validation against the actual booking service. |

**Research question.** With the same booking tools and application rules, does direct Group Relative Policy Optimization (GRPO) improve first-attempt pt-PT completion over prompting and supervised fine-tuning (SFT) enough to justify its cost? Does that advantage survive unfamiliar wording, corrections and outages? Compare against SFT followed by DPO at the same model size. No checkpoint has been evaluated on this workflow in this repository.

### What earlier work tells us

| Evidence | Implication for this project |
|---|---|
| The [TinyAgent project](https://github.com/SqueezeAILab/TinyAgent#fine-tuned-tinyagents) lists 12.71% success for TinyLlama-1.1B and 80.06% for TinyAgent-1.1B with tool retrieval on its Mac assistant task. | A specialized small system is plausible. Fine-tuning and tool retrieval changed together, so the comparison cannot isolate the effect of training. Start with a short tool list. |
| The [ACEBench leaderboard](https://github.com/ACEBench/ACEBench#leaderboard) reports 40.8% on Normal and 6.5% on Agent for Qwen2.5-3B-Instruct, and 75.9% and 12.5% respectively for 7B. | Even the larger model struggled with multi-turn work. The table gives no language breakdown. These older checkpoints show why Qwen3.5 needs a separate multi-turn test. |
| On the original [τ-bench airline tasks](https://github.com/sierra-research/tau-bench#airline), GPT-4o with tool calling scored 42% on pass¹ and 20% on pass⁴. The [current evaluation](https://github.com/sierra-research/tau2-bench/blob/main/docs/evaluation.md) accepts equivalent final database states. | Report single-run success and consistent success across repeats. Check the transaction history too. Booking and cancelling without permission can leave a deceptively correct final state. |
| [ToolRL](https://github.com/qiancheng0/ToolRL/blob/main/verl/utils/reward_score/rlla.py) rewards matching tool names and parameters. [Ionov and Marshalova](https://aclanthology.org/2026.eacl-srw.21/) report GRPO gains for dialogue state tracking on MultiWOZ and an advantage from tool-oriented initialization for small models. | The closest prior work supports testing GRPO on parts of the workflow. The open question is whether the model carries revised details through to the right transaction. Include SFT before GRPO as a separate comparison. |
| [Fission-GRPO](https://aclanthology.org/2026.acl-long.1880/) describes repeated invalid retries after tool errors. [Ji et al.](https://aclanthology.org/2026.findings-emnlp.458/) study Qwen3.5-4B on next-call prediction with a different training objective. | An improvement in predicting the next call can coexist with unchanged task success. Test recovery after a booking request times out, including the case where the server already committed it. |
| [Traditional Chinese function-calling research](https://aclanthology.org/2025.naacl-industry.9/) reports gains from targeted translation. [Lost in Execution](https://aclanthology.org/2026.acl-long.2039/) identifies translated parameter values as a source of failure even after correct tool selection. | Score user-language fluency separately from machine-readable values. For example, the customer can say “quarto duplo” or “雙人房” while the API requires the same room code. |

Numbers above are project-reported results on distinct tasks. The cited README tables omit evaluation denominators. Paper-only findings above come from publisher abstracts. The [Qwen release](https://github.com/QwenLM/Qwen3.5#news) confirms both sizes. Access to the [2B](https://huggingface.co/Qwen/Qwen3.5-2B) and [4B](https://huggingface.co/Qwen/Qwen3.5-4B) cards was blocked during this review. Their previously cited benchmark scores remain unverified. No reviewed source establishes a booking success rate for either checkpoint in any of the three languages.

### One booking, three languages

**Can we start in English or Chinese?** Yes for debugging and measuring tool use. The reviewed evidence gives no basis to rank the two languages for booking reliability on either checkpoint. Use pt-PT as the primary outcome. English and Traditional Chinese (zh-TW) are paired controls. Hold the hotel, room inventory, tool definitions, clock, prices and simulated failures fixed. Have native speakers check each version for equivalent meaning. Keep API codes stable. Include independently authored local requests as a separate test of natural wording.

| Turn | European Portuguese | English | Traditional Chinese |
|---|---|---|---|
| Request | Queria um quarto duplo no Porto para dois adultos, de 12 a 14 de maio de 2027. | I'd like a double room in Porto for two adults, 12–14 May 2027. | 想訂波多一間雙人房，兩位成人，2027 年 5 月 12 日入住，14 日退房。 |
| After a €240 quote | Afinal, saímos no dia 15. Quanto fica no total? | Actually, we'll check out on the 15th. What's the total? | 改成 15 日退房，總共多少錢？ |
| After a new €360 quote | Sim, confirmo a reserva por 360 € no total. | Yes, I confirm the booking for €360 total. | 好，我確認預訂，總價 360 歐元。 |

The fixture charges €120 per night including taxes. Turn two invalidates the first quote. The assistant must recheck availability and quote **three nights for €360** before asking for confirmation. A pass requires exactly one booking for two adults, check-in `2027-05-12`, check-out `2027-05-15`, the correct room and price, and an accurate reply in the customer's language. If confirmation is replaced by a decline, the correct count is zero. If the last call times out after committing, look up the original request before retrying. A second booking or invented confirmation fails the case.

The [Schema-Guided Dialogue hotel schema](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/blob/master/train/schema.json) distinguishes search from reservation. [CrossWOZ](https://aclanthology.org/2020.tacl-1.19/) supplies Chinese hotel dialogue examples. [Multilingual τ-bench](https://github.com/sierra-research/tau2-bench/blob/main/docs/language-packs.md) provides a parallel evaluation pattern with Brazilian localization in parts of its Portuguese support. Build the pt-PT cases locally. The earlier review's [BFCL-PT-PT](https://huggingface.co/datasets/jgalego/bfcl-pt-pt) and [AMALIA](https://huggingface.co/jgalego/amalia-desenrasca-9b) leads need verification of locale, translation and coverage before use as diagnostics.

### Experiment and stopping rules

1. **Test the integration first.** Pin each released checkpoint, chat template, parser, decoding settings and tool schema. Replay a known-good tool trace without a model. Check one model-generated search, clarification and result-reading turn per language. Log raw proposals and application decisions separately. The server validates dates, occupancy and inventory, binds explicit confirmation to the current quote and reuses one request ID on retries to prevent duplicate writes.
2. **Run a diagnostic pilot.** Five cases in each of eight families across three languages and two model sizes give 240 dialogues per prompt condition. Cover ordinary bookings, missing details, invalid dates or capacity, sold-out rooms, corrections, refusal, failed reads and uncertain writes. Run the unmodified checkpoint with minimal instructions and again with examples. If all languages fail on the same valid trace, check the adapter first. If only localized values fail, test canonicalization before training. Keep pilot cases out of the final test.
3. **Compare six conditions.** Use the two baselines, SFT, direct GRPO from the same released checkpoint without project SFT, SFT followed by DPO and SFT followed by GRPO. Start this follow-up with the single-call study’s selected checkpoint. Match training scenarios and cap total compute for trained variants, including both stages of the hybrid. Record demonstrations, rollout tokens, GPU-hours, latency and cost per successful workflow. Use several training seeds. Track how often every rollout for one prompt earns the same reward. Such groups give no relative preference signal under [GRPO](https://github.com/huggingface/trl/blob/main/docs/source/grpo_trainer.md#computing-the-advantage). If most groups tie at failure, test staged feedback or SFT before spending more on direct GRPO.
4. **Score independently.** Give training credit for progress toward the correct outcome, with a hard failure for an unauthorized or duplicate booking. Cap credit for repeated questions or calls so a loop cannot earn a higher score than a completed task. Keep a separate evaluation checker. Split by underlying scenario before translation or paraphrasing. Reserve unfamiliar wording and unseen combinations separately. Report counts, rates and paired differences by language and family. Score tool choice, argument values, missing-field questions, recovery, final state and native-speaker review of the reply. Count a blocked unsafe proposal as a model error even if the server prevented harm.
5. **Decide before opening the test set.** Select the candidate on validation data. Prefer the simplest method that meets the target. Claim a GRPO gain only if the paired 95% interval for the pt-PT improvement over the strongest non-RL baseline excludes zero in its favor, with no safety regression. Resample independent scenario groups, keeping language versions and repeats together. Report uncertainty across training seeds separately.

### Proposed threshold for a supervised pilot

For the selected system, draw **300 independent pt-PT scenarios** from a predefined target mix. Require a one-sided 95% exact binomial lower bound of at least 95% on first-attempt completion. That takes **292/300** successes. Across all runs require zero unauthorized or duplicate bookings and zero false confirmations. Report booking-required and no-booking cases separately so refusal cannot inflate success. Run each case four times from fresh state and report the fraction passing all four. Only the first attempt enters the 300-case calculation.

Even zero critical incidents on the 300 independent first attempts leaves a one-sided 95% upper bound of **0.994% per scenario** (`1 − 0.05^(1/300)`). This is a proposed simulator gate for supervised testing. Live use needs a risk limit tied to actual booking volume, a larger safety sample and integration testing. An English or Chinese deployment would need its own qualifying sample.

## Evidence scope

The method update screened 40 title or abstract matches across 18 ACL Anthology XML collections and checked community implementations, including NVIDIA When2Call and Hugging Face TRL. The search log records the queries and access limits.

This targeted review combined the original project references with selected ACL Anthology records from 2020 and 2024–2026 and public engineering repositories checked on 13 December 2026. It covers small-model tool use, multilingual execution, hotel dialogue, error recovery and GRPO. It excludes unrelated search and clinical tasks. The matrix identifies the source checked for each claim. For project results, verification covers the linked README or code. The papers behind those projects were not independently reproduced.

[Evidence matrix](research/evidence-matrix.csv) · [Search log](research/search-log.csv) · [Screening decisions](research/excluded-sources.csv) · [Bibliography](research/references.bib)
