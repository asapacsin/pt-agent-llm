# PT-Agent-LLM

Script-driven experiments for first-attempt hotel availability tool calls in European Portuguese, with English and Traditional Chinese comparison cases. The supported read-only tool is `search_hotel(city, check_in, check_out, guests)`. The current project is an experiment harness, not evidence that a model already reaches 95%.

## Business owner review

The [business owner reviewer](agents/business-owner.md) uses GPT-6.3 Astra with high reasoning effort to challenge proposed offers against human staff and inexpensive software. The [product requirements](docs/specs/macau-sft-grpo-product-requirements.md) require this review before recommending a direction.

The [supplier credit recovery proposal](research/macau-credits/README.md) received a simulated **REJECT**. The [review](research/macau-credits/owner-review-01.md) and [seller response](research/macau-credits/owner-response-01.md) explain its unsupported advantage over a targeted clerk. Its financial workbook and owner brief contain scenarios. Actual Macau commercial value remains unverified.

The subsequent [Macau multi-property hotel reservation-change evaluation](research/macau-reservations/README.md) — which also assessed Event/MICE quotation preparation on equal terms — likewise received a simulated **REJECT** ([review](research/macau-reservations/owner-review-01.md), run on the harness's inherited reasoning model with fresh context because `gpt-6.3-astra` was not exposed by the subagent tool). Post-review verification against primary Macau frontline wage records, NVIDIA GeForce data-center licensing, regional WeChat/WhatsApp AI competitors, and realistic enterprise SI costs confirmed a closed price corridor, establishing the Spec §8 decision **`Candidate proven not working within its stated limits`** across all three evaluated standalone Macau $\le 35\text{B}$ SFT→GRPO workflows ([seller response & proof](research/macau-reservations/owner-response-01.md)).

A third evaluation covering the [200 RMB 潤雲 H200 + existing multi-tenant cloud bootstrap business plan](docs/specs/macau-200rmb-h200-business-plan.md) ([Macau bilingual compliance, public procurement tenders, and GBA/Lusophone trade](research/macau-compliance-tenders/README.md)) also received a simulated **REJECT** ([review](research/macau-compliance-tenders/owner-review-01.md), fresh-context inherited model due to the same `gpt-6.3-astra` harness limitation). Primary Macau statistics, 2026 OCR/SaaS rate cards, and arithmetic reconciliation confirmed **`Candidate proven not working within its stated limits`** across all three sub-candidates (**A1** Financial Compliance, **A2** `pcp.gov.mo` Law No. 10/2025 Tenders, and **B** GBA/Lusophone Trade & Customs) as custom $\le 35\text{B}$ SFT→GRPO products ([seller response & proof](research/macau-compliance-tenders/owner-response-01.md)) — bringing cumulative results to **6/6 standalone Macau $\le 35\text{B}$ SFT→GRPO workflows proven not working within stated limits**, while leaving non-RL deterministic workflow software (`Path 2`, outside Spec §1) and high-volume (`≥100k` calls/month) regional enterprise RL deployments as distinct untested hypotheses.

## Environment

The data preparation, schema checks, scoring utilities and unit tests run on CPU with Python 3.10+ and PyYAML. Model inference/training uses PyTorch, Transformers and PEFT. A GPU is not required by the code: `--cpu` selects full-precision CPU mode for small/local models and smoke runs. The 4B experiment on CPU can be slow and needs substantial RAM. For an RTX 4090/5090 experiment, install the PyTorch build matching the installed CUDA driver using the official PyTorch selector, then install `python -m pip install -e '.[train,cuda4]'`. Linux 4-bit QLoRA requires bitsandbytes, which is kept out of the CPU-only training extra. CUDA fit and throughput still need measurement on the target card.

The YAML currently uses the named model's `main` revision as a convenient initial setting. Before a scored experiment, replace it with an immutable Hugging Face commit SHA. Every run records the resolved model revision, tokenizer class, chat-template digest, library versions, seed, device, peak CUDA memory and elapsed time beside its adapter in `run_metadata.json`. Evaluation writes `eval_metadata_<split>.json` separately, and `evaluate.py --adapter PATH` saves its results in that adapter's directory.

## Pilot and independent data

The checked-in cases are a 30-scenario diagnostic pilot; their three translations produce 90 rows but not 90 independent scenarios. Convert and check them with:

```bash
python scripts/prepare_data.py
python -m unittest discover -s tests -v
```

The training-loop tests use a tiny random model on CPU. They are skipped unless the `train` extra is installed.

Before training, supply independently authored JSONL datasets as specified in [data/README.md](data/README.md). Each row's schema and evaluation contract are in [eval/README.md](eval/README.md). Check sample sizes and group leakage with:

```bash
python scripts/prepare_data.py --require-full
```

The full experiment targets 1,600 valid searches and 400 controls for training, 300 plus 100 for validation, and 400 plus 100 for the untouched test. All variants of a scenario and its translations stay in one split. Add native-speaker review and dataset provenance before reporting target-language results.

## Training branches

All data, model generation and training stay in the Python process. No model-serving port or network service is used. Training is a small custom PyTorch loop with PEFT adapters: SFT uses completion-only labels; DPO uses model mistakes on training examples and the frozen SFT policy as its reference; SimPO uses the same mined pairs with length-normalized sequence scores; GRPO samples four completions and uses strict exact-call reward, skipping zero-variance groups. Its loss covers tokens up to and including the first EOS, averaged per completion. The simulator is local parsing and scoring code; it does not execute a hotel search. Model-chosen tool commands execute only under the sandbox described in Sandboxed agent rollouts, which is off by default.

```bash
python scripts/train_sft.py --config configs/experiment.yaml
python scripts/evaluate.py --config configs/experiment.yaml --run sft --split validation --language all
python scripts/evaluate.py --config configs/experiment.yaml --run sft --split train --language all
python scripts/build_hard_training.py --config configs/experiment.yaml
python scripts/train_sft.py --config configs/experiment.yaml --continue-training --data data/hard_train.jsonl
python scripts/build_preferences.py --config configs/experiment.yaml --adapter outputs/sft
python scripts/train_dpo.py --config configs/experiment.yaml
python scripts/train_simpo.py --config configs/experiment.yaml
python scripts/train_grpo.py --config configs/experiment.yaml
python scripts/evaluate.py --config configs/experiment.yaml --run all --split test --language all
# Optional Step 5 / Arm 0 hosted API baseline (Alibaba Model Studio Free Quota, standard sk-... key with Stop-on-Exhaust; never use sk-sp-... Token/Coding Plan keys):
# DASHSCOPE_API_KEY="sk-..." python scripts/evaluate_api.py --config configs/experiment.yaml --model deepseek-v4.1-flash-1214 --split test
# DASHSCOPE_API_KEY="sk-..." python scripts/evaluate_api.py --config configs/experiment.yaml --model glm-5.4 --split test
# DASHSCOPE_API_KEY="sk-..." python scripts/evaluate_api.py --config configs/experiment.yaml --model qwen4-35b-a3b --split test
python scripts/compare_results.py --config configs/experiment.yaml --split test --runs baseline sft continued_sft dpo simpo grpo api_deepseek-v4.1-flash-1214
```

Each branch starts from its specified checkpoint; DPO, SimPO and GRPO start from `outputs/sft`. Continued SFT cases and preference pairs are mined only from errors on the train split. GRPO trains only on complete-call requests: no-call prompts remain in SFT and evaluation until a semantic reply judge is validated. Set data, seed, compute budget and adapter options in the YAML.

### Logs, checkpoints and resuming

Each run writes `train_log.jsonl` to its output directory, and GRPO also samples its generations into `rollouts.jsonl`. Every `save_steps` updates it saves `checkpoints/step-<N>/`. To continue an interrupted run, repeat its command with `--resume`:

```bash
python scripts/train_grpo.py --config configs/experiment.yaml --resume
```

Resuming restores the optimizer, random state and position in the data. It stops with an error if the training settings, dataset or starting adapter changed. Without `--resume`, a run will not start in a directory that already has checkpoints; move its `checkpoints` directory away first.

To compare checkpoints, evaluate each on the validation split. Evaluated checkpoints are kept; others are pruned to the newest `save_total_limit`.

```bash
python scripts/evaluate.py --config configs/experiment.yaml --run grpo --split validation --adapter outputs/grpo/checkpoints/step-50
```

### Experimental GRPO options

Three options in the YAML are off by default, and their effect on this task has not been measured:

- `grpo_kl_beta` penalizes drift from the SFT adapter.
- `grpo_reward: graded` gives failed calls partial credit during training. Evaluation stays strict.
- `grpo_update_epochs` reuses each batch of rollouts for several updates.

To test one, copy the YAML within `configs/`, change that option only, and give the run its own name:

```bash
python scripts/train_grpo.py --config configs/grpo_kl.yaml --output-name grpo_kl
python scripts/evaluate.py --config configs/grpo_kl.yaml --run grpo --split validation --adapter outputs/grpo_kl
python scripts/compare_results.py --config configs/experiment.yaml --split validation --runs sft grpo grpo_kl
```

Check the no-call rows as well as overall accuracy: GRPO never trains on no-call requests, so it can start calling when it should not.

### Sandboxed agent rollouts

Setting `sandbox.enabled: true` makes GRPO rollouts agentic: the model can call `run_shell`, `run_python`, `write_file`, `read_file` and `list_files`, and every call runs inside a [bubblewrap](https://github.com/containers/bubblewrap) namespace with only its own workspace writable, no network and no view of the repository. The hidden cases, reference answers and reward function belong to a separate trusted process that the rollout cannot reach, and only a disclosure-filtered verdict comes back to the training loop. Prompt instructions enforce none of this; the mount namespace does.

This needs Linux with `bubblewrap` installed and does not use Docker. On a host where `bwrap` is missing or cannot create a user namespace, `sandbox.enabled: true` stops at startup instead of falling back to unsandboxed execution, because a silent fallback would produce plausible-looking training results from an unprotected loop. One command provisions and proves the whole chain on a fresh machine:

```bash
bash scripts/setup_sandbox.sh --install --python --preflight --verify
```

It installs bubblewrap through `apt`/`dnf`/`yum`/`apk`/`pacman`, runs a namespace probe and only then lifts the two kernel settings distros use to confine unprivileged user namespaces (`kernel.unprivileged_userns_clone` on Debian, `kernel.apparmor_restrict_unprivileged_userns=0` on Ubuntu 24.04 — nothing is written when the probe already passes, and a root trainer needs neither), builds a venv with the `train` and `dev` extras plus the pilot dataset, opens a real sandbox to check that a command executes and the reward function is unreachable, and finally runs the suite and **fails if any escape probe was skipped**. Add `--cpu-torch` for a machine without a GPU, `--persist` to survive a reboot, `--yes` to be non-interactive. The CI job runs this same script in two steps — `--install --python --preflight --demo`, then `--verify` — so the path you take locally is the path CI takes, and there is one copy of the gate rather than two.

To go from provisioning to one real agentic rollout sequence, `--enable --demo --run` flips `sandbox.enabled` in the config (keeping a `.bak`), writes `configs/sandbox-smoke.yaml` with a two-step budget over four prompts, and runs it — plumbing evidence, not a result. GRPO starts from `outputs/sft`, so `python scripts/train_sft.py --config configs/experiment.yaml` has to have run once; `--demo` reports that prerequisite and `--run` stops rather than failing inside PEFT. A number worth reporting additionally needs the independently authored datasets (`python scripts/prepare_data.py --require-full`) — the checked-in pilot is 30 scenarios.

Confirm the chain on its own with:

```bash
python scripts/check_sandbox.py --config configs/experiment.yaml
```

A managed container platform (Cloud Run, Fly, unprivileged Kubernetes, Lambda) usually forbids `CLONE_NEWUSER` outright, so the probe will not pass there and the sandbox refuses to run; a plain VM or dedicated instance is what this needs.

The escape probes in `tests/test_sandbox.py` run only where `bwrap` exists, so on any other host the suite is green having proved nothing about the sandbox; `--verify` is what turns that around. See the [system design graph](docs/system-design.html) and the [sandbox specification](docs/specs/sandboxed-rollout-execution.md).

### Keeping comparisons fair

Keep runs and final test access separate during model selection.

Evaluation metrics require exactly one correct tool call for a valid search and zero calls for controls. The automatic control score only verifies that a reply exists; it flags semantic review as required. Review no-call answers separately. For a 400-case independent pt-PT search test, report exact counts and a one-sided exact binomial confidence bound; 388/400 is the minimum count for a lower bound of at least 95%. The included pilot cannot establish 95%.

See the [research review](research%20direction%20reveiw.md) and its [evidence matrix](research/evidence-matrix.csv) for the literature basis and known limitations.
