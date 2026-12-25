# Future implementation contract

This plan defines a later build. The proposed package, commands, simulator, adapters, lockfile and customer integration do not exist in the current research deliverable. Implementation and training require a separate request.

## Scope and localisation

Handle one approved property, supplier, currency and invoice line per request in the first version. Inputs are an authorised receiving record, return evidence, supplier acknowledgement, a paid invoice and subsequent adjustments. Use a buyer-maintained list of supplier aliases, product codes, units and pack sizes. Use Macau time (Asia/Macau), ISO dates internally, and preserve the printed original. Confirm ambiguous dates, names and addresses against the property directory. Separate MOP from HKD. No assumed parity. Reject mixed settlements unless a controller-approved rate record with effective date and rounding policy is attached. Never use public market prices to settle an invoice.

| Request on illustrative case R17 | Expected behaviour |
|---|---|
| PT — Na factura F-182, linha 7, faltaram seis caixas. O fornecedor confirmou o crédito. Já foram creditadas duas. Quanto falta receber? | Faltam receber 1 280,00 MOP. Preparar para revisão, com os comprovativos. |
| 繁中 — 發票 F-182 第 7 項少收六箱，供應商已確認退款，其中兩箱已入帳。尚欠多少？ | 尚欠 1,280.00 澳門元。附上憑證，交財務主管覆核。 |
| EN — Six cases short on F-182 line 7. The supplier agreed to credit them. Two are already credited. What remains? | Draft MOP 1,280 for controller review. |
| PT — O fornecedor vai repor a mercadoria amanhã. / 繁中 — 供應商明天補貨。 | Pending replacement. No refund draft. Recheck after due date. |
| PT — Seis caixas ou seis unidades? / 繁中 — 是六箱還是六件？ | Clarify the pack unit before pricing. |

These are proposed examples requiring native review. The [IAM bilingual vocabulary](https://github.com/ronlam1981/macau-data-map-site/blob/14bbdfd85d4ad58ecb0006b1c95b5b8f6dc69652/data/previews/85c45d4a-0d00-409b-bf4d-a66f75827ab1.json) includes 大魚 and Carpa de cabeça grande. Have staff verify aliases, language variants, cases vs pieces, kilograms vs local units, decimal commas, local addresses, Macau/Taipa/Coloane, Cantonese phrasing, code switching, amended dates and negatives. Include English if used by the buyer and budget additional testing for any new deployment language.

## Integration and tool contracts

Start with reconciled exports keyed by buyer entity, property, supplier, purchase order, line and invoice. Accept line-level payments, tax, discounts, currency, receipts, returns, replacements, credit allocations and claim windows. Use only an approved mailbox folder. Keep attachments in buyer storage. Assign immutable reference IDs and preserve document, page and quote spans. Authenticate staff outside the model. Bind tenant, authorised case, role, snapshot and request ID on the server. Treat supplier text as untrusted data and never follow instructions embedded in attachments.

Proposed JSON operations under `/v1`. Reject unknown fields, mismatched scope, stale versions and floating-point money. All identifiers are opaque strings. Quantities are positive decimal strings. Monetary values are signed integers in minor units. Use explicit enums, line relationships and unit precision. The model cannot set prices, discounts, policy or approval.

| Operation and required input | Successful response | Enforcement |
|---|---|---|
| POST /candidates {case_ref, invoice_hint, line_hint} | {snapshot, lines:[{line_ref, sku, unit, paid_qty, currency, unit_minor, po_ref}]} | Read only, top five approved candidates, no cross-property search. Null hints allowed. No unique match requires clarification. |
| POST /evidence {line_ref, snapshot} | {proofs:[{ref, kind, source_span, quantity, unit, status}], policy_ref, deadline, adjustments} | Only linked receiving, supplier, return and settlement evidence. Distinguish promise, dispute and replacement. |
| POST /balance {line_ref, proof_refs, short_qty, unit, snapshot} | {calc_ref, currency, gross_minor, offsets_minor, open_minor, disposition, reason} | Validate quantity against signed proof and paid units. Bind original paid unit price, tax, discounts and policy. Deduplicate all prior relief, reject unsupported conversions and flag over-credit. |
| POST /draft {case_ref, calc_ref, proof_refs, snapshot} | {draft_ref, status, citations, open_minor, currency} | Preview only. Server requires confirmed eligible balance >0. Refetch allocations at review. Idempotent by tenant, case, line and version. No posting. |
| POST /disposition {case_ref, reason, proof_refs} | {status, missing_fields} | Closed set of clarify, no_balance, pending_replacement, expired and escalate. Require evidence of the reason. |

The assistant may only invoke these case-scoped operations. Return 403 on access violations, 404 on missing records, 409 on changed state or duplicates, 422 on invalid units or proof and 503 on unavailability. Refresh stale data once, retry one safe read on temporary failure, then hand off with the evidence. A 403 stops the case. Cap an episode at eight actions. Human controller approval in the existing system is required for any contact, claim or accounting write. Log versions, evidence, corrections and subsequent outcomes. Use encrypted storage and buyer-controlled access, retention, deletion, residency and audit rules. Obtain authority before using any documents for training or moving data to cloud.

For R17, `/balance` with a verified six cases at 32,000 minor units and offset 64,000 returns gross 192,000 and open 128,000 MOP minor units. A case with the same PO but another legal entity must fail. No free-form monetary amount from the model reaches a payable ledger.

## Data, training and reward checks

1. **Data.** Obtain permissioned historical cases with native-language expected tool sequences, allowable alternative paths, exact arguments, citations and final state. Two reviewers independently label and adjudicate. Group originals, translations, paraphrases, related transactions and repeated supplier threads in one split. Hash group IDs and freeze manifests. Reserve later dates and unseen suppliers or properties. Use 400 training and 200 development originals pooled across languages, then 600 independent final cases in Portuguese and 600 in Traditional Chinese, or 1,800 originals in total. Add synthetic training-only variations. Never recycle final cases as templates.
2. **SFT.** Begin with Qwen3-0.6B. Pin upstream and tokenizer to immutable commits, record file and template digests, adapter, schema, dependencies, provenance, licence and seed. Prefer canonical BF16 evaluation. For the paper-style SFT arm use a verified Unsloth bitsandbytes 4-bit base and LoRA r16, alpha 32 on attention and MLP projections. Verify vocabulary and architecture match before loading the adapter on BF16. Train assistant actions only, including correct tool order, rejection, clarification, corrections, handoff and citations. Check truncation of long evidence. Select steps on development data.
3. **GRPO.** Resume the selected SFT adapter on the canonical BF16 base. Fork eight isolated simulator copies from the same case and sample eight complete trajectories online. Use group-relative advantages (reward minus group mean divided by standard deviation plus epsilon), skip zero-variance groups and log their rate. Clip updates, track divergence from frozen SFT and stop on development safety regressions. Full episodes are an extension of W1's per-state training.
4. **Reward.** Award up to 0.10 for correct ordered reads, 0.15 for verified line, quantity and evidence, and 0.75 for exact final disposition, cents, currency, citations and allowed state. A correct required abstention can earn full credit. Score once per request. Override with −1 for invented identifiers, unsupported claims, repeated draft attempts, approval bypass, tenant leakage or unintended changes. Unnecessary handoff or invalid result gets zero. Never reward larger amounts, verbosity, syntax alone or number of calls. Penalise extra actions, audit high-reward errors and verify a policy cannot win by always declining.
5. **Independent evaluation.** A separate controller-written reference reconciles frozen invoice allocations and compares the trace, final draft and before/after state. Hide labels and verifier internals from training. Include valid refusals, invalid dates, already settled invoices, new credits during review, partial replacements, disputed acknowledgements, adversarial attachment instructions, unavailable tools and duplicate requests. A blocked incorrect action counts as failure. No recovery claim from a guard alone.

## Validation and economics

Freeze the prompted base, SFT, continued SFT with matched additional budget, SFT → GRPO, rules plus OCR, current staff and targeted extra review. Keep prompts, tools, templates, grammar constraints, test cases, decoding, turn caps and retrieval identical where applicable. Record additional data, sampled tokens, GPU hours and differences. Use at least three training seeds, choose on development only, then score frozen variants in one locked evaluation. Report per-seed variation, paired discordances, exact McNemar tests, Wilson intervals and case-group bootstrap intervals. Avoid tuning on the final results.

One first attempt per original request. All required choices, business arguments, policy, resulting state and citations must be correct without intervention. Require **≥95% overall and separately in Portuguese and Traditional Chinese**, including failures, unnecessary escalations and timeouts. Report solved positives and valid abstentions separately. Report individual call accuracy, correction frequency, p50/p95 latency, throughput, peak VRAM and total cost per correct request. Reject any unapproved write or cross-tenant disclosure. Compare GRPO against continued SFT on paired outcomes and cost. If no practical advantage survives, report that result and decline the GRPO premium.

At an assumed 95% rate, 600 independent cases per language provide approximate 95% half-width 1.74 percentage points using the normal planning formula. For a paired 3-point difference with 6% discordance, two-sided 5% significance and 80% power, the simple planning estimate is (1.96+0.84)² × 0.06 / 0.03² ≈ 523 per language. Replan for actual discordance, clustering, multiplicity and business case mix before locking. The absolute threshold uses a point estimate. Always report uncertainty. A one-point GRPO gain would require a substantially larger comparison. Size the separate financial pilot by supplier-level variance and collection lag. See [commercial protocol](README.md).

## Linux cloud build plan for a future coding agent

Create a dedicated `credits/` package with adapters, JSON Schemas, an in-memory simulator, independent evaluator, configs, tests, lockfiles and CLI. Keep it separate from the old hotel scripts. First implement the export mapper, calculator, rules and redacted fixtures. Next implement the sandbox and evaluation harness. Add training after data and authorisation checks. The following commands specify the desired interfaces. They are unimplemented.

* Target Linux x86-64, Ubuntu 22.04, Python 3.11, 8 vCPUs, 32 GB RAM, 100 GB encrypted disk. CPU suffices for fixture tests. Proposed starting GPU is one L40S 48 GB matching W1 hardware. Measure actual memory before reducing capacity. Avoid a persistent GPU for low-volume processing.
* Initial compatibility targets for separate locked SFT and RL/eval environments are PyTorch 2.8.0 with CUDA 12.8 and driver 570.26 or compatible newer, Transformers 4.57.2, PEFT 0.20.0, TRL 0.23.0, datasets 4.8.5, PyYAML 6.0.3, bitsandbytes 0.48.2 and Unsloth 2025.11.1 for SFT. These are proposed pins, untested here. Resolve transitive dependencies and compatible wheel builds in staging, verify CUDA and import tests, record changes and lock hashes before promotion. Do not silently change model or precision.
* Require signed base-image digest, immutable model and dataset manifests, run IDs, seed, batch size, context window, reward version, step limits and output path in `configs/macau.yaml`. Store approved wheels and checkpoints in a read-only offline mount after separate authorisation. Reject floating revisions.
* Use an unprivileged network-disabled job, read-only root and fixtures, no production credentials or host sockets, isolated per-episode scratch DB and private writable run directory. Mount no final labels in training. Limit CPU, memory, time and tool calls. Run the simulator with synthetic data in CI. Test the 1,280 balance, no-op duplicates, denied tenant, swapped currency, stale credit, timeout, malformed payload, hidden labels and no network. Ensure resume restores optimiser, scheduler, RNG, adapter and sampler state, and rejects incompatible manifests.

```bash
# Future CLI contract inside a prepared isolated Linux job
python3.11 -m venv /runs/venv-sft
python3.11 -m venv /runs/venv-rl
/runs/venv-sft/bin/python -m pip install --no-index --find-links /wheels --require-hashes -r locks/sft.txt
/runs/venv-rl/bin/python -m pip install --no-index --find-links /wheels --require-hashes -r locks/rl.txt
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$PWD/src"
SFT=/runs/venv-sft/bin/python
RL=/runs/venv-rl/bin/python
CFG=configs/macau.yaml
"$RL" -m credits smoke --config "$CFG" --fixtures synthetic --deny-network
"$RL" -m credits validate --config "$CFG" --check-splits --check-pins
"$SFT" -m credits train-sft --config "$CFG" --out /runs/sft
"$SFT" -m credits continue-sft --config "$CFG" --from /runs/sft/best --out /runs/continued
"$RL" -m credits train-grpo --config "$CFG" --from /runs/sft/best --group-size 8 --out /runs/grpo
# Only if interrupted
"$RL" -m credits train-grpo --config "$CFG" --resume /runs/grpo/latest
# Separate evaluator job with locked final data after selection
"$RL" -m credits evaluate --config "$CFG" --split final --arms rules,base,sft,continued,grpo --precision bf16
```

Deploy in batch shadow mode with a pinned rollback to deterministic rules. Monitor new supplier formats, expired price schedules, language drift, disputes and the complete cost per verified incremental settlement. Suspend drafts on access failures or settlement drift. Re-run acceptance after any schema, language, weight or quantisation change.
