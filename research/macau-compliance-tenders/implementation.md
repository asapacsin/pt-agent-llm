# Future Implementation, Tool Contracts & Multi-Tenant Linux Deployment Blueprint (Candidate A2: Macau `pcp.gov.mo` Law No. 10/2025 Tender Compliance Pre-Check)

> **Documentation-Only & Rejected-Direction Notice ([macau-sft-grpo-product-requirements.md](../../docs/specs/macau-sft-grpo-product-requirements.md) §6 & §8):** This blueprint specifies the technical architecture, tool API contracts, `pt`/`zh-Hant` localization protocol, 5-arm ablation design, PDPA firewall, and Linux multi-tenant `vLLM` + 潤雲 training commands for reference only. Following independent review ([owner-review-01.md](owner-review-01.md), **`REJECT`**) and empirical verification ([owner-response-01.md](owner-response-01.md)), Candidate A2 as a custom $\le 35\text{B}$ SFT→GRPO product is **`Candidate proven not working within its stated limits`**. Do **not** execute training or weight downloads from this blueprint.
>
> **Post-Review Technical Erratum (Caught in `owner-review-01.md`):** Real Macau government tender annexes, stamped addenda, and `pcp.gov.mo` Art. 62 notices frequently include **image-only scanned PDFs**. Any future **non-RL** deterministic workflow prototype (Path 2, outside Spec §1) would require an OCR pre-pass (`PaddleOCR-VL` / commercial OCR) before `PyMuPDF` clause chunking and fuzzy-aligned citation verification rather than pure text extraction.

---

## 1. Strict Separation: What Ordinary Software Owns vs. What the ≤8B Model Learns

Consistent with `T1` (`arXiv:2610.03213`), `W1` (Aug 2026), `P4IR` (`arXiv:2606.22402v2`), `Evon` (`arXiv:2610.15371v1`), and `51job` (`arXiv:2612.04106v1`), **the ≤4B–8B model NEVER performs arithmetic, deadline calendar math, legal certification, or long-context 100-page reading in one pass**:

| Layer | Component | Deterministic Code or Learned Model? | Concrete Responsibility |
|---|---|---|---|
| **L1. Public Tender Ingestion** | `pcp.gov.mo` / `dsop.gov.mo` / `dst.gov.mo` watcher + `PyMuPDF` clause chunker *(needs OCR pre-pass for scanned/stamped annexes)* | **100% Deterministic Python** | Polls public `pcp.gov.mo` notices & Art. 62 3-working-day clarifications/errata; splits PDFs into `≤2,000`-token indexed chunks `(doc_sha256, page_no, clause_id, text_hash)` (prevents `Evon` 128K long-context collapse) |
| **L2. Stage-1 Scope & Escalation Gate** | `Qwen3-4B` (BF16 base + LoRA adapter `tender_gate_v1`) | **Learned (`SFT → GRPO` candidate; `T1` analogue)** | Binary/bounded classification per chunk: does this clause impose a mandatory Law No. 10/2025 / tender requirement, scoring criterion, or bilingual discrepancy? Escalates ambiguous/high-risk legal clauses (`requires_legal_review=true`) |
| **L3. Stage-2 Grounded Field Extraction** | `Qwen3-4B` (shared BF16 base + LoRA adapter `tender_extract_v1`, no-CoT per `J1`) | **Learned (`SFT → GRPO` candidate; `W1`/`R1` analogue)** | Calls strictly typed read-only tools returning verbatim quote span `(page_no, start_char, end_char)`, requirement category, raw bond text, raw deadline text, and language tag (`zh-Hant` / `pt` / `en`) |
| **L4. Deterministic Macau Verification Engine** | Pure Python validator (zero LLM math) | **100% Deterministic Python** | 1) **Exact substring check:** strips any extracted obligation whose quote does not match verbatim in `doc_sha256` at `page_no` and flags `[UNVERIFIED]`; 2) **Asia/Macau (UTC+8) calendar & Law 10/2025 deadlines** (≥15 working days public tender / ≥3 working days consultation; Art. 13 first-third clarification window); 3) **Currency & BOQ engine** separating `MOP`, `HKD` (AMCM `1 HKD = 1.03 MOP` peg), `RMB`, verifying `unit_price × qty == line_total` and grand totals; 4) **Company Vault expiry check** (`M/1`, `M/8`, Commercial Reg, DSF no-tax-debt consent, experience proof letters ≥ threshold); 5) **Law 10/2025 Arts. 8 & 14–17 envelope/encryption/initialing checklist** (`文件` vs. `投標書` inner envelopes, seal stamps, page-1 initials) |
| **L5. Mandatory Human Sign-Off UI** | Macau-hosted web console | **Human Bid Manager / QS** | Side-by-side `zh-Hant` ↔ `pt` clause viewer with clickable source-page highlights; mandatory human sign-off before export; logs anonymized edits strictly with tenant opt-in |

> **Architectural Candor (Critical for Spec §2 & §6):** Notice that **L1, L4, and L5** deliver the private-data protection (Company Vault, BOQ math, M/1 & M/8 expiry) with **zero LLM usage**, while **L2 and L3** process **100% public `pcp.gov.mo` tender PDFs containing zero personal or proprietary client data**. Consequently, the 5-arm ablation in Section 4 **must** include **Arm 0: Ordinary Deterministic Software (L1+L4+L5) + Frontier Cloud API (e.g., Claude Sonnet / DeepSeek / Qwen-Max at MOP 8–49/client/yr)** on identical test cases.

---

## 2. Proposed Tool & JSON API Contracts (Read-Only Extraction & Verification)

All model outputs are constrained to strict JSON tool calls; **no write/submission tool exists** (zero autonomous bid submission or legal advice):

### Tool 1: `classify_tender_clause` (Stage-1 Gate)
```json
{
  "name": "classify_tender_clause",
  "description": "Classify an indexed Macau public tender clause chunk for mandatory compliance, scoring criteria, or mandatory human legal escalation.",
  "parameters": {
    "type": "object",
    "required": ["doc_sha256", "chunk_id", "language", "clause_class", "requires_human_specialist"],
    "properties": {
      "doc_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
      "chunk_id": {"type": "string"},
      "language": {"type": "string", "enum": ["zh-Hant", "pt", "en", "mixed"]},
      "clause_class": {
        "type": "string",
        "enum": ["mandatory_qualification", "envelope_or_submission_format", "deadline_or_validity", "bond_or_guarantee", "scoring_criterion", "technical_spec", "non_actionable_boilerplate"]
      },
      "requires_human_specialist": {"type": "boolean"}
    },
    "additionalProperties": false
  }
}
```

### Tool 2: `lookup_law_10_2025_rule` (Read-Only Statutory Index)
```json
{
  "name": "lookup_law_10_2025_rule",
  "description": "Retrieve canonical Traditional Chinese and Portuguese statutory text for Macau Law No. 10/2025 or Admin Reg No. 19/2026.",
  "parameters": {
    "type": "object",
    "required": ["statute_id", "article_number", "language"],
    "properties": {
      "statute_id": {"type": "string", "enum": ["LAW_10_2025", "REG_ADM_19_2026", "LAW_5_2020_MIN_WAGE"]},
      "article_number": {"type": "integer", "minimum": 1, "maximum": 160},
      "language": {"type": "string", "enum": ["zh-Hant", "pt"]}
    },
    "additionalProperties": false
  }
}
```

### Tool 3: `record_verified_requirement` (Grounded Obligation Extraction)
```json
{
  "name": "record_verified_requirement",
  "description": "Emit one structured Macau tender requirement anchored to an exact verbatim source span. Deterministic engine rejects any unverified span.",
  "parameters": {
    "type": "object",
    "required": ["doc_sha256", "page_no", "verbatim_quote", "obligation_type", "response_language", "raw_value", "currency_raw"],
    "properties": {
      "doc_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
      "page_no": {"type": "integer", "minimum": 1},
      "verbatim_quote": {"type": "string", "minLength": 5, "maxLength": 400},
      "obligation_type": {
        "type": "string",
        "enum": ["m1_or_m8_tax_form", "dsf_no_tax_debt_consent", "commercial_reg", "local_staff_ratio", "experience_proof", "bid_bond", "submission_deadline_macau", "bid_validity_days", "a4_signed_boq", "envelope_or_encryption_rule", "other_mandatory"]
      },
      "response_language": {"type": "string", "enum": ["zh-Hant", "pt"]},
      "raw_value": {"type": "string"},
      "currency_raw": {"type": "string", "enum": ["MOP", "HKD", "RMB", "USD", "EUR", "NONE"]}
    },
    "additionalProperties": false
  }
}
```

---

## 3. Hard PDPA Firewall (潤雲 Training vs. Macau Multi-Tenant Production)

Under Macau **Law No. 8/2005 (Personal Data Protection Act, Articles 19–20)**, cross-border personal data transfers lack a blanket adequacy white list, and **Law No. 13/2019 (Cybersecurity Law)** mandates strict local audit/log retention for critical infrastructure operators:

- **潤雲 (Mainland China Cloud — 200 RMB / 30 H200-hr Budget):** Receives **ONLY** 100% public Macau statutory texts (`Boletim Oficial` Law No. 10/2025, Admin Reg No. 19/2026) and public blank tender notices/specifications scraped from `pcp.gov.mo`, `dsop.gov.mo`, `dst.gov.mo`, `um.edu.mo`, plus fully synthetic mock company profiles (fake tax IDs, synthetic names). **ZERO** customer BOQs, staff IDs, bank guarantees, or private bids ever leave Macau. Only small LoRA weight adapters (`~60–150 MB` `.safetensors`) transfer to Macau.
- **Founder's Macau Multi-Tenant Cloud:** Hosts tenant-isolated PostgreSQL/object storage (Company Vault, private BOQs, audit trails), deterministic Python verifier (L4), and `vLLM` serving the frozen BF16 base model + shared vertical LoRA adapter (no cross-tenant KV-cache sharing).

---

## 4. Model, Dataset, Reward & 5-Arm Ablation Plan (Spec §6)

### 4.1 Candidate Model & Checkpoint Pinning
- **Primary Model:** `Qwen/Qwen3-4B` (dense, `4,088,528,384` total & active params, **Apache 2.0**), BF16 weights (`~8.2 GB` VRAM), LoRA `r=32, alpha=64` on `q/k/v/o/gate/up/down_proj` (`1.62%` trainable params, matching `51job` `J1`), pinned by immutable Hugging Face commit SHA in `configs/macau_tender.yaml` with `run_metadata.json` logging tokenizer hash, chat template SHA-256, library versions, seed, GPU memory, and wall-clock time.
- **Fallback Scale Check:** `Qwen/Qwen3-8B` (8.2B dense, Apache 2.0) or `google/gemma-3-4b-it` (4.3B dense) only if `Qwen3-4B` plateaus `<95%` on validation.

### 4.2 Dataset Design, Split Hygiene & `pt`/`zh-Hant` Localization Plan
- **Independent Source-Document Splitting (Zero Leakage):** Split strictly by `tender_id` (all annexes, `zh-Hant` and `pt` versions, clarifications, and paraphrases of one tender stay in the same split):
  - **Training:** `600` independently double-reviewed public Macau tender clause cases (`300 zh-Hant`, `300 pt`, covering valid obligations, ambiguous clauses, missing fields, bilingual discrepancies, expired thresholds, and non-actionable boilerplate controls).
  - **Validation:** `200` cases (`100 zh-Hant`, `100 pt`).
  - **Untouched Final Test:** `800` cases (`400 zh-Hant`, `400 pt`) — sized per exact one-sided binomial bound so **$\ge 388/400$** per language is required for a 95% lower confidence bound $\ge 95\%$.
- **Independent Expert Annotation (Per `N1` `arXiv:2610.32572`):** Never use unreviewed `Qwen3-32B` teacher drafts as SFT ground truth. Every training and test label must be reviewed by a bilingual Macau procurement/legal annotator (dual-review on 100% of test split, Cohen's $\kappa \ge 0.85$ required).

### 4.3 Verifiable GRPO Reward & Anti-Hacking Guardrails
Starting from the best validation LoRA SFT checkpoint (re-initialized fresh from frozen base on every quarterly retrain — never stacking GRPO on GRPO):
$$R(y) = R_{\text{schema}} + R_{\text{span}} + R_{\text{lang}} + R_{\text{exact}} - P_{\text{halluc}} - P_{\text{unnec\_handoff}}$$
1. **Hard Format Gate ($R_{\text{schema}}$):** `-1.0` if JSON schema invalid or tool name unknown (dominates all positive rewards, per `RSAT`).
2. **Verbatim Grounding Gate ($R_{\text{span}}$):** `+0.25` iff `verbatim_quote` matches exact text on `page_no` of `doc_sha256`; `-1.0` penalty (`P_halluc`) for fabricated `doc_sha256`, invalid `page_no`, fabricated article ID, or non-verbatim quote.
3. **Strict Target-Language Reward ($R_{\text{lang}}$):** `+0.15` iff `response_language` matches prompt/document target language (`zh-Hant` vs. `pt`), `-0.5` penalty for English or Simplified-Chinese script drift (directly countering `Evon` `E1` `8.7% → 91.7%` language collapse).
4. **Exact Business Outcome ($R_{\text{exact}}$):** `+0.60` iff `obligation_type`, normalized `raw_value`, and `currency_raw` exactly match the independently verified ground truth.
5. **No Reward-Hacking by Over-Escalation ($P_{\text{unnec\_handoff}}$):** `-0.5` penalty if `requires_human_specialist=true` on a solvable standard clause (Spec §5: unnecessary handoff counts as failure).
6. **Zero-Variance Filtering & KL Control:** Sample `G=8` rollouts per prompt, skip zero-variance groups, apply `kl_beta = 0.04` (per `P4IR`), and track boilerplate control rows separately to prevent false tool firing.

### 4.4 Mandatory 5-Arm Matched-Condition Ablation (Spec §6)
Before any production promotion, evaluate all five arms on the untouched `800`-case (`400 zh-Hant` + `400 pt`) test split with paired McNemar tests and 3-seed variance:
- **Arm 0 (Inexpensive Non-RL Baseline — Spec §2/§6):** Ordinary deterministic software (L1+L4+L5) + prompted Frontier Cloud API (`Claude Sonnet` / `DeepSeek` / `Qwen-Max`) on the same public zero-PII chunks (disclosing per-tender API cost).
- **Arm 1:** Prompted frozen base `Qwen3-4B` (BF16, zero-shot + JSON grammar constraint).
- **Arm 2:** `Qwen3-4B` LoRA SFT (BF16).
- **Arm 3:** `Qwen3-4B` Continued LoRA SFT (matched token/GPU budget to Arm 4, per `L1` Dialpad).
- **Arm 4:** `Qwen3-4B` LoRA SFT → Verifiable GRPO (`G=8`, BF16; plus separate paired BF16 vs. FP8 serving check).
- **Release Gate:** Custom SFT→GRPO (Arm 4) may ship **only if** it achieves $\ge 95\%$ end-to-end exact requirement extraction overall, $\ge 95\%$ in `zh-Hant`, $\ge 95\%$ in `pt`, $<1\%$ missed mandatory requirements, beats Arm 2/Arm 3 with $p<0.05$, **AND** delivers a positive total-cost advantage over Arm 0!

---

## 5. Linux Cloud Deployment & 潤雲 Training Blueprint (Documentation Only)

### 5.1 Environment & Hardware Specification
- **Offline Training Node (潤雲, 200 RMB / 30 H200 hrs promo; fallback 12.55 RMB/hr H200 + 2.29 RMB/hr RTX 5090):**
  - OS: Ubuntu 24.04 LTS, CUDA 12.6, Python 3.12.
  - GPU: 1× NVIDIA H200 141 GB HBM3e (or 1× RTX 5090 32 GB for SFT/eval blocks).
  - Pinned stack (do not install during research phase): `torch==2.6.0+cu126`, `transformers==4.51.3`, `peft==0.15.2`, `trl==0.16.1`, `vllm==0.8.4`, `pymupdf==1.25.5`, `pydantic==2.11.3`.
- **Production Serving Node (Founder's Existing Macau Multi-Tenant Cloud):**
  - GPU host: 1× NVIDIA L40S 48 GB or L4 24 GB (data-center-licensed GPU; **no GeForce RTX consumer cards** due to NVIDIA EULA prohibition on commercial data-center deployment).
  - CPU app host: 4 vCPU, 16 GB RAM, encrypted NVMe, Macau-resident PostgreSQL 16 with row-level tenant isolation (RLS) + append-only audit log table.

### 5.2 Planned Commands (For Future Implementation Request Only — DO NOT RUN NOW)
```bash
# 1. Isolated data integrity & zero-leakage split check (CPU)
python scripts/prepare_tender_data.py --input data/macau_tenders_reviewed.jsonl --require-full --check-pii-free

# 2. Smoke test deterministic Law 10/2025 verifier & BOQ engine (CPU)
python -m unittest discover -s tests/tender_verifier -v

# 3. Block B1 (2 H200 hrs): Zero-shot base eval (Arm 1)
python scripts/evaluate.py --config configs/macau_tender.yaml --run base --split validation --language all

# 4. Block B3 (4 H200 hrs): BF16 LoRA SFT (Arm 2) + matched continued SFT (Arm 3)
python scripts/train_sft.py --config configs/macau_tender.yaml --seed 42
python scripts/train_sft.py --config configs/macau_tender.yaml --continue-training --output-name sft_matched

# 5. Block B4 (4 H200 hrs): Verifiable GRPO against isolated Python simulator (Arm 4; resumable)
python scripts/train_grpo.py --config configs/macau_tender.yaml --kl-beta 0.04 --num-generations 8 --resume

# 6. Final 5-arm paired evaluation on untouched test split (incl. Arm 0 Frontier API)
python scripts/compare_results.py --config configs/macau_tender.yaml --split test --include-arm0-api

# 7. Production Macau Multi-Tenant Serving (frozen BF16 base + vertical LoRA, no cross-tenant data leak)
vllm serve Qwen/Qwen3-4B \
  --revision <PINNED_COMMIT_SHA> \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --enable-lora \
  --max-loras 4 \
  --lora-modules tender-macau-v1=/srv/adapters/tender_macau_v1 \
  --host 127.0.0.1 --port 8000
```
