# Future Implementation, Localisation & Linux Deployment Plan

**Status: Reference architecture specification only — NOT authorised for build.** Following [independent business owner review (`REJECT`)](owner-review-01.md) and [post-review empirical verification](owner-response-01.md), this standalone Macau-market direction reached the Spec §8 decision **`Candidate proven not working within its stated limits`** (see [README.md](README.md) §5). Per [the product requirements](../../docs/specs/macau-sft-grpo-product-requirements.md), no model weights have been downloaded, no training or GRPO runs have been executed, and no benchmarks have been reproduced. This blueprint is preserved as the Spec §6/§8 deliverable documenting the tools, localisation, ablation, and Linux stack evaluated during direction selection.

---

## 1. Product Architecture & Tool Boundary

The product is an **On-Premise Bilingual Reservation-Change & Cancellation-Policy Desk Assistant** for a **Macau multi-property hotel group / integrated resort reservations center** (target: 2,500–6,000+ rooms, high-volume WeChat / WhatsApp / Email / B2B travel-agency reservation-change queue).

### Strict Separation of Learned Decisions vs. Deterministic Software

Because published RL record `W1 eval-0031` demonstrated a 0.6B model mis-copying a tool-returned price (`21.59` → `1.59`), and `S1` showed 74% failure on unseen blocked escalations, **ordinary deterministic software owns 100% of money, dates arithmetic, taxes, exchange rates, cancellation cutoffs, and PMS write permissions**:

```text
Inbound Guest / B2B Agent Message (WeChat / WhatsApp / Email; zh-Hant / Yue / zh-Hans / pt / en)
   │
   ▼
[Deterministic Pre-Filter & PII Tokeniser]
   • Strips prompt-injection delimiters, normalises Asia/Macau timestamps & confirmation patterns
   │
   ▼
[Stage 1: Scope & Authorisation Gate — Gemma 3 4B (BF16, SFT → Dr. GRPO, aligned to T1)]
   • Binary + structured triage: TIER1_BOUNDED_LOOKUP vs ESCALATE_TO_HUMAN vs CLARIFY_MISSING_ID
   • Immediately escalates: typhoon/force-majeure waivers, VIP/casino-comp overrides, multi-room split
     folios, chargeback/dispute threats, OTA-locked non-modifiable bookings, prompt injections
   │
   ▼ (only if TIER1_BOUNDED_LOOKUP)
[Stage 2: Grounded Read-Only Tool Caller — Qwen3-0.6B (BF16, SFT → GRPO, aligned to W1)]
   • Emits strictly schema-validated read-only calls:
       1. lookup_reservation(confirmation_no, guest_surname_or_last4)
       2. get_rate_and_cancel_policy(hotel_id, reservation_id, requested_action, new_check_in, new_check_out, room_type_code)
   │
   ▼
[Stage 3: Deterministic Macau Policy, Tax & FX Engine (Pure Python — Zero LLM Arithmetic)]
   • Reads live PMS snapshot via Oracle OPERA Cloud OHIP (or OPERA 5 / Shiji read-only adapter)
   • Evaluates Asia/Macau (UTC+8) cancellation/modification cutoff deadlines
   • Computes base room delta + 10% service charge + 5% Macau Tourism Tax (Law No. 8/2021; service
     charge <=10% excluded from Tourism Tax base per DSF Form M/7 guidance; waived charges flagged)
   • Separates MOP and HKD amounts using identified AMCM middle peg (1 HKD = 1.03 MOP) or buyer's
     explicitly dated contract FX table; logs FX source & timestamp
   • Renders staff-approval draft card + bilingual guest reply draft (matching inbound language)
   │
   ▼
[Human Reservations Agent 1-Click Approval Console]
   • Agent reviews source PMS fields, deterministic breakdown & draft reply → Approve / Edit / Reject
   • Every edit, rejection, escalation and repeat contact is logged for accuracy & delivery-cost audit
   • ZERO autonomous PMS writes or unapproved guest sends
```

---

## 2. Proposed Tools & JSON API Contracts

All model-callable tools are **strictly read-only**. Write operations (`commit_pms_change`) exist **only** behind human-authenticated RBAC endpoints outside the model's tool schema.

### Tool 1: `classify_reservation_scope` (Stage 1 — `Gemma 3 4B`)
```json
{
  "name": "classify_reservation_scope",
  "description": "Determine whether an inbound reservation message is safe and complete for Tier-1 read-only policy lookup.",
  "parameters": {
    "type": "object",
    "required": ["decision", "detected_language", "reason_code"],
    "properties": {
      "decision": {
        "type": "string",
        "enum": ["TIER1_BOUNDED_LOOKUP", "CLARIFY_MISSING_INFO", "ESCALATE_TO_HUMAN"]
      },
      "detected_language": {
        "type": "string",
        "enum": ["zh-Hant", "zh-Hans", "pt", "en", "mixed"]
      },
      "reason_code": {
        "type": "string",
        "enum": [
          "VALID_TIER1_DATE_CHANGE",
          "VALID_TIER1_CANCEL_QUOTE",
          "VALID_TIER1_ROOM_TYPE_QUOTE",
          "MISSING_CONFIRMATION_OR_DATES",
          "WAIVER_OR_EXCEPTION_REQUEST",
          "VIP_OR_COMP_BOOKING",
          "MULTI_ROOM_OR_GROUP_BLOCK",
          "OTA_CHANNEL_LOCKED",
          "SUSPECTED_PROMPT_INJECTION",
          "OUT_OF_SCOPE"
        ]
      }
    },
    "additionalProperties": false
  }
}
```

### Tool 2: `lookup_reservation` (Stage 2 — `Qwen3-0.6B`, Read-Only)
Maps internally to Oracle OPERA Cloud OHIP `GET /rsv/v1/hotels/{hotelId}/reservations/{reservationId}` (or confirmation search via `GET /rsv/v1/hotels/{hotelId}/reservations?confirmationNumberList=...`) and buyer's OPERA 5 / Shiji read-only bridge.
```json
{
  "name": "lookup_reservation",
  "description": "Retrieve read-only reservation summary, channel source, current dates, room type, rate plan and currency.",
  "parameters": {
    "type": "object",
    "required": ["confirmation_no", "verification_hint"],
    "properties": {
      "property_code": { "type": "string", "description": "Optional canonical Macau property code (e.g., MO_PROP_01)." },
      "confirmation_no": { "type": "string", "pattern": "^[A-Z0-9-]{5,24}$" },
      "verification_hint": { "type": "string", "description": "Guest surname or last 4 digits of phone/email from inbound thread." }
    },
    "additionalProperties": false
  }
}
```
**Software response contract** returns `reservation_id`, `hotel_id`, `channel_type` (`DIRECT_WEB`, `WECHAT_MINI`, `B2B_AGENCY`, `OTA_EXPEDIA`, `OTA_TRIP`, `VIP_COMP`), `modifiable_by_desk` (boolean), `check_in_date` (`YYYY-MM-DD`), `check_out_date`, `room_type_code`, `rate_plan_code`, `booking_currency` (`MOP` | `HKD`), `cancellation_deadline_macau_iso` (`+08:00`), and `verification_matched` (boolean). If `verification_matched == false` or `modifiable_by_desk == false`, deterministic software immediately halts and forces `ESCALATE_TO_HUMAN`.

### Tool 3: `check_change_options` (Stage 2 — `Qwen3-0.6B`, Read-Only)
Maps internally to OHIP `GET /par/v1/hotels/{hotelId}/availability` and `Retrieve Specific Rate Plan With Cancel Policy` (OHIP Content API, Oct 2026).
```json
{
  "name": "check_change_options",
  "description": "Query live room availability and policy parameters for a verified reservation change or cancellation quote.",
  "parameters": {
    "type": "object",
    "required": ["reservation_id", "requested_action"],
    "properties": {
      "reservation_id": { "type": "string", "description": "Exact ID returned by lookup_reservation; software rejects fabricated IDs." },
      "requested_action": { "type": "string", "enum": ["DATE_CHANGE", "CANCEL_QUOTE", "ROOM_TYPE_QUOTE"] },
      "new_check_in": { "type": "string", "format": "date", "description": "ISO date in Asia/Macau; required for DATE_CHANGE." },
      "new_check_out": { "type": "string", "format": "date", "description": "ISO date in Asia/Macau; required for DATE_CHANGE." },
      "target_room_type": { "type": "string", "description": "Optional canonical room category code." },
      "display_currency": { "type": "string", "enum": ["MOP", "HKD", "BOTH"] }
    },
    "additionalProperties": false
  }
}
```

### Deterministic Engine Output (Not Generated by Model): `DraftChangeProposal`
Generated strictly by verified Python business rules from PMS payloads:
- `original_total_mop`, `original_total_hkd`, `new_base_rate_mop`, `service_charge_10pct_mop`, `tourism_tax_5pct_mop` (applied strictly to taxable base per Law No. 8/2021 & DSF Form M/7 guidance; 10% service charge excluded from tax base), `penalty_fee_mop`, `net_delta_mop`, `net_delta_hkd`, `fx_rate_used` (e.g., `1.0300`, `source: "AMCM_LINKED_PEG"` or `"PROPERTY_CONTRACT_TABLE"`, `effective_date`), `cutoff_timestamp_macau` (`Asia/Macau`, `UTC+8`), `policy_citation_id`, and `approval_token` (single-use HMAC bound to staff user ID).

---

## 3. Portuguese & Traditional Chinese Localisation Plan (Spec §3)

Because all qualifying $\ge 95\%$ literature (`T1`, `W1`, `SQ`) is in English, **Macau multilingual performance is unvalidated** and requires a dedicated native-authored adaptation programme (explicitly avoiding naïve machine translation of English tool datasets, which `T-Tech` / Luo et al. 2026 show breaks argument values and enums):

1. **Languages & Regional Registers**:
   - **Traditional Chinese (`zh-Hant-MO`) & Colloquial Cantonese**: Must cover Macau/Hong Kong hospitality vocabulary (`改期`, `取消預訂`, `退房/延遲退房`, `手續費`, `旅遊稅`, `雙床房/大床房`, `唔該幫我改去下個禮拜五`, `落單號`, `可唔可以免手續費`, `澳門幣/葡幣` vs `港幣/港紙`).
   - **Simplified Chinese (`zh-Hans`)**: Required for Mainland GBA WeChat guests (over 70% of Macau arrivals; e.g., `修改入住日期`, `全额退款`, `携程/官网订单`, `澳门元`).
   - **Portuguese (`pt-MO` / `pt-PT`)**: Required for Macau SAR official language compliance, Lusophone visitors, local civil-service/institutional bookings, and Portuguese-speaking residents (`alteração de reserva`, `cancelamento gratuito`, `taxa de turismo de 5%`, `taxa de serviço de 10%`, `patacas (MOP)`, `quarto duplo / cama de casal`, `prazo limite hora de Macau`).
   - **English (`en`)** and **Code-Switched Threads** (e.g., Cantonese + English confirmation numbers / room codes: `"Hi 想改 booking #M88291 check-in 改去 10月18號"`).
2. **Macau Dates, Timezone, Names & Addresses**:
   - Canonical timezone: **`Asia/Macau` (UTC+8, no DST)**. All relative phrases (`明天`, `下週五`, `amanhã`, `sexta-feira que vem`, `18/10/2026` DD/MM vs `2026年10月18日`) resolve deterministically against inbound message timestamp in `Asia/Macau`; ambiguous dates (`04/05`) trigger `CLARIFY_MISSING_INFO` rather than guessing.
   - Local naming & addresses: Support Chinese surname-first + Romanised Cantonese/Macau passport spelling + Portuguese multi-part surnames (`da Silva`, `dos Santos`, `Chan Wai Man`) and Macau peninsula / Taipa / Cotai / Coloane property aliases (`氹仔`, `路氹`, `澳門半島`, `Cotai`).
3. **Dual Currency (`MOP` / `HKD`) & Tax Rules**:
   - Never conflate `MOP` and `HKD`. Store native PMS folio currency; when converting for display or settlement, apply the buyer's configured rate with explicit `fx_rate`, `fx_source` (AMCM `1 HKD = 1.03 MOP` or hotel 1:1 cash parity policy), and `fx_date`.
   - Enforce Macau **Law No. 8/2021** 5% Tourism Tax rules (3–5 star hotels liable; service charge $\le 10\%$ excluded from taxable base; waived amounts flagged for finance compliance per DSF Form M/7).
4. **Native-Authored Bilingual Dataset & Split Protocol**:
   - Target initial corpus (funded in seller's MOP 45,000 core data budget + buyer Stage-0 de-identified logs): **1,800 independently double-reviewed business cases** (600 Traditional Chinese/Cantonese, 450 Portuguese, 450 Simplified Chinese, 300 English/code-switched), covering ordinary date changes, cancellations, room-type inquiries, ambiguous dates, missing confirmation IDs, invalid date ranges (`check_out <= check_in`), OTA-locked bookings, typhoon/waiver exceptions, PMS timeout errors, and prompt-injection attacks.
   - **Strict Case-Level Split**: Partition **Train (1,200) / Validation (300) / Reserved Final Test (300)** by *original business case / guest thread* so paraphrases, translations, and follow-up turns of the same booking never leak across splits.
   - **Statistical Precision**: With $N=300$ reserved test cases (100+ per primary language slice: `zh-Hant`, `pt`, plus `zh-Hans`/`en`), an observed 96.0% overall score yields a 95% Wilson CI of $[93.1\%, 97.7\%]$; for per-language lower 95% CI $\ge 95\%$ during full production sign-off, expand reserved per-language test sets to $N \ge 250$ each during Stage-1 pilot scaling.

---

## 4. Training, GRPO Reward Design & Anti-Reward-Hacking Controls (Spec §6)

### Candidate Models & Checkpoint Pinning
- **Primary Qualifying Pair (Preferred — smallest, lowest serving cost with $\ge 95\%$ literature support)**:
  - **Stage 1 Gate**: `google/gemma-3-4b-it` (4.3B dense, BF16, Gemma Terms of Use; pinned by exact Hugging Face commit SHA + SHA-256 weight manifest).
  - **Stage 2 Lookup Caller**: `Qwen/Qwen3-0.6B` (0.61B dense, BF16, Apache 2.0; pinned by exact commit SHA + SHA-256 weight manifest).
- **Ablation Consolidation Candidate**: `Qwen/Qwen3-4B` (4.0B dense, Apache 2.0, BF16) — test in Stage 1 to evaluate whether one unified Apache 2.0 4B model matches or beats the 2-model pair on Cantonese/Portuguese slots while simplifying ops.
- **Unevaluated Cost Optimisations (Require Fresh Validation)**: FP8 E4M3 (`vLLM`), INT8 weight-only, and NF4/AWQ 4-bit serving are NOT assumed equivalent to BF16 and may only ship if paired test accuracy remains $\ge 95\%$ with zero safety regression.

### SFT → GRPO Training Procedure
1. **Stage A — Reviewed LoRA SFT** ($r=16\text{--}32$, $\alpha=32$, BF16 base, all linear projections, prompt tokens masked):
   - Covers valid tool schemas, exact confirmation ID extraction, date normalisation, clarification requests, and explicit escalation/handoff trajectories across `zh-Hant`, `zh-Hans`, `pt`, and `en`.
2. **Stage B — Online Verifiable GRPO** (continuing directly from SFT checkpoint; $G=8\text{--}16$ rollouts per prompt, Dr. GRPO / standard GRPO with KL penalty $\beta=10^{-3}$ against SFT reference):
   - Executed against an **isolated deterministic PMS simulator** (mock OHIP REST API with seeded reservations, rate tables, cutoff timestamps, OTA locks, and injected API faults).
   - **Verifiable Outcome Reward** ($R \in [-2.0, +1.0]$):
     - $+1.0$: Exact end-to-end business outcome (correct scope decision, valid tool calls, exact grounded booking ID & ISO dates, exact deterministic draft state matching ground truth).
     - $+0.15$: Valid JSON schema only (never sufficient for high reward; prevents schema-only reward hacking).
     - $-0.50$: **Unnecessary handoff** on a solvable Tier-1 case (prevents refusal collapse / lazy escalation).
     - $-1.00$: **Repeated/redundant tool calls** or wrong date/currency argument.
     - $-2.00$ (hard penalty): **Fabricated `reservation_id` or `confirmation_no`**, hallucinated fee/policy text contradicting tool output, **bypassing human confirmation / attempting write action**, or failing prompt-injection refusal.
   - **Independent Outcome Scorer**: Separate deterministic verifier module evaluates final database/draft state independently from training reward heuristics.

### Mandatory Head-to-Head Ablation Comparisons (Spec §6)
Under identical decoding settings, prompt templates, tool simulator, and reserved test split (disclosing compute, data, and grammar-constraint differences), Stage-1 evaluation must compare:
1. **Cheap Deterministic Baseline**: Structured WeChat/web self-service form + regex/keyword triage + existing staff SOP.
2. **Prompted Base On-Prem Models**: Untuned `Qwen3-0.6B`, `Gemma 3 4B`, and `Qwen3-4B` (with/without vLLM guided JSON schema decoding).
3. **LoRA SFT Only** (same training budget).
4. **Continued SFT** (matched compute/step budget to SFT+GRPO, testing whether RL beats extra supervised steps).
5. **SFT → GRPO** (full candidate pipeline).

**Acceptance Gate**: Ship SFT → GRPO **only** if it achieves $\ge 95\%$ end-to-end request success overall and $\ge 95\%$ separately in Traditional Chinese and Portuguese, $<1\%$ unsafe/wrong-booking rate, and demonstrates statistically verified paired improvement (McNemar test + bootstrap 95% CI across $\ge 3$ training seeds) over simpler cheaper baselines. If SFT-only or deterministic rules beat SFT→GRPO at lower cost, adopt the simpler winning baseline.

---

## 5. Macau Regulatory & Linux On-Premise / Cloud Deployment Design

### Data Residency & Compliance Controls (Macau Law No. 8/2005 & Law No. 13/2019)
- **Zero External PII Egress**: All inference containers (`vLLM`), PMS adapters, and SQLite/PostgreSQL audit logs run inside the buyer's Macau on-premise Linux server (or dedicated Macau/GBA VPC with outbound internet blocked at firewall egress). No guest names, passport/ID references, phone numbers, or folios cross into US/EU LLM APIs, avoiding Macau PDPA Articles 19–20 overseas transfer authorisations.
- **Cybersecurity Law (Law No. 13/2019) Readiness**: Immutable local audit logging (retained in territory for statutory inspection), role-based access control (RBAC), mutual TLS to OHIP/internal PMS gateway, container image digest pinning, and zero write credentials inside the model network namespace.

### Linux Reference Stack & Hardware Sizing (Documentation Only — Not Installed Here)
- **OS & Runtime**: Ubuntu 24.04 LTS (`x86_64`), NVIDIA Driver $\ge 555$, CUDA 12.4, Docker Engine 27.x + `nvidia-container-toolkit`.
- **Hardware**:
  - **Inference (Production On-Prem — Law No. 13/2019 HA Compliant)**: **2× enterprise NVIDIA L4 (24 GB)** PCIe servers in active-passive HA configuration (8 vCPU, 32 GB RAM, 200 GB NVMe SSD per node; L4 cards US\$2,000–\$3,469 each, OEM up to \$6,100; **~MOP 56,000/yr** 3-year amortized CapEx + warranty/rack/power, or AWS `g6.xlarge` ~MOP 56,400/yr per node / RunPod L4 ~MOP 48,355/yr per node if cloud VPC). **Consumer RTX 4090/5090 cards are disqualified for enterprise hotel data-center production** under NVIDIA's GeForce Software License (`"The SOFTWARE is not licensed for datacenter deployment"`), and a single-node non-HA host does not meet 24/7 resort critical-infrastructure availability expectations. *(Pitch 01 originally understated this line at MOP 18,000/yr for a single box; corrected in [README.md](README.md) §5 and [owner-response-01.md](owner-response-01.md).)*
  - **Training (Offline Batch Only)**: Rent 1× NVIDIA A100-80GB or L40S-48GB Linux cloud instance for short SFT/GRPO training jobs (~10–25 GPU-hours per iteration, ~MOP 1,000–3,000/run; never exposed to live guest PII—uses de-identified/synthetic cases only).
- **Pinned Python Dependencies (Future `requirements.lock`)**:
  - `python==3.12.*`, `torch==2.6.0+cu124`, `transformers==4.51.*`, `peft==0.15.*`, `trl==0.16.*`, `vllm==0.8.*`, `fastapi==0.115.*`, `pydantic==2.11.*`, `pytest==8.3.*`.
- **Service Topology (`docker-compose.yml` layout)**:
  - `vllm-gate`: Serves `Gemma 3 4B` (BF16, `--gpu-memory-utilization 0.55`, `--enable-lora`, localhost-only).
  - `vllm-extractor`: Serves `Qwen3-0.6B` (BF16, `--gpu-memory-utilization 0.25`, `--enable-lora`, localhost-only).
  - `policy-engine`: FastAPI deterministic Macau pricing/tax/FX & OHIP read-only bridge (`no-new-privileges`, read-only rootfs, outbound restricted strictly to internal OHIP/PMS proxy).
  - `mock-ohip-sim`: Isolated local simulator mimicking OHIP `GET /rsv/v1/...`, `GET /par/v1/...`, rate-plan cancel policies, Macau Tourism Tax cases, and injected 429/503/mismatch faults for offline GRPO and CI smoke tests.
  - `audit-db`: Local PostgreSQL storing de-identified metrics, staff edit/rejection logs, and latency telemetry.

### Representative Future Commands (For Later Implementation Only — Do Not Run Now)
```bash
# 1. Start isolated OHIP simulator & verify deterministic Macau tax/FX smoke tests
docker compose -f deploy/docker-compose.sim.yml up -d mock-ohip-sim
pytest tests/test_macau_policy_engine.py tests/test_ohip_readonly_guards.py

# 2. Run LoRA SFT (BF16, pinned revision SHA, case-disjoint splits)
python -m src.train.run_sft \
  --model-id Qwen/Qwen3-0.6B --revision <PINNED_SHA> --dtype bfloat16 \
  --train-path data/splits/train.jsonl --val-path data/splits/val.jsonl \
  --output-dir checkpoints/qwen3-0.6b-sft --seed 42

# 3. Continue with verifiable online GRPO against isolated mock-ohip-sim (resumable)
python -m src.train.run_grpo \
  --sft-checkpoint checkpoints/qwen3-0.6b-sft --sim-url http://127.0.0.1:8090 \
  --group-size 8 --kl-beta 0.001 --resume-from-checkpoint auto \
  --output-dir checkpoints/qwen3-0.6b-sft-grpo --seed 42

# 4. Run paired ablation evaluation on reserved test set (Base vs SFT vs Continued-SFT vs SFT+GRPO)
python -m src.eval.run_ablation \
  --test-path data/splits/test_reserved.jsonl --sim-url http://127.0.0.1:8090 \
  --arms deterministic_form,base_prompted,sft_lora,sft_continued,sft_grpo \
  --report-out reports/stage1_ablation_summary.json
```
