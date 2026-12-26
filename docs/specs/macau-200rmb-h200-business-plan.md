# Bootstrap Business Plan Specification: From 200 RMB (30 H200 Hours on 潤雲) to a Macau Bilingual AI Platform

> **FINAL SPEC §8 STATUS: `Candidate proven not working within its stated limits` (Evaluated 2026-12-26).**
> - **Independent Business Owner Review ([owner-review-01.md](../../research/macau-compliance-tenders/owner-review-01.md)):** Simulated **`REJECT`** on the strongest surviving sub-candidate (Candidate A2: Macau `pcp.gov.mo` Law No. 10/2025 Bilingual Tender Pre-Check SaaS), accepted and verified in [owner-response-01.md](../../research/macau-compliance-tenders/owner-response-01.md) and [research/macau-compliance-tenders/README.md](../../research/macau-compliance-tenders/README.md).
> - **Why this bootstrap plan fails as a custom $\le 35\text{B}$ SFT→GRPO Macau product (Spec §1–§8):**
>   1. **200 RMB GPU Illusion:** While 30 H200 hours (~200 RMB = MOP 220) is enough raw GPU compute (`RSAT` 2.3–5.5 H100 hrs/model), it is only **0.056%** of true Spec-compliant build cost (**MOP 391,220** including `1,600` reviewed bilingual cases per [implementation.md](../../research/macau-compliance-tenders/implementation.md), or **MOP 115,220** cash even under zero-salary sweat equity).
>   2. **All Three Sub-Candidates Fail:** **A1 (Financial Compliance)** is blocked by ~76 AMCM entities / 449 lawyers, 526 H1-2026 bank/insurer STRs, MOP 0 cash savings, and AMCM cloud outsourcing rules (`017/020/021/B/2023-DSB`, `002/003/B/2025-DSG`). **A2 (`pcp.gov.mo` Tenders)** fails buyer cash ROI at MOP 18k–48k/yr (`-MOP 9k` notional / `-MOP 18k` cash at 24 bids/yr; Art. 23 conditional admission + DSOP `0/38` rejections) and is **strictly dominated at every scale** by ordinary deterministic Python + **MOP 7.20–49/client/yr** frontier APIs on public zero-PII PDFs (**Path 2**). **B (GBA/Lusophone Customs)** faces a tiny MOP 1.47B direct Macau flow + free `清關易`, while Mainland/Hengqin customs OCR is commoditized at **0.0045–0.12 RMB/call** (Baidu, Tencent, TextIn, `点捷达`).
> - **Scope compliance ([macau-sft-grpo-product-requirements.md](macau-sft-grpo-product-requirements.md)):** Planning, literature research, and specification only. **Zero** weights downloaded, **zero** training/GRPO runs executed, **zero** benchmarks reproduced. The original draft plan is preserved below verbatim for auditability, followed by Section 9 summarizing verified pivot boundaries outside Spec §1.

---

## 1. Executive Summary & Strategic Pivot

Prior empirical analysis ([research/macau-reservations/README.md](../../research/macau-reservations/README.md) and [research/macau-credits/README.md](../../research/macau-credits/README.md)) proved that standalone Macau-market $\le 35\text{B}$ SFT→GRPO products for **hotel reservation changes, supplier credit recovery, and MICE quotation preparation** fail within their stated limits because of low value per ticket (MOP 3.71), cheap competing SaaS (MOP 7.6k–36k/yr), and poor single-tenant GPU utilization.

This plan flips all three failure modes by combining:
1. **Your existing multi-tenant cloud** (solving the GPU utilization / usage-ratio problem so one frozen $\le 4\text{B}\text{--}8\text{B}$ base model serves multiple tenants' LoRA adapters concurrently via `vLLM --enable-lora`).
2. **A 200 RMB (~30 H200-hour) offline training budget on 潤雲** used strictly on **100% public, zero-PII Macau corpora** to build a credible bilingual (`pt` / `zh-Hant`) prototype without upfront R&D burn.
3. **A high-value, high-moat Macau beachhead** with a built-in regional expansion path:
   - **Beachhead (Phase 0–2)**: **Bilingual (`pt` / `zh-Hant`) Macau Regulatory Compliance & Public Tender Triage** — targeting Macau banks, insurers, fund managers, law/accounting firms, and government tender bidders facing a verified 2026 regulatory wave (new Tax Code Law No. 24/2024 + Transfer Pricing rules effective Jan 2026; Investment Funds Law No. 11/2025 + AMCM Notices 22–25/2025 effective Jan 2026; GIF May–Aug 2026 AML reform consultation).
   - **Expansion (Phase 3)**: **Macau–Hengqin–HK / Lusophone Cross-Border Trade & Customs Document Verification** — breaks out of Macau's geographic TAM ceiling on the exact same multi-tenant `vLLM` + LoRA stack.
4. **Customer-funded + Grant-funded Capital Ladder**: Zero VC required at launch — fund the MVP from **2–3 paid concierge pilots (MOP 40k–90k)**, then stack **Macau FDCT R&D grants**, **DSEDT SME Digitalization subsidies**, **Hengqin 2026–2028 office/talent subsidies**, and **CTM AI Hub / CITIC SmartTiDa** enterprise channel distribution.

---

## 2. Hard Legal & Data-Residency Firewall (潤雲 vs. Macau Production)

Macau **Law No. 8/2005 (PDPA, Articles 19–20)** has **no adequacy white list** for overseas personal-data transfers, and **Law No. 13/2019 (Cybersecurity Law)** imposes strict local security-log retention and third-party governance on regulated operators (with Macau police reviewing Law No. 13/2019 in Dec 2026 amid >10,000 daily attacks).

| Environment | Allowed Data | Prohibited Data | Purpose |
|---|---|---|---|
| **潤雲 (Mainland China Cloud, 200 RMB budget)** | 100% **public** Macau government texts (`Boletim Oficial / 澳門特別行政區公報`, public AMCM circulars/notices, public tender notices) + **synthetic / fully anonymized non-PII** cases | **ZERO** client documents, personal names, ID/passport numbers, client names, bank/folio details, or confidential bids | Offline LoRA SFT, verifiable GRPO against mock simulator, synthetic draft generation, automated ablations |
| **Founder's Macau Multi-Tenant Cloud** *(or CTM AI Hub for regulated banks/casinos)* | Live client compliance/tender documents (tenant-isolated, encrypted at rest, immutable audit logs) | Unverified experimental training jobs | Production `vLLM` inference (frozen base + per-vertical/tenant LoRA), deterministic rule engine, human approval UI |

> **Non-Negotiable Rule**: Only **model weights (LoRA adapters, 50–150 MB)** trained on public/fully anonymized non-PII datasets ever move from 潤雲 to your Macau production server. No raw customer file ever leaves Macau.

---

## 3. Exact 200 RMB (~30 H200-Hour) Compute Allocation Plan

### 3.1 Pricing Verification & Fallback Strategy
- **User Budget Baseline**: **200 RMB $\approx$ 30 hours of NVIDIA H200 (141 GB HBM3e)** (~6.67 RMB/hr discounted/promo rate).
- **Public Rack-Rate Contingency (Sourced Apr 2026)**: Public 潤雲 listings quote **H200 at ~12.55 RMB/hr** (~16 hrs for 200 RMB) and **RTX 5090 at ~2.29 RMB/hr** (~87 hrs for 200 RMB).
  - **If you get ~6.67 RMB/hr promo H200**: Execute the full **30-hour H200 plan** below.
  - **If paying rack rate (12.55 RMB/hr)**: Run lightweight LoRA SFT & eval (Blocks 1, 3, 5) on **RTX 5090 @ 2.29 RMB/hr** (~20 hrs = 46 RMB) and reserve **H200 @ 12.55 RMB/hr** strictly for fast teacher data drafting + high-batch GRPO rollouts (~12 hrs = 151 RMB; total **197 RMB**).

### 3.2 Hour-by-Hour H200 Budget (30 Hours Total — Never Spend All 30 Hours Before Sales!)

**Critical founder rule**: Spend **at most 14 hours (~94 RMB)** before getting real paying pilots; lock **16 hours (~106 RMB)** in reserve for post-pilot production training on real anonymized feedback.

| Block | Phase | H200 Hours | Cost (RMB @ 6.67) | Model / Workload | Concrete Output |
|---|---|---:|---:|---|---|
| **B1: Zero-Shot Baseline & Eval Harness** | Phase 0 (Wk 1–2) | **2.0 hrs** | 13 RMB | Evaluate frozen BF16 `Qwen3-4B`, `Gemma 3 4B`, `Qwen3-8B` on 150 public Macau BO/AMCM/tender test cases (`pt` + `zh-Hant`) | Baseline accuracy table (confirms whether base models sit <95% and selects best ≤8B base) |
| **B2: Public-Corpus Data Drafting (Zero Paid API)** | Phase 0 (Wk 2) | **4.0 hrs** | 27 RMB | Run local `Qwen3-32B` (BF16 fits easily on 1× 141 GB H200) to generate structured extraction drafts from public `Boletim Oficial` / AMCM / tender PDFs → **human founder/bilingual review** | 600–1,000 clean, zero-PII public `pt`/`zh-Hant` SFT + eval cases split strictly by source document |
| **B3: Demo LoRA SFT (v0.1)** | Phase 0 (Wk 3) | **4.0 hrs** | 27 RMB | BF16 LoRA SFT (`r=16–32`, 2–3 seeds) on chosen ≤4B–8B model (same loop as `scripts/train_sft.py`) | Working v0.1 LoRA adapter for live buyer demos & the "20-Document Test" |
| **B4: Initial Verifiable GRPO + Matched-Compute Ablation** | Phase 0–1 (Wk 4) | **4.0 hrs** | 27 RMB | Run `scripts/train_grpo.py` (`G=8` rollouts vs deterministic Python rule simulator) + continued-SFT comparison | Proof of whether GRPO beats LoRA SFT on public test split (adopt whichever wins) |
| *— HARD SALES GATE —* | *End of Wk 4* | *Subtotal: **14.0 hrs*** | *94 RMB* | ***STOP GPU SPEND until ≥3 firms pass the 20-Document Test & ≥2 sign paid pilots*** | *Zero wasted compute if market rejects the pitch* |
| **B5: Production v1.0 Retrain (Post-Pilot Corrections)** | Phase 1 (Mo 3) | **8.0 hrs** | 53 RMB | Fresh LoRA SFT from **frozen base** mixing 75% core cases + 25% verified anonymized pilot corrections → fresh GRPO pass → 5-arm ablation test | Production v1.0 LoRA adapter passing ≥95% gate (overall, `zh-Hant`, `pt`) for vLLM hot-swap |
| **B6: Quarterly Drift & Expansion Reserve (v1.1 / Trade v0)** | Phase 2 (Mo 5–6) | **8.0 hrs** | 53 RMB | Second quarterly retrain from accumulated human-in-the-loop corrections OR initial LoRA for Vertical #2 (GBA/Lusophone Customs) | Sustained ≥95% accuracy + second revenue vertical |
| **TOTAL** | **6 Months** | **30.0 hrs** | **200 RMB** | **Full bootstrap lifecycle from prototype to v1.1** | **Multi-tenant production LoRA suite** |

---

## 4. Product Architecture, Tools & Human-in-the-Loop Flywheel

### 4.1 Strict Separation of Learned Decisions vs. Deterministic Software
Consistent with 2026 $\le 35\text{B}$ literature (`Troiani et al. 2026` Gemma 3 4B 96.13% binary gating; `Wang 2026` Qwen3-0.6B 99% bounded 2-step lookup; `ComplexFuncBench` / `Tau-Bench` proving open-ended multi-turn failure), the model **never performs legal judgment, arithmetic, or autonomous filing**:

```text
Inbound Document (Macau Public Tender PDF / AMCM Circular / Compliance Policy; pt / zh-Hant / en)
   │
   ▼
[1. Deterministic Parser & Clause Indexer (PyMuPDF / Document Chunker)]
   • Splits by article/section/page with immutable source hashes & line coordinates
   │
   ▼
[2. Bounded ≤4B–8B Model on Multi-Tenant vLLM (Frozen Base + Vertical LoRA)]
   • Tool 1: classify_document_scope(doc_type, language, requires_human_specialist)
   • Tool 2: lookup_macau_rule(law_or_notice_id, clause_ref, effective_date)  [read-only]
   • Tool 3: extract_tender_requirement(section_id, obligation_type, deadline_macau, bond_currency, bond_amount_raw)
   │
   ▼
[3. Deterministic Macau Verification Engine (Pure Python — Zero LLM Math)]
   • Verifies every cited article/page exists verbatim in source PDF (blocks hallucinated citations)
   • Normalizes Asia/Macau (UTC+8) submission deadlines & statutory grace periods
   • Separates MOP / HKD / RMB / EUR amounts (AMCM 1 HKD = 1.03 MOP peg when converting)
   • Generates side-by-side PT ↔ Traditional Chinese discrepancy & mandatory-item checklist
   │
   ▼
[4. Mandatory Human Sign-Off Console (Lawyer / Compliance Officer / Bid Manager)]
   • Reviews highlighted source citations → Approve / Edit / Reject
   • Every edit/rejection is logged (with tenant opt-in & automated PII scrubbing)
```

### 4.2 Continuous Improvement Without Catastrophic Forgetting or RL Drift
1. **Daily Production**: Staff edits are logged in your Macau tenant DB (`Input → AI Draft → Human-Corrected Output`).
2. **Monthly/Quarterly QA Batch**: Scrub all PII/client identifiers; domain QA verifies each human correction is clean.
3. **Offline Retraining Protocol** *(never stack GRPO on old GRPO; never train SFT only on mistakes)*:
   - Mix **70–80% core clean cases + 20–30% newly verified hard/corrected cases**.
   - Retrain **LoRA SFT fresh from the frozen base model** (`scripts/train_sft.py`).
   - Run **one fresh GRPO pass** (`scripts/train_grpo.py`) only if SFT plateaus below 95% on the untouched test split.
   - Promote the winning LoRA adapter to `vLLM` **only if** it passes the automated test gate ($\ge 95\%$ overall and separately in `pt` and `zh-Hant`, $<1\%$ missed mandatory requirement / hallucinated citation).

### 4.3 Liability Risk Controls (Critical for 5/5 Liability Domain)
- **Mandatory human sign-off**: Software outputs a *cited triage checklist*, never a final legal opinion or auto-submitted bid.
- **Verbatim citation verification**: Any output item without an exact deterministic substring/page match in the source document is automatically stripped and flagged `[UNVERIFIED — HUMAN CHECK REQUIRED]`.
- **Contractual guardrails**: Explicit MSA clause defining the tool as *internal decision-support software*, capping vendor liability at 12 months of subscription fees, with client retaining final professional sign-off.

---

## 5. Four-Phase Execution & Capital Ladder ("200 RMB to Market Leadership")

| Phase & Timeline | Goal | Cash Outlay (Est.) | Cash Inflow / Funding (Target) | Hard Go / Kill Gate |
|---|---|---|---|---|
| **Phase 0: Public Demo & Demand Proof** *(Weeks 1–4)* | Build zero-PII BO/AMCM/tender demo on 14 H200 hrs; run **10 buyer interviews** + **"20-Document Test"** | **~94 RMB** GPU + founder time (existing cloud) | MOP 0 | **KILL / PIVOT** if <3 Macau firms send 20 redacted docs for a 48-hour check |
| **Phase 1: Paid Concierge Pilots** *(Months 2–3)* | Deliver 30-day paid pilots (prompted/SFT v0 + deterministic checklist + founder QA) to 2–3 firms; train Production v1.0 LoRA on remaining 8 H200 hrs | **~53 RMB** GPU + MOP 15k–30k part-time PT/ZH legal QA *(paid out of pilot cash)* | **MOP 40k–90k** *(2–3 pilots @ MOP 20k–30k)* | **KILL / PIVOT** if <2 pilots pay or <50% want to convert to recurring monthly subscription |
| **Phase 2: Grants + CTM Channel + Macau Scale** *(Months 4–12)* | Convert pilots to multi-tenant SaaS (**MOP 4k–12k/mo**); submit **FDCT R&D grant** (Apr–May window) with signed pilot letters; enroll in **DSEDT SME Digitalization**; partner with **CTM AI Hub / CITIC SmartTiDa** for bank/casino distribution | Funded from recurring revenue + grant | **Target**: 8–15 recurring clients (**MOP 480k–1.5M/yr ARR**) + **FDCT grant** (up to MOP 500k–1.5M depending on tier/UM-MUST co-R&D) | Must hit **≥95%** on reserved `pt` & `zh-Hant` test splits + **pass `agents/business-owner.md` review** before hiring full-time sales/ML staff |
| **Phase 3: Regional Expansion (Vertical #2)** *(Months 12–24)* | Open Hengqin R&D/ops office using **2026–2028 Hengqin subsidies** (50% rent cap RMB 50/sqm/mo + talent subsidies); launch **Macau–Hengqin–HK / Lusophone Trade & Customs Verification** LoRA on same `vLLM` stack | Funded from Phase-2 cashflow + FDCT/Hengqin | **Target**: 30–60 regional multi-tenant accounts across Macau + Hengqin + HK (**MOP 1.8M–4.0M+/yr ARR**) | Positive unit contribution margin (>70% gross margin on multi-tenant cloud) and <10% annual churn |

### 5.1 Macau & Hengqin Non-Dilutive Funding Checklist (Verified 2026 Programs)
1. **FDCT Enterprise Innovation & R&D Funding Scheme** (`企業創新研發資助計劃`, `fdct.dsedt.gov.mo`): Accepts applications from Macau tech firms even *before* Tech Enterprise Certification; main application cycle runs **April–May** (with technology-needs collection Dec–Jan). **Partnering with University of Macau (UM) or MUST** via FDCT industry-academia (`產學研`) co-R&D adds academic credibility and subsidized PT/ZH NLP researchers.
2. **DSEDT Technology Enterprise Certification** (`科技企業認證計劃`, `dsedt.gov.mo/pcet`): Opens in **May and November** (valid 3 years); unlocks higher FDCT grant tiers and enterprise buyer trust.
3. **DSEDT SME Digitalization Support Services** (`中小企業數字化支援服務`, `dsedt.gov.mo`): Subsidizes Macau SMEs adopting digital workflow tools — reduces friction for smaller accounting firms, contractors, and Phase-3 importers.
4. **Hengqin 2026–2028 Office & Talent Subsidies** (`hengqin.gov.cn`, effective Jan 1, 2026 – Dec 31, 2028): Up to **50% office rent subsidy** (capped at RMB 50/sqm/mo for 5–99 staff) plus degree-holding/technical talent living subsidies (application windows in Q1).
5. **CTM AI Hub / CITIC Telecom SmartTiDa Channel**: Leverage CTM's pre-approved vendor status with Macau banks, gaming concessionaires, and government departments to bypass 6–12 month standalone InfoSec procurement cycles on regulated Tier-1 accounts.

---

## 6. Target Buyer Offer & Preliminary Unit Economics (Planning Estimates)

### 6.1 Concrete Offer Structure (Phase 1–2)
- **Free 48-Hour 20-Document Diagnostic** *(zero buyer cash risk; replaces rejected paid Stage-0 audit)*.
- **30-Day Paid Pilot**: **MOP 20,000–30,000** fixed (100% credited toward Year-1 subscription; buyer effort capped at ≤10 hrs; zero autonomous filing).
- **Multi-Tenant Macau Subscription**:
  - **SME / Bid Contractor / Boutique Firm Tier**: **MOP 4,000/mo (MOP 48,000/yr)** — up to 500 documents/mo, Macau-hosted multi-tenant cloud.
  - **Mid-Market / Bank / Insurer / Law Firm Tier**: **MOP 10,000–12,000/mo (MOP 120,000–144,000/yr)** — up to 2,500 documents/mo, dedicated tenant LoRA adapter, audit log export, optional CTM AI Hub sovereign deployment.

### 6.2 Why Buyer & Provider Math Clears Here (Unlike Hospitality)
- **Buyer Value (Planning Estimate — Must Be Measured in Phase 0)**: A Macau bilingual legal/compliance/bid specialist costs **MOP 350–800+/hr** (3–7× higher than a MOP 85–114/hr hotel reservations clerk). Saving just **15–25 senior hours/month** across regulatory circular monitoring, PT↔ZH cross-checking, and tender compliance checklists equals **MOP 6,000–20,000/mo** in reclaimed high-rate capacity — plus preventing a single missed bid requirement or AMCM/DSF compliance deficiency.
- **Provider Unit Economics on Your Existing Multi-Tenant Cloud**:
  - Marginal GPU serving cost per tenant on a shared multi-tenant `vLLM` host (1× 24 GB–48 GB server serving 15–30 tenants via `--enable-lora`): **~MOP 150–400/tenant/mo** (high utilization solves the hospitality bottleneck).
  - Marginal offline retraining cost on 潤雲 (4–8 H200 hrs/quarter shared across all tenants): **<MOP 60/quarter**!
  - Gross margin once multi-tenant cloud is >30% utilized: **>75%**, leaving healthy room for domain QA, support, and a 20–30% CTM channel share on bank/casino enterprise deals.

---

## 7. Immediate 30-Day Action Plan (Starting Today — Zero Wasted Cash)

| Week | Action | Deliverable | Budget Used |
|---|---|---|---|
| **Week 1** | Scrape/download 200 public Macau `Boletim Oficial` notices, AMCM circulars (Law 11/2025, Law 24/2024, AML consultation), and public tender PDFs; list 20 target Macau buyers (law/accounting partners, bank compliance heads, top public-tender contractors) | Clean public zero-PII corpus + 20-contact outreach list | **0 RMB** |
| **Week 2** | Book 10 buyer discovery calls; spend **6 H200 hrs** on 潤雲 (Blocks B1+B2) to run base evals + draft 600–1,000 structured PT/ZH QA pairs from public corpus | Discovery notes + baseline score table + human-reviewed public dataset | **~40 RMB** |
| **Week 3** | Spend **8 H200 hrs** on 潤雲 (Blocks B3+B4) to train v0.1 LoRA SFT + GRPO ablation; deploy v0.1 + deterministic citation verifier on your Macau multi-tenant cloud; pitch the **"20-Document Test"** to top 5 interviewees | Live Macau-hosted demo + ≥3 firms sending redacted test files | **~54 RMB** *(Cumulative: 94 RMB / 14 hrs)* |
| **Week 4** | Deliver 48-hour checked outputs on redacted test files; pitch **MOP 20k–30k 30-day paid pilots**; **HARD KILL/PIVOT DECISION** before touching the remaining 16 H200 hrs | ≥2 signed paid pilots (GO to Phase 1) OR structured pivot to Vertical #2 (Trade/Customs) | **0 RMB** *(106 RMB / 16 hrs still saved)* |

---

## 8. Sources & Verification Notes
- **Macau 2026 Regulatory Surge**: U.S. State Dept *2026 Investment Climate Statements: Macau* (Tax Code Law No. 24/2024, Transfer Pricing Regulation, Investment Funds Law No. 11/2025 — effective Jan 1, 2026); MdME Dec 2025 (AMCM Notices No. 22/2025–25/2025); AMCM Bank/Insurance Regulatory Guidelines (Law No. 13/2023); Acclime Macau Aug 2026 (GIF May 2026 AML reform consultation, ~400 industry representatives).
- **Macau Data & Cybersecurity Governance**: Law No. 8/2005 (PDPA Articles 19–20, Chambers 2026); Law No. 13/2019 (Cybersecurity Law, Macau Daily Times Dec 24, 2026 review amid >10,000 daily attacks).
- **Macau & Hengqin Funding Programs**: FDCT `fdct.dsedt.gov.mo` (Enterprise Innovation & R&D Funding Scheme, Apr–May timetable); DSEDT `dsedt.gov.mo` (SME Digitalization Support Services 2026, Technology Enterprise Certification Scheme); Hengqin Cooperation Zone `hengqin.gov.cn` (2026–2028 office rent subsidy up to 50% capped RMB 50/sqm/mo + talent subsidies); Straits Times Jul 2026 (Macau MOP 20B Government Guidance Fund).
- **潤雲 GPU Pricing**: Tencent Cloud Developer Community (Apr 10, 2026) reporting 潤雲 H200 rack rate RMB 12.55/hr and RTX 5090 RMB 2.29/hr; user-supplied 200 RMB ≈ 30 H200 hrs (~6.67 RMB/hr promo rate) budgeted as primary with rack-rate/5090 hybrid fallback.
- **Technical Basis**: [research/macau-reservations/research-packet.md](../../research/macau-reservations/research-packet.md) and [research/macau-compliance-tenders/research-packet.md](../../research/macau-compliance-tenders/research-packet.md) (`Troiani et al. 2026`, `Wang 2026`, `Dialpad 2026`, `RSAT 2026`, `P4IR 2026`, `51job 2026`, `Evon 2026`, `Pseudo-Labels 2026`).

---

## 9. Post-Research & Independent Review Reconciliation (2026-12-26)

Full literature verification, primary 2025–2026 Macau market auditing, and independent sceptical Macau business-owner review are archived in [research/macau-compliance-tenders/README.md](../../research/macau-compliance-tenders/README.md), [owner-review-01.md](../../research/macau-compliance-tenders/owner-review-01.md), and [owner-response-01.md](../../research/macau-compliance-tenders/owner-response-01.md).

### 9.1 Final Spec §8 Determination
- **Decision:** **`Candidate proven not working within its stated limits`** across all three sub-candidates evaluated in this business plan (**A1** Financial Regulatory Compliance, **A2** `pcp.gov.mo` Law No. 10/2025 Bilingual Tender Pre-Check, and **B** GBA/Lusophone Trade & Customs Verification) when built as custom $\le 35\text{B}$ SFT→GRPO products under [macau-sft-grpo-product-requirements.md](macau-sft-grpo-product-requirements.md).
- **Decisive Proof:**
  1. **Raw GPU compute is not the bottleneck:** 200 RMB (`MOP 220`) covers 30 H200 hours, which is technically sufficient for 3B–8B LoRA SFT→GRPO (`RSAT` 2.3–5.5 H100 hrs/model), **but** accounts for only **0.056%** of true Spec-compliant build cost (**MOP 391,220** including `1,600` reviewed bilingual cases per Spec §6 & `Pseudo-Labels arXiv:2610.32572`, or **MOP 115,220** out-of-pocket cash under zero-salary sweat equity).
  2. **Strict dominance of inexpensive alternatives:**
     - **A1 (Financial Compliance):** ~76 AMCM entities & 449 lawyers, 526 bank/insurer STRs in H1 2026 (~18/inst/yr), MOP 0 cash payroll savings, free portals + MOP 1,920–2,880/yr AI seats, and AMCM cloud outsourcing barriers (`017/020/021/B/2023-DSB`, `002/003/B/2025-DSG`).
     - **A2 (`pcp.gov.mo` Tenders):** Negative SME buyer cash ROI at MOP 18k–48k/yr (needs 48.2–52.2 bids/yr even on notional staff time @ MOP 18k/yr; Art. 23 conditional admission + DSOP `0/38` rejections refute fatal-DQ claims). Because blank `pcp.gov.mo` PDFs contain **zero PII** while private Company Vault/BOQ checks run in pure local Python, **Path 2 (ordinary deterministic software + MOP 7.20–49/client/yr frontier cloud API)** strictly dominates **Path 1 (`≤35B` SFT→GRPO)** by **MOP 319,620** Year-1 fixed outlay (`MOP 455.2k` vs. `MOP 135.6k`) and **+MOP 551/client/yr** variable cost at every possible Macau customer count.
     - **B (Trade & Customs):** Tiny MOP 1.47B direct Macau Lusophone flow (2025) in a zero-tariff port with free `清關易`, while Mainland/Hengqin customs OCR is commoditized at **0.0045–0.12 RMB/call** (Baidu `PP-OCRv6`, Tencent Multimodal Doc AI, TextIn 52 langs, `点捷达`).
  3. **Literature Ceiling:** No published `≤35B` SFT→GRPO study reaches `≥95%` exact multi-field extraction on compliance or procurement documents (`RSAT` F1 `0.619–0.647`, `P4IR` `83.95%` w/ `18.60` FP/rule, `51job` `88.4%` even with `40,000` labeled Chinese samples).

### 9.2 Actionable Pivot Boundaries (Outside Spec §1 — Untested Hypotheses, Not Proven Viable)
If the founder wishes to utilize their existing multi-tenant cloud or 200 RMB 潤雲 H200 budget *outside* the Spec §1 Macau `≤35B` SFT→GRPO requirement:
1. **Drop Custom RL for Macau Procurement (`Path 2` Hypothesis):** Test a pure deterministic Macau software workflow (`pcp.gov.mo` Art. 62 3-day errata radar + scanned-PDF OCR + Macau Company Vault `M/1`/`M/8` expiry + BOQ/envelope audit + Frontier Cloud API strictly on public zero-PII PDFs) priced at **≤MOP 3,600–6,000/yr** (or MOP 150–250/bid) — *after* first validating real SME willingness to pay and active ≥24-bid contractor counts.
2. **Reserve `≤35B` SFT→GRPO Strictly for High-Volume Workloads (`≥100,000` Calls/Month):** Following `51job` (`arXiv:2612.04106v1`) and `SafeQuery` (`100k` queries/mo crossover), deploy multi-tenant `vLLM` + 潤雲 H200 fine-tuning only on regional GBA/Mainland high-throughput private-data or latency-bound batch classification/extraction pipelines — not 24–60 doc/year Macau SME workflows.

