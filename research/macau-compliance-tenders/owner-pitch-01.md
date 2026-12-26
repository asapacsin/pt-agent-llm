# Sales Pitch 01 — Macau Public Procurement (`pcp.gov.mo` / Law No. 10/2025) Bilingual Tender Pre-Check SaaS (`≤35B` SFT→GRPO on Founder Multi-Tenant Cloud + 200 RMB 潤雲 H200)

> **Submitted to:** Independent Sceptical Macau Business Owner Reviewer ([agents/business-owner.md](../../agents/business-owner.md))
> **Authoritative Specs:** [docs/specs/macau-sft-grpo-product-requirements.md](../../docs/specs/macau-sft-grpo-product-requirements.md) & [docs/specs/macau-200rmb-h200-business-plan.md](../../docs/specs/macau-200rmb-h200-business-plan.md)
> **Supporting Research:** [README.md](README.md) | [research-packet.md](research-packet.md) | [implementation.md](implementation.md) | [evidence-matrix.csv](evidence-matrix.csv)
> **Strict Honesty Notice:** This is a literature-stage commercial offer. **Zero** local models have been trained, **zero** Macau Portuguese (`pt`) or Traditional Chinese (`zh-Hant`) accuracy has been measured, and **zero** paying Macau customers exist yet. All unmeasured estimates, counterevidence, and competing alternatives are disclosed below on equal terms.

---

## 1. Who You Are & The Recurring Problem

You own an active **Macau SME / mid-size construction contractor, engineering supplier, or events/IT service company** among the **>6,600 suppliers registered on `https://www.pcp.gov.mo`** (`gov.mo/zh-hant/news/1272172/`, Oct 8, 2026; alongside **4,905 construction establishments**, DSEC 2025). You submit **24 to 60 Macau government bids and consultations per year** across DSOP, MGTO, IAM, DSAT, and UM.

Since **September 1, 2026**, Macau's **Law No. 10/2025 (`公共採購法`)** and **Administrative Regulation No. 19/2026** (`bo.dsaj.gov.mo/bo/i/2026/28/regadm19_cn.asp`) replaced 40-year-old procurement decrees with:
- Five standardized procedures including **≥3-working-day consultation turnarounds** and **≥15-working-day public tenders**.
- Mandatory 3-working-day publication of clarifications, errata, and opening decisions on `pcp.gov.mo` (Art. 62).
- Strict documentary and format traps seen in live 2026 tenders (e.g., MGTO `2/CON/DTNE/2026`: DSF no-tax-debt retrieval consent, Annex 7 local-employee ratio declaration, Annex 8 experience proofs ≥MOP 5M, Annex 9 A4 printed quotation tables signed per ID specimen on every page, Law 5/2020 minimum-wage pledge, 90-day bid validity, sealed outer/inner envelopes `文件`/`投標書`, page-1 initials, and encrypted-email deadline rules under Arts. 8 & 14–17).

**Counterevidence disclosed up front:** Admin Reg No. 19/2026 **Art. 23 explicitly preserves conditional admission (`有條件接納`)** allowing curable qualification omissions to be supplemented after opening, and two audited DSOP bid openings (`dsop.gov.mo/news/news/3602/` Apr 2026: 21 bids → 20 admitted, 1 conditional, 0 rejected; `news/3452/` Sep 2025: 17/17 admitted) show **0/38 outright rejections**. We have **no** verified territory-wide Macau baseline proving how often checklist mistakes cause fatal disqualification vs. losing on price.

---

## 2. The Exact Offer, Price, Buyer Effort & Financial Downside

We operate an **existing Macau multi-tenant cloud** (so you buy **zero GPUs** and keep your private BOQ/tax records inside Macau under PDPA Law 8/2005). Offline model training uses **200 RMB (~30 H200 hours on Mainland cloud 潤雲)** strictly on **100% public, zero-PII `pcp.gov.mo` and `Boletim Oficial` documents** — zero customer data ever leaves Macau.

### What You Receive ("SME Contractor Pro" — Macau Public Tender Pre-Check SaaS)
1. **Daily `pcp.gov.mo` Opportunity & Art. 62 Errata Radar:** Automated alerts filtered to your trade/CPV codes, tracking 3-day consultation deadlines and first-third clarification windows (Art. 13).
2. **Bilingual (`zh-Hant` / `pt`) Clause Triage & Grounded Citation Checklist:** A Macau-hosted bounded `Qwen3-4B` (BF16 base + LoRA SFT→GRPO adapter on `vLLM --enable-lora`) extracts mandatory qualifications, bond rules, deadlines, and scoring criteria from chunked (`≤8K`) tender PDFs. A **deterministic Python verifier** strips any requirement lacking a verbatim substring match on the cited page (`[UNVERIFIED — HUMAN CHECK REQUIRED]`).
3. **Deterministic Macau Company Vault & BOQ Audit (Pure Python — Zero LLM Math):** Tracks expiry dates for `M/1`, `M/8`, commercial registration, DSF tax-debt authorization, and past-experience certificates; checks `unit_price × qty == line_total` and MOP/HKD currency separation (`1 HKD = 1.03 MOP`); outputs a printable Law 10/2025 Arts. 8 & 14–17 envelope, seal, and page-initialing pre-submission checklist.
4. **Mandatory Human Sign-Off:** Software produces a *cited checklist*, never legal advice and never autonomous bid submission. Liability is contractually capped at 12 months of fees; your bid manager retains final legal and pricing responsibility.

### Concrete Pricing & Zero-Risk Entry
- **Stage 0 — Free 48-Hour Live Diagnostic:** **MOP 0.** You pick **1 real public `pcp.gov.mo` tender PDF** (zero confidential company data needed, **≤30 minutes** of your time). We run our tool and return the cited bilingual checklist and envelope/deadline audit for you to grade manually.
- **Optional 30-Day Paid Pilot:** **MOP 6,000 fixed** (100% credited toward Year-1 subscription if you continue; capped at **≤6 hours** of your bid coordinator's setup time; zero lock-in; maximum financial downside **MOP 6,000**).
- **Annual Multi-Tenant Subscription:** **MOP 18,000/year (MOP 1,500/month)** — covers up to **60 tenders/year**, 3 staff seats, Macau-hosted Company Vault, and Law 10/2025 template updates.
  - Effective buyer cost: **MOP 750/bid** at 24 bids/year, or **MOP 300/bid** at 60 bids/year.

---

## 3. Honest Technical Evidence & Limitations of $\le 35\text{B}$ SFT→GRPO (Spec §4 & §5)

We do **not** claim published English accuracy has transferred to Macau Portuguese or Traditional Chinese:
- **Qualifying `<95% → ≥95%` Tool-Calling Papers (English only):**
  - `Troiani et al. (T1, 2026, arXiv:2610.03213)`: `Gemma 3 4B` BF16 LoRA SFT → Dr. GRPO hit **96.13%** (`87.48%` base → `93.78%` SFT → `96.13%` GRPO, +2.35 pp, $N=9,736$, 95% CI `[95.73, 96.50]`) — **binary tool-appropriateness gating only**, not field extraction.
  - `Wang (W1, Aug 2026)`: `Qwen3-0.6B` BF16 eval hit **99/100** (`0% → 98% → 99%`, +1/100 GRPO inconclusive, non-peer-reviewed) on a synthetic 2-step lookup — but BFCL Simple collapsed `88% → 16%` and one case mis-copied `21.59` as `1.59`.
- **Closest 2026 Compliance, Grounding & Chinese SLM Papers (All `<95%` Exact Accuracy):**
  - `RSAT (R1, arXiv:2605.00199v2)`: Proves 3B–8B BF16 LoRA SFT→GRPO trains in **2.3–5.5 H100 hrs/model** (fitting our 30 H200-hr / 200 RMB 潤雲 budget) and hits **99.2%** cell-citation validity (`<13%` post-hoc), **but** Answer F1 plateaued at **0.619–0.647**.
  - `P4IR (P1, arXiv:2606.22402v2)`: `Mistral 7B` SFT→GRPO beat Claude Opus 4.5 / GPT-5.2 on Singapore building-code compliance IR, **but** CodeBERT Precision stopped at **0.8395** with **18.60 false positives/rule remaining**.
  - `51job (J1, arXiv:2612.04106v1)`: `Qwen3-4B` + 1 LoRA (no-CoT) SFT→GSPO on **40,000 Chinese samples** beat `Qwen3.7-Max` on extraction, **but** exact match stopped at **88.4% (<95%)**.
- **Documented Failure Risks:** `Dialpad (L1, arXiv:2609.17848)` found LoRA SFT beat SFT→GRPO in **15/18 in-distribution settings**; `Evon (E1, arXiv:2610.15371v1)` documented non-English collapse into English (`8.7% → 91.7%`) without target-language reward and long-context collapse (`95.9%` at 8K → `14.0%` at 128K); `Pseudo-Labels (N1, arXiv:2610.32572)` showed unreviewed synthetic teacher labels poison SFT and kill GRPO variance.
- **Future Validation Commitment:** Before production rollout, our model must pass an untouched `800`-case independently reviewed Macau test split (`400 zh-Hant`, `400 pt`, ≥388/400 per language for 95% lower CI ≥95%) AND beat prompted base, LoRA SFT, continued SFT, **and** Frontier Cloud API (Arm 0).

---

## 4. Equal-Terms Comparison Against Your Real Alternatives

| Option | Annual Cash Cost to You | Your Setup & Review Effort | Strengths | Concrete Weaknesses |
|---|---:|---|---|---|
| **Our Offer (`≤35B` SFT→GRPO Macau SaaS)** | **MOP 18,000/yr** *(MOP 0 diagnostic; MOP 6k creditable pilot)* | ~10 hrs setup + ~1.5 hrs human check/bid | Macau-hosted private Vault/BOQ; `pcp.gov.mo` Art. 62 radar; deterministic Law 10/2025 envelope & BOQ math; verbatim page citations | **Unvalidated `pt`/`zh-Hant` accuracy**; saves **MOP 0 direct payroll cash**; 4.7×–8.9× pricier than generic AI seats |
| **Alt 1: Existing Bid Coordinator + Excel Checklist** *(MOP 22k/mo = MOP 149.33/hr)* | **MOP 0 incremental cash** | ~4.0 hrs/bid manual reading & Excel checking | Zero software fee, zero switching cost, trusted staff already on payroll | Manual tracking of `pcp.gov.mo` 3-day errata, tedious PT↔ZH cross-checking, human BOQ arithmetic slips |
| **Alt 2: ChatGPT Business / Claude Team** *(US\$20/seat/mo annual, 2-seat min)* | **MOP 3,840/yr** *(2 seats; MOP 1,920/seat)* | ~2 hrs prompt setup + ~1.5–2.0 hrs human check/bid | **4.7× cheaper**; native 128K–1M context handles entire 100-page public PDFs with zero training on your content; strong PT/ZH/EN today | No automated `pcp.gov.mo` Art. 62 polling, no Macau Company Vault expiry alerts, no deterministic BOQ/envelope checker, manual copy-paste |
| **Alt 3: Microsoft 365 Copilot Business** *(US\$21/user/mo)* | **MOP 2,016/yr** *(1 seat)* | ~1 hr setup inside Word/Excel | **8.9× cheaper**; works directly inside your existing Excel BOQs and Word bid docs | Same missing Macau procurement workflow (`pcp.gov.mo` alerts, Law 10/2025 envelope rules, deterministic citation stripping) |
| **Alt 4: Same Macau Workflow Built as Ordinary Software + Frontier Cloud API (NO SFT→GRPO)** | **Could be sold at MOP 9,600–12,000/yr** *(API cost is only **MOP 7–49/client/yr** for 24 public tenders!)* | Identical to our offer | **Public `pcp.gov.mo` PDFs contain ZERO PII** (PDPA does not apply); frontier APIs have 128K–1M native context; **saves seller MOP 175k upfront + MOP 48.4k/yr fixed ops** (zero GPU hosting or 1,000-case RL dataset!) | Depends on external cloud API provider for public tender parsing (private BOQ/Vault still runs 100% locally in Macau Python) |

---

## 5. Both Parties' Complete Economics (Zero Hidden Numbers)

### Your Buyer Ledger (24 Bids/Yr SME vs. 60 Bids/Yr Active Contractor)
- **Fee:** **MOP 18,000/yr** (+ ~10 hrs setup = MOP 1,493 notional time).
- **Direct Payroll Cash Savings (Spec §7 rule):** **MOP 0** (you will not fire your bid coordinator).
- **Reclaimed Salaried Capacity (estimate: 2.5 net hrs saved/bid @ MOP 149.33/hr):**
  - At **24 bids/yr**: `60 hrs/yr` = **MOP 8,960 notional** (**-MOP 9,040** below the MOP 18,000 fee!).
  - At **60 bids/yr**: `150 hrs/yr` = **MOP 22,400 notional** (**+MOP 4,400** notional above fee, still MOP 0 cash unless avoiding external translation or bidding on extra contracts).
- **Unvalidated Upside Hypotheses (Not Promised as Fact):** Avoiding freelance PT↔ZH translation (if 25% of bids × MOP 1,200 = MOP 7,200/yr at 24 bids or MOP 18,000/yr at 60 bids) or preventing 1 fatal disqualification per year (unverified given Art. 23 conditional admission).

### Our Provider Ledger (Existing Macau Multi-Tenant Cloud + 200 RMB 潤雲 H200 — Excluding Grants)
- **Fully Loaded Path 1 (`≤35B` SFT→GRPO) Build:** **MOP 295,220** = MOP 100k core software/scraper/Vault/BOQ + **MOP 160k** independent bilingual labeling (`1,000` double-reviewed cases) + **MOP 35k** ML/RL eng + **MOP 220** (`200 RMB`) 潤雲 H200 compute (**0.07% of build**).
- **Path 1 Fixed Annual Ops:** **MOP 64,000/yr** (MOP 24k/yr allocated multi-tenant data-center GPU share + MOP 40k/yr annual drift QA).
- **Path 1 Variable Cost/Client:** **MOP 9,000 Y1** (MOP 6k CAC + MOP 2.4k support + MOP 600 hosting) / **MOP 3,000 Y2+**.
- **Path 1 Y1 Break-Even @ MOP 18,000/yr:** **40 paying clients** (MOP 9,000 Y1 contribution each).
- **Direct Contrast with Path 2 (Ordinary Software + Frontier API, Zero RL):** Build **MOP 120,000** (-MOP 175k), Fixed Ops **MOP 15,600/yr** (-MOP 48.4k/yr), Variable API **MOP 7–49/client/yr** (24 public tenders), Y1 Break-Even **14.2 paying clients**. Even under **founder zero-salary sweat equity**, Path 1 requires ~**MOP 65,220** out-of-pocket cash (independent test review) vs. **MOP 27,500** for Path 2 — requiring **770 paying Macau contractors** for API savings (MOP 49/yr) to repay the extra MOP 37,720 cash delta!

---

## 6. Direct Question to the Business Owner

Given the exact terms, price (**MOP 18,000/yr**, free 48-hour diagnostic, optional creditable **MOP 6,000** pilot), technical limits, and competing alternatives above — **would you spend your own Macau company's money on this custom `≤35B` SFT→GRPO offer?** Please give your verdict (`BUY`, `CONDITIONAL BUY`, or `REJECT`), strongest alternative, decisive calculation, top three objections, and whether the case is fixable or irreparable within its stated Spec §1–§8 limits.
