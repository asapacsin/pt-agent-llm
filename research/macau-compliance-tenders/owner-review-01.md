# Independent Business Owner Review 01 (`agents/business-owner.md`)

> **Review Execution Metadata & Harness Disclosure (`AGENTS.md` / Spec §9):**
> - **Date:** 2026-12-26
> - **Reviewer Agent:** Fresh independent subagent `macau-business-owner` (`conversationId: f3a793cf1c02d570cab2aa4bf9bbe926`, fresh initial context, zero prior conversation history).
> - **Model Harness Limitation Disclosed Transparently:** [AGENTS.md](../../AGENTS.md) and [agents/business-owner.md](../../agents/business-owner.md) specify `gpt-6.3-astra` at `reasoning_effort="high"` with `fork_turns="none"`. This environment's `invoke_subagent` tool does not expose `gpt-6.3-astra` or a reasoning-effort parameter (permitting only `inherit`, `flash_lite`, `flash`, `pro`). The reviewer was therefore invoked in a fresh context using `Model: "inherit"`.
> - **Verdict Preservation:** The independent reviewer's full response below is preserved verbatim without editing or softening. Per [AGENTS.md](../../AGENTS.md), a simulated buying verdict cannot establish actual customer demand or commercial success.

---

# Independent Sceptical Macau Business Owner Review (`agents/business-owner.md`)

> **Simulated Buying Verdict (Role-Play Only): `REJECT`**
> *Disclaimer: Per [agents/business-owner.md](../../agents/business-owner.md), this verdict is a simulated commercial challenge—not a live market survey and not proof that every Macau AI product or non-RL procurement software is infeasible. However, it IS a hard rejection of the exact offer in [owner-pitch-01.md](owner-pitch-01.md) and a finding that **all three sub-candidates (A1, A2, B) are commercially irreparable under the stated `≤35B` SFT→GRPO + 200 RMB 潤雲 H200 limits** of [macau-sft-grpo-product-requirements.md](../../docs/specs/macau-sft-grpo-product-requirements.md) and [macau-200rmb-h200-business-plan.md](../../docs/specs/macau-200rmb-h200-business-plan.md).*

---

## 1. Plain-Language Buying Decision

I would spend **MOP 0** of my Macau company's money on this offer:
- **Annual Subscription (MOP 18,000/yr):** **REJECT.** At 24 government bids/year, I write a **MOP 18,000 cash cheque**, save **MOP 0 in payroll cash** (I cannot lay off my bid coordinator), spend **10+ hours onboarding** and **1.5 hours manually checking every single bid**, and—even accepting your unmeasured time-savings guess—recover only **MOP 8,960 of notional staff time** (a **-MOP 9,040/yr** deficit before setup). Even at 60 bids/year, I still save **MOP 0 direct cash** while paying **4.7×–8.9× more** than commercial AI suites that already work in Portuguese and Traditional Chinese today.
- **30-Day Paid Pilot (MOP 6,000 fixed):** **REJECT.** You are asking me to pay **MOP 6,000**—more than a *full year* of ChatGPT Business (MOP 3,840/yr) or M365 Copilot (MOP 2,016/yr)—for a 30-day test covering roughly **2 bids** (MOP 3,000/bid for a 24-bid SME), with **zero** measured local accuracy, **no** contractual pass/fail accuracy threshold, **no** minimum tender count, **no** refund trigger if the tool misses mandatory clauses, and **no** explicit PDPA deletion/NDA terms for uploading my real `M/1`, `M/8`, tax consents, and BOQs.
- **Free 48-Hour Diagnostic (1 Public PDF):** **REJECT for now.** You have **zero** trained local models today, and grading **one** public PDF proves nothing commercially—any seller can hand-verify a single PDF in 48 hours to look accurate.
- **What (if anything) could earn a look:** Nothing under your `≤35B` SFT→GRPO architecture. I would only consider a narrow, **non-RL** deterministic Macau workflow tool (`pcp.gov.mo` Art. 62 3-day errata monitor + Macau Company Vault `M/1`/`M/8` expiry alerts + deterministic BOQ/envelope checker + scanned-PDF OCR + frontier cloud API strictly on public PDFs) if it were **already built**, passed a **blinded 10-tender stress test** (including scanned stamped notices and Portuguese-heavy clauses), carried explicit NDA/data-deletion guarantees, and cost **≤MOP 3,600–6,000/yr** (or **MOP 150–250/bid** pay-as-you-go with zero lock-in). Even then, whether SMEs would pay that remains **UNRESOLVED**—and dropping `≤35B` SFT→GRPO violates your own Spec §1 requirement.

---

## 2. Strongest Relevant Alternatives (Evaluated Under Equal Standards)

| Alternative | Cash Cost to Buyer | Verified Strengths | Honest Weaknesses / Missing Evidence (Equal Standards) |
|---|---:|---|---|
| **Alt A (Available Today): Existing Bid Coordinator + Standardized Law 10/2025 Excel Checklist + M365 Copilot Business (`US\$21/mo`, 1 seat) or ChatGPT Business / Claude Team (`US\$20/seat/mo`, 2 seats)** | **MOP 2,016–3,840/yr** *(4.7×–8.9× cheaper than your MOP 18,000/yr)* | Available immediately; zero training on business workspace data; native 128K–1M context reads full 80–120 pp public `pcp.gov.mo` PDFs without chunking collapse; handles `zh-Hant`/`pt`/`en` today; works directly with Word/Excel BOQs; zero vendor-survival risk. | No automated `pcp.gov.mo` Art. 62 3-day errata polling; no automated `M/1`/`M/8` expiry tracker; no deterministic Python substring verification or BOQ audit script; manual file upload & prompting; Macau Law 10/2025 extraction accuracy is also **unmeasured**. |
| **Alt B (Direct Functional Equivalent — "Path 2"): Ordinary Deterministic Macau Software (`pcp.gov.mo` Radar + Local Python Vault/BOQ/Envelope Rules) + Frontier Cloud API on Public Zero-PII PDFs** | **Could be priced at MOP 4,800–9,600/yr** *(provider API cost is only **MOP 7.20–49/client/yr** for 24 tenders)* | Identical Macau PDPA protection (private BOQ/Vault never touch any LLM); native 128K–1M long context; eliminates **MOP 175k–271k** RL build & **MOP 48.4k/yr** GPU/drift ops; lowers provider break-even from **40–51 clients** to **15 clients**; vendor far more likely to survive. | Not yet built off-the-shelf for Macau Law 10/2025; exact Macau `pt`/`zh-Hant` accuracy **unmeasured** (needs Arm 0 benchmark); external API dependency for public PDFs (easily swappable); still faces MOP 0 direct payroll cash savings for SMEs. |
| **Status Quo (Existing Coordinator + Excel Only)** | **MOP 0 incremental cash** | Zero software fee, zero switching/onboarding cost, staff already understand recurring DSOP/MGTO/IAM boilerplate. | Manual `pcp.gov.mo` errata checking, tedious PT↔ZH cross-checking on non-routine tenders, human BOQ arithmetic slips. |

*Equal-standard check on eliminated candidates' alternatives:*
- **Candidate A1 (Financial Compliance):** Free `amcm.gov.mo` / `bo.dsaj.gov.mo` (`LegisMac`) + free MdME/Big-4 regulatory alerts + M365 Copilot (MOP 2,880/yr) or Claude/ChatGPT (MOP 1,920/seat/yr). *(Weakness: manual circular tracking and unmeasured accuracy, yet still far cheaper than MOP 120k–144k/yr SaaS without triggering AMCM cloud outsourcing approval.)*
- **Candidate B (Trade/Customs):** Free Macau Customs `清關易` (15-min land binding, Jul 2026) + DSEDT EDI locally; Baidu OCR (0.0045–0.010 RMB/call = **MOP 55–110 / 10k docs**), Tencent Multimodal Doc AI (0.04 RMB/page, 0.12 RMB/call = **MOP 1,320 / 10k docs**), TextIn (52 languages incl. `"Factura Comercial"`), and `点捷达` (50+ Fortune 500s, 800+ firms) on the Mainland. *(Weakness: on-prem enterprise SLA license fees for TextIn/Baidu are unlisted/unverified, though public API rates alone demolish custom RL unit economics.)*

---

## 3. Decisive Calculations (Exact Math & Audit of Seller's Errors)

### 3.1 Buyer Economic Math (`owner-pitch-01.md` at MOP 18,000/yr)
*Using the seller's own estimated wage benchmark (MOP 22,000/mo × 13 + MOP 720 FSS = MOP 286,720/yr ÷ 1,920 hrs = **MOP 149.33/hr**) and optimistic unmeasured net time saving (**2.5 hrs/bid** after mandatory 1.5-hr human review):*
- **Direct Payroll Cash Savings (Spec §7 rule):** **MOP 0/yr** (salaried bid coordinator remains on payroll to review checklists, price BOQs, coordinate subcontractor quotes, obtain page-by-page signatures/chops, seal envelopes, and submit).
- **Notional Value per Bid Saved:** `2.5 hrs × MOP 149.33/hr = MOP 373.33/bid` *(unverified; likely overstated because repeat DSOP/MGTO/IAM bidders already reuse boilerplate administrative checklists)*.
- **Break-Even Volume on Notional Time Alone:**
  - Excluding setup: `MOP 18,000 ÷ MOP 373.33 =` **48.2 bids/yr** (~1 government bid every week).
  - Including seller's 10-hr setup (`MOP 1,493`): `MOP 19,493 ÷ MOP 373.33 =` **52.2 bids/yr**.
- **24-Bid/Yr SME Active Bidder:**
  - Notional capacity reclaimed: `60 hrs × MOP 149.33 = MOP 8,960`.
  - Net notional result vs. fee: `MOP 8,960 − MOP 18,000 =` **-MOP 9,040/yr** (**-MOP 10,533/yr** incl. setup).
  - Net cash result: **-MOP 18,000/yr** (even under the unverified freelance-translation hypothesis of `25% × 24 × MOP 1,200 = MOP 7,200`, net cash is still **-MOP 10,800/yr**).
- **60-Bid/Yr High-Volume Contractor:**
  - Notional capacity reclaimed: `150 hrs × MOP 149.33 = MOP 22,400`.
  - Net notional result: `+MOP 4,400/yr` (**+MOP 2,907/yr** incl. setup) — still **-MOP 18,000/yr direct cash** unless verified external spend is eliminated, and still **4.7× pricier** than 2 seats of ChatGPT Business / Claude Team (**MOP 3,840/yr**).
- **Fatal Disqualification Risk Check:** Seller's own verified evidence (`M3`: DSOP Apr 2026 & Sep 2025 = **0/38 bids rejected**, 37 admitted, 1 conditional) plus **Admin Reg No. 19/2026 Art. 23** (`有條件接納` / conditional admission curing documentary omissions) defeats the "one missed annex = lost contract" pitch. Physical/operational fatal rejections (late delivery, unsealed/wrong envelope, missing signature/price) cannot be prevented by an LLM text parser.

### 3.2 Provider Economics, Budget Undercount Audit & Path 1 vs. Path 2 Arbitrage
*Auditing [README.md](README.md), [owner-pitch-01.md](owner-pitch-01.md), and [implementation.md](implementation.md) together reveals a **major arithmetic understatement** in the seller's own books:*
- **Seller's Internal Dataset Cost Undercount:**
  - [implementation.md](implementation.md) §4.2 and [owner-pitch-01.md](owner-pitch-01.md) §3 explicitly require **`600` train + `200` val + `800` untouched dual-reviewed test (`400 zh-Hant`, `400 pt`) = `1,600` reviewed bilingual cases**.
  - Yet [README.md](README.md) §3.2 B and [owner-pitch-01.md](owner-pitch-01.md) §5 budget only **`1,000` cases** (`MOP 160,000` @ MOP 160/case), and sweat equity ([README.md](README.md) §3.2 C) budgets only **`400` test cases** (`MOP 50,000` @ MOP 125/case)!
  - **Corrected Path 1 Labeling Cost:** `1,600 × MOP 160 = MOP 256,000` (**+MOP 96,000 understated**). Corrected sweat-equity dual-reviewed test cost: `800 × MOP 125 = MOP 100,000` (**+MOP 50,000 understated**).

| Economic Metric | **Path 1 Stated (`≤35B` SFT→GRPO)** | **Path 1 Corrected (`1,600` Cases per `implementation.md`)** | **Path 2 (Ordinary Software + Frontier API, Zero RL)** | **Path 1 Penalty vs. Path 2** |
|---|---:|---:|---:|---:|
| Year-1 Fixed Build Cost | MOP 295,220 *(200 RMB GPU = **0.07%**)* | **MOP 391,220** *(200 RMB GPU = **0.056%**)* | **MOP 120,000** | **+MOP 175,220 to +MOP 271,220** |
| Fixed Annual Ops (GPU/Drift QA vs. CPU/Rules) | MOP 64,000/yr | MOP 64,000/yr | **MOP 15,600/yr** | **+MOP 48,400/yr** |
| Total Y1 Fixed Outlay | MOP 359,220 | **MOP 455,220** | **MOP 135,600** | **+MOP 223,620 to +MOP 319,620** |
| Variable Cost / Client (Y1) | MOP 9,000 *(incl. MOP 600 hosting)* | MOP 9,000 | **MOP 8,449** *(incl. **MOP 49** Sonnet API; **MOP 7.20** DeepSeek/Qwen)* | **+MOP 551/client/yr** |
| Y1 Contribution Margin @ MOP 18,000/yr | MOP 9,000/client | MOP 9,000/client | **MOP 9,551/client** | **-MOP 551/client** |
| **Y1 Full Payback Break-Even Clients** | **40 clients** (`39.9`) | **51 clients** (`50.6`) | **15 clients** (`14.2`) | **2.8×–3.6× harder** |
| **Founder Zero-Salary Out-of-Pocket Cash** | MOP 65,220 *(400 test cases)* | **MOP 115,220** *(800 test cases)* | **MOP 27,500** *(100 eval cases)* | **+MOP 37,720 to +MOP 87,720 cash** |

- **Decisive Arbitrage Proof:**
  1. **Strict Dominance at Every Scale:** Because Path 1's variable hosting (`MOP 600/client/yr`) is already **higher** than Path 2's Frontier API cost (`MOP 49/client/yr` Sonnet for 24 public tenders, or `MOP 7.20/client/yr` DeepSeek/Qwen), **Path 1 NEVER pays back Path 2 at any customer count** under the seller's own unit costs.
  2. **Even Setting Path 1 Variable Hosting Delta to MOP 0:**
     - Covering just the incremental GPU-vs-CPU server fixed cost (`MOP 24,000 − MOP 3,600 = MOP 20,400/yr`) via MOP 49/yr API savings takes **`20,400 ÷ 49 = 416 paying clients`**.
     - Covering the full annual fixed ops penalty (`MOP 64,000 − MOP 15,600 = MOP 48,400/yr`) takes **`48,400 ÷ 49 = 988 paying clients`** against Sonnet—or **`48,400 ÷ 7.20 = 6,722 paying clients`** against DeepSeek/Qwen (**more than all `>6,600` suppliers registered on `pcp.gov.mo`**!).
     - Even under founder zero-salary sweat equity, recouping the extra out-of-pocket cash (`MOP 37,720` stated / `MOP 87,720` corrected) via MOP 49/yr API savings takes **770 to 1,790 paying Macau contractors**.
  3. **Broken Bootstrap Capital Ladder:** [macau-200rmb-h200-business-plan.md](../../docs/specs/macau-200rmb-h200-business-plan.md) §5 & §6.1 relied on **2–3 paid pilots at MOP 20k–30k** (`MOP 40k–90k` cash) to fund Phase-1 bilingual QA (`MOP 15k–30k`) and convert to **MOP 48k–144k/yr** subscriptions. Slashing the pitch to **MOP 6,000 pilots** yields only **MOP 12k–18k** from 2–3 pilots—failing even to cover the seller's own Phase-1 QA bill and leaving me as a buyer exposed to an undercapitalized vendor abandoning the product mid-year.

---

## 4. Three Most Important Objections (and What Would Address Them vs. What Is Irreparable)

### Objection 1: Negative Cash ROI, Unverified Risk-Avoidance Value, and Operational Blind Spots for the Buyer
- **Why this kills the purchase:** At MOP 18,000/yr, a 24-bid SME loses MOP 9,040/yr even in notional time and MOP 18,000/yr in cash; mandatory 1.5-hr human review + 12-month fee liability cap leaves all legal and pricing risk on my shoulders; Art. 23 conditional admission + DSOP 0/38 rejections debunk the fear-of-DQ pitch; and the pilot omits tender counts, measurable acceptance gates, and PDPA deletion rules. Worse, [implementation.md](implementation.md) relies solely on `PyMuPDF` text parsing with **no OCR layer**—yet Macau government tender annexes, stamped addenda, and Art. 62 notices are frequently scanned image PDFs, where `PyMuPDF` + exact-substring verification will silently drop or flag valid obligations as `[UNVERIFIED]`.
- **What evidence or concrete change would address it:** (a) Independent Macau empirical evidence showing frequent non-curable documentary disqualifications or verifiable external cash spend (e.g., paid translation invoices) eliminated by the tool; (b) OCR/layout handling for scanned stamped PDFs; (c) an explicit pilot contract defining minimum tender count (e.g., ≥5 live tenders), objective recall/precision gates (e.g., ≥98% recall on mandatory items), PDPA data-deletion terms, and full refund on miss; and (d) pricing cut to **≤MOP 3,600–6,000/yr** (or **MOP 150–250/bid**) so it competes rationally against MOP 2,016–3,840/yr Copilot/Claude/ChatGPT. *(Note: Cutting price to MOP 6,000/yr destroys Path 1's economics completely—requiring >150+ clients just to recover fixed costs.)*

### Objection 2: Fatal Architectural & Economic Arbitrage — Custom `≤35B` SFT→GRPO Is Strictly Dominated by Ordinary Software + Frontier Cloud APIs (**IRREPARABLE under Spec §1 Limits**)
- **Why this kills the direction:** You admit in [implementation.md](implementation.md) §1 that **100% of my confidential company data** (Vault, `M/1`, `M/8`, BOQ pricing) runs in deterministic local Python (`L4`) with zero LLM involvement, while **100% of documents sent to the LLM (`L2`/`L3`) are public, zero-PII `pcp.gov.mo` PDFs**. That completely eliminates PDPA Law 8/2005 as a justification for self-hosted `≤35B` RL! Paying an extra **+MOP 175k–271k upfront**, **+MOP 48.4k/yr fixed ops**, and **+MOP 551/client/yr** to avoid **MOP 7.20–49/client/yr** of frontier API calls on public PDFs is commercial malpractice—and your **1,000-vs-1,600 labeled-case budgeting error** undermines trust in your competence to keep the service running.
- **Why it is irreparable under stated limits:** Under [macau-sft-grpo-product-requirements.md](../../docs/specs/macau-sft-grpo-product-requirements.md) §1 & §6, the product **must** be powered by a `≤35B` SFT→GRPO model validated on an independently reviewed untouched bilingual split and must justify its total delivery cost against inexpensive software alternatives. For low-volume public Macau PDFs (24–60 tenders/client/yr), **no realistic tuning of the 200 RMB H200 budget fixes this**, because GPU compute is **0.056%–0.07%** of build cost while labeling, ML engineering, drift QA, and data-center GPU hosting dwarf MOP 7–49/yr APIs by two orders of magnitude. Only **dropping the `≤35B` SFT→GRPO mandate** (moving to Path 2) removes this penalty.

### Objection 3: Unbridged `≤35B` SFT→GRPO Technical & Transfer Gap for Real Bilingual Legal/Tender Extraction (**IRREPARABLE Without Violating the Bootstrap Cost Model**)
- **Why this kills confidence:** Your chosen production model (`Qwen3-4B`) has **zero** qualifying `≥95%` SFT→GRPO evidence in the entire literature packet. Every realistic compliance, table-QA, and Chinese structured-extraction study (`R1` F1 0.619–0.647, `P1` 83.95% with 18.60 FP/rule, `J1` 88.4% even after **40,000** Chinese samples with GSPO, `L1` ≤86.2% where LoRA SFT beat GRPO in 15/18 settings) fell well short of 95%. Expecting `Qwen3-4B` to hit `≥95%` exact end-to-end obligation extraction separately in `zh-Hant` and `pt` from just **600 training cases** (`300/language`), while dodging `Evon` language/context collapse (`95.9% → 14.0%` at 128K) and `N1` pseudo-label poisoning, is wishful thinking—not engineering.
- **What evidence would address it (future work, NOT requested in this literature stage):** Published or later-measured matched-compute 5-arm ablation (including Arm 0 Frontier API) showing a `≤35B` SFT→GRPO model clearing `≥95%` end-to-end exact obligation extraction (not binary gating or NLI proxy) on real multi-page compliance/procurement PDFs **and** beating both continued LoRA SFT (`p<0.05`) and Arm 0 on total delivered cost. Under current published literature and the 200 RMB / low-volume Macau constraint, that gap remains unbridged.

---

## 5. Explicit Audit of the `≤35B` SFT→GRPO Literature Claims (Spec §4 & §5)

*Checking baseline `<95%` → final `≥95%` on the same task, exact metric, test size, precision, actual GRPO contribution, and transfer limitations:*

1. **Qualifying `<95% → ≥95%` English Papers (Only 2 Commercial-Eligible — Both Narrow Toy/Gating Tasks):**
   - **Troiani et al. (`T1`, 2026, `arXiv:2610.03213`, peer-reviewed workshop):** `Gemma 3 4B` (4.3B dense, ≤35B), **BF16** LoRA (`r=32`) SFT → Dr. GRPO (`G=16`), vLLM **BF16** eval. Cross-MCP binary tool-appropriateness classification (English, **$N=9,736$** pairs). Baseline **87.48%** → SFT **93.78%** → SFT+Dr. GRPO **96.13%** (95% BCa CI `[95.73, 96.50]`). **Actual GRPO lift:** Genuine **+2.35 pp** pushing score across 95% (FNR `5.77% → 2.94%`). **Transfer limit:** Binary `appropriate: bool` gating only—zero argument extraction, zero verbatim citation, zero execution; English-only; Gemma commercial restrictions.
   - **Wang (`W1`, Aug 2026, non-peer-reviewed technical report):** `Qwen3-0.6B` (606M dense, Apache 2.0, ≤35B), 4-bit LoRA SFT → **BF16** GRPO (`G=8`), **BF16** eval. GroundedToolBench-mini 2-step lookup (English, **$N=100$**). Baseline **0/100** → SFT **98/100** → SFT+GRPO **99/100** (95% Wilson CI `[94.6, 99.8]` — lower bound dips below 95%). **Actual GRPO lift:** **+1/100 (statistically inconclusive)**; SFT already hit 98%. **Transfer limit:** Synthetic 2-step task; BFCL Simple collapsed `88% → 16%` (0/25 multi-turn); its single failure mis-copied `21.59` as `1.59` (fatal numeric corruption for bid bonds/BOQs).
   - **Sivaram (`SQ`, Nov 2026, HF blog — DISQUALIFIED):** `Tiny Aya Global 3.35B` (**CC-BY-NC 4.0** non-commercial license; exact eval precision under-specified in matrix), $N=111$ SQLite tasks, `18.0% → 97.3% SFT → 99.1% GRPO` (+1.8 pp, SFT already >95%, 90% zero-variance GRPO steps, BFCL collapsed `0.92 → 0.24–0.45`). Critically, its own self-hosted vs. API crossover required **100,000 queries/month**, confirming low-volume Macau workflows fail self-hosted ROI.
2. **Closest Real-World Compliance, Grounding & Chinese Extraction Studies (ALL `<95%` Exact Accuracy):**
   - **RSAT (`R1`, `arXiv:2605.00199v2`):** `Qwen 2.5 7B` / `Llama 3 8B` (BF16 LoRA SFT→GRPO, 2.3–5.5 H100 hrs/model, $N=500$ table QA). Citation validity 99.2% and circular DeBERTa-v3 NLI 97.7%, **but** real **Answer F1 plateaued at 0.619–0.647** (EM `0.000–0.018`). Proves 30 H200 hrs is enough raw GPU time, *not* that `≤8B` hits 95% exact extraction.
   - **P4IR (`P1`, `arXiv:2606.22402v2`):** `Mistral 7B` LoRA SFT→GRPO on Singapore building-code compliance ($N=68$). Beat Opus 4.5 / GPT-5.2 on edit distance, **but** CodeBERT Precision stopped at **83.95%** with **18.60 hallucinated false positives per rule** remaining.
   - **51job (`J1`, `arXiv:2612.04106v1`):** `Qwen3-4B` (4.09B BF16 + LoRA `r=32`, no-CoT, $N=4,388$ Chinese). Uses **GSPO** (not GRPO), and even with **40,000 labeled Chinese samples**, 8-field JSON exact match capped at **88.4% (<95%)** (dim match 64.1%). Self-hosting paid off only at massive batch ad/resume volume.
3. **Counterevidence Constraining Architecture:**
   - **Dialpad (`L1`, `arXiv:2609.17848`):** Across Qwen3 `0.6B–32B` BF16 ($N=1,000$/benchmark), **LoRA SFT beat SFT→GRPO in 15/18 in-distribution and 48/54 cross-dataset settings** (xLAM peak 86.2% GRPO vs. 89.7% SFT).
   - **Evon (`E1`, `arXiv:2610.15371v1`):** 31.75B model suffered **8.7% → 91.7%** English language collapse under GRPO without target-language reward, and **95.9% (8K) → 14.0% (128K)** long-context collapse.
   - **Pseudo-Labels (`N1`, `arXiv:2610.32572`):** Noisy teacher pseudo-labels poison SFT and destroy GRPO variance (direct GRPO beat noisy SFT by up to 18.1 WER pts), invalidating cheap unreviewed `Qwen3-32B` synthetic labeling.
4. **Precision & Transfer Verdict:** All qualifying `≥95%` scores are **BF16** and **English-only** (`pt`/`zh-Hant` and FP8/INT4 quantization remain unvalidated future work per Spec §1/§4). More importantly, **no paper in the packet shows `≤35B` SFT→GRPO clearing `≥95%` on multi-field compliance or procurement extraction in ANY language**.

---

## 6. Verdict Across All Three Sub-Candidates Under Stated Limits

Can **any** of the three sub-candidates survive within [macau-sft-grpo-product-requirements.md](../../docs/specs/macau-sft-grpo-product-requirements.md) (`≤35B` SFT→GRPO beating alternatives on cost & ≥95% target) and [macau-200rmb-h200-business-plan.md](../../docs/specs/macau-200rmb-h200-business-plan.md) (200 RMB 潤雲 H200 + existing multi-tenant cloud, commercial viability ex-grants)?

**NO — all three fail within their stated limits:**
1. **Candidate A1 (Financial Regulatory Compliance — `AMCM`/`BO`/`GIF`):** **FAILS (Irreparable under stated limits).** Tiny Macau ceiling (~32 banks, 27 insurers, ~76 regulated entities; 449 lawyers), low event frequency (~30–60 circulars/yr; 526 STRs across all 59 banks & insurers in H1 2026 = ~18/institution/yr), MOP 0 direct cash savings against free `amcm.gov.mo`/`LegisMac`/Big-4 alerts + MOP 1,920–2,880/yr AI seats, `P4IR`'s 18.60 FP/rule ceiling, and hard **AMCM cloud outsourcing walls** (`017/020/021/B/2023-DSB`, `002/003/B/2025-DSG` requiring due diligence, board approval, and 30-day AMCM notice) that a 200 RMB bootstrap startup cannot clear directly. (Channeling through CTM AI Hub lacks verified terms/demand and still does not fix zero cash buyer ROI.)
2. **Candidate A2 (Public Procurement Tenders — `pcp.gov.mo` / Law 10/2025):** **FAILS (Irreparable under the `≤35B` SFT→GRPO mandate).** Largest local pool (>6,600 registered suppliers) and real Sep 1, 2026 statutory trigger, **but** fails buyer cash ROI at MOP 18,000/yr (-MOP 9,040 notional / -MOP 18,000 cash at 24 bids/yr; Art. 23 conditional admission + 0/38 DSOP rejections) and is **mathematically crushed by Path 2** (ordinary local Python + MOP 7–49/yr frontier API on public zero-PII PDFs) on upfront cost, fixed ops, variable cost, long context, and time-to-market.
3. **Candidate B (GBA / Lusophone Trade & Customs Docs):** **FAILS (Irreparable under stated limits).** Direct Lusophone exports to Macau were only **MOP 1.47B** in 2025 (MOP 1.17B Brazil meat/seafood, MOP 290.7M Portugal; ~1% of Macau external trade) in a zero-tariff free port with free `清關易` (15-min land binding) and DSEDT EDI; broader China–Lusophone trade (US\$225.8B) is a scanned-document OCR/VLM + `单一窗口` EDI problem already commoditized at **0.0045–0.12 RMB/call** by Baidu, Tencent, TextIn, and `点捷达`.

*Spec §8 Implication:* The evidence strongly supports **`Candidate proven not working within its stated limits`** for **A1, A2, and B** as `≤35B` SFT→GRPO products on the 200 RMB bootstrap plan (while leaving non-RL ordinary workflow software for A2 as an untested separate commercial hypothesis outside Spec §1).

---

## 7. Unresolved Questions (Explicitly Labelled `UNRESOLVED`)

1. **`UNRESOLVED` — Active Annual Bidder Distribution on `pcp.gov.mo`:** Out of `>6,600` registered suppliers and `4,905` construction establishments, how many firms actually submit ≥24, ≥48, or ≥60 government bids/year?
2. **`UNRESOLVED` — Territory-Wide Macau Law 10/2025 Disqualification Causes:** Beyond the 2-tender, 38-bid DSOP sample (`0/38` rejected), what percentage of Macau bids suffer non-curable documentary disqualifications vs. curable Art. 23 omissions vs. physical/deadline errors vs. losing on price?
3. **`UNRESOLVED` — Scanned-Image Share of Real `pcp.gov.mo` PDFs & Art. 62 Errata:** What proportion of live Macau tender specifications, annexes, and errata are image-only scans that break `PyMuPDF` text extraction and verbatim-substring verification?
4. **`UNRESOLVED` — Real SME Cash Willingness-to-Pay for Non-RL Procurement Workflow Software (Path 2):** If `≤35B` SFT→GRPO were dropped and a lightweight Macau `pcp.gov.mo` Art. 62 radar + Company Vault + BOQ/envelope checker + Frontier API tool were priced at MOP 3,600–9,600/yr (or pay-per-bid), would active Macau contractors actually pay for it, and do they actually incur recurring freelance PT↔ZH translation invoices?
5. **`UNRESOLVED` — Measured Macau `zh-Hant` & `pt` Accuracy (Future Work per Spec §1/§4):** Neither Frontier Cloud APIs (Arm 0) nor `Qwen3-4B` LoRA SFT / SFT→GRPO (Arms 1–4) have measured accuracy on Macau Law No. 10/2025 tenders *(explicitly deferred; no model downloads, training, or benchmark runs requested here)*.
6. **`UNRESOLVED` — Unlisted Enterprise Pricing & Channel Terms:** Private on-prem SLA pricing for TextIn/Baidu OCR (Candidate B) and actual CTM AI Hub onboarding criteria/revenue share for a bootstrap startup (Candidate A1) are unverified.
7. **`UNRESOLVED` — 潤雲 Promo Rate Durability:** Whether the 6.67 RMB/hr H200 promo rate (vs. 12.55 RMB/hr public rack rate) persists is unverified, though economically immaterial since raw GPU compute is `<0.1%` of Path 1's true build cost.
