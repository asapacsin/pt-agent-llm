# On-Premise Bilingual Reservation-Change & Policy Desk Assistant for Macau Multi-Property Hotel Groups

**Final Decision (Spec §8) — `Candidate proven not working within its stated limits` across all three evaluated Macau hospitality/MICE workflows** (Reservation Changes & Cancellations, Supplier/OTA Invoice Reconciliation, and Event/MICE Service Quotation Preparation) as standalone Macau-market custom $\le 35\text{B}$ SFT→GRPO products. Sections 1–4 preserve the initial research brief and Pitch 01 submitted to independent sceptical review under [agents/business-owner.md](../../agents/business-owner.md) (which returned **`REJECT`**); Section 5 records the acknowledged Pitch 01 errata, post-review primary-source verification (frontline Macau wages, NVIDIA GeForce EULA / enterprise HA L4 pricing, HK/Macau WeChat/WhatsApp AI competitors, and realistic provider costs), and the decisive economic and technical proof closing the feasible price corridor within stated limits. No model weights were downloaded, trained, or locally evaluated.

[Published SFT/GRPO evidence & model sizing](research-packet.md) · [Tools, localisation & Linux plan](implementation.md) · [Sales pitch 01](owner-pitch-01.md) · [Independent review 01 (REJECT)](owner-review-01.md) · [Seller response & proof](owner-response-01.md) · [Prior rejected supplier-credit study](../macau-credits/README.md)

---

## 1. Executive Summary & Why This Direction Was Selected

1. **Macau Sector Significance (Primary DSEC / MGTO / MHA 2025–2026 Data)**:
   - Tourism & hospitality dominate Macau's economy: **40,069,360** visitor arrivals in 2025 (+14.7% YoY; **39,492,076** in Jan–Nov 2026, +8.2% YoY), generating **MOP 278.21B** total visitor spending in 2025 (**MOP 80.12B** non-gaming) against **MOP 418.04B** GDP.
   - Hotels generated **MOP 44.13B** in 2025 receipts (+1.9% YoY; **MOP 20.87B** room sales) across **148 establishments** and **45,165 guest rooms** (45,382 in Oct 2026), accommodating **14,559,875 hotel guests** at **89.4%** occupancy (**90.9%** in Jan–Oct 2026; 5-star **93.6%**; Galaxy 9-hotel cluster **98%–99%**; Sands Macao **99.1%**) and **1.7–1.8 nights** average stay, at **MOP 1,353.3** average room rate (2025; Jan–Aug 2026 **MOP 1,348.0**, 5-star **MOP 1,506.3**).
   - **Concentrated enterprise structure & tight labor market**: Hotels engaged **61,311 workers** in Q3 2026, with **93.0%** employed in large establishments ($\ge 200$ staff). Hotel payroll reached **MOP 14.94B** (+6.7% YoY); Management & Contractual Services took **24.9%** of **MOP 17.11B** operating expenses (~**MOP 4.26B**). Average full-time hotel monthly earnings (excl. irregular bonuses) stood at **MOP 20,980** overall (+2.9% YoY) and **MOP 26,310** for resident employees (+2.2% YoY) — equivalent to **~MOP 287,006/yr** overall (~MOP 150/hr) and **~MOP 359,921/yr** resident (~MOP 187.5/hr) loaded with Macau's standard 13th-month bonus and statutory costs (cf. Sands China Jan 2026 1-month bonus announcement). Hotel job vacancy rate rose to **3.4%** (+0.4 pp YoY, ~2,100 unfilled roles) with **3.7%/quarter** (~14.8%/yr) turnover amid **2.4%** local resident unemployment.
2. **Macau Regulatory & Channel Wedge**:
   - **Law No. 8/2005 (PDPA, Articles 19–20)**: Macau maintains **no adequacy white list** for overseas personal-data transfers (Chambers 2026); exporting guest reservation PII (names, passport/ID refs, WeChat IDs, phones, folios) to US/EU cloud chatbots triggers PDPB authorisation or strict Article 20 derogations, while the 2024 GBA Standard Contract covers only Mainland GBA cities, not US/EU clouds.
   - **Law No. 13/2019 (Cybersecurity Law)**: Gaming concessionaires (operating most of Macau's large multi-property resorts) are statutory **private critical infrastructure operators** subject to local security-log retention, incident reporting, and strict third-party IT governance.
   - **WeChat + Trilingual Channel Gap**: Dominant overseas hotel AI SaaS (**HiJiffy** US\$359/mo/property, **Osvi AI**, **Duve**) run on EU/US multi-tenant clouds and **do not natively support WeChat** (the primary messaging channel for Mainland visitors, >70% of Macau arrivals) alongside Cantonese Traditional Chinese, Portuguese, and English.
3. **Why Published $\le 35\text{B}$ SFT → GRPO Literature Constrains Product Scope**:
   - Three 2026 sources meet the Spec §4–5 $<95\% \to \ge 95\%$ requirement at $\le 4\text{B}$ total params (`Troiani et al. 2026` Gemma 3 4B BF16: **87.48% → 93.78% SFT → 96.13% SFT+GRPO** on $N=9{,}736$ cross-MCP tool gating; `Wang W1 2026` Qwen3-0.6B BF16: **0/100 → 98/100 SFT → 99/100 SFT+GRPO** on 2-step lookup; `SafeQuery 2026` Tiny Aya 3.35B unwrapped 18.0% → 97.3% → 99.1%, disqualified for commercial weights due to CC-BY-NC 4.0).
   - Conversely, peer-reviewed 2026 benchmarks prove $\le 35\text{B}$ models **fail** on open-ended multi-turn booking agents (`ComplexFuncBench Booking.com` 31.1%–36.4%; `Tau-Bench Airline` 66.7%–69.5%).
   - Therefore, our proposed product strictly bounds the models to **Stage 1 Scope/Safety Gating (`Gemma 3 4B` BF16)** + **Stage 2 Read-Only Lookup (`Qwen3-0.6B` BF16)** + **Stage 3 100% Deterministic Macau Policy/Tax/FX Software** + **Human 1-Click Approval** (zero autonomous PMS writes; co-hosted on 1× 24 GB on-prem GPU at ~MOP 18,000/yr amortized).

---

## 2. Equal-Terms Comparison of All Three Candidate Macau Workflows (Spec §2)

All monetary figures use `1 USD = 8.00 MOP` (MGTO Global Indicators 2026 convention).

| Spec §2 Criterion | Candidate 1: Reservation Changes & Cancellations (**Selected for Review**) | Candidate 2: Supplier / OTA Invoice Reconciliation (**Previously Rejected**) | Candidate 3: Event / MICE Service Quotation Preparation (**Ruled Out as Lead**) |
|---|---|---|---|
| **1. Exact buyer, user & recurring request** | Multi-property Macau hotel group / integrated resort **Rooms or Central Reservations Director** (2,500–6,000+ rooms); Reservations Agent handling free-text WeChat / WhatsApp / Email / B2B-agency modification & cancel-fee inquiries. | Resort group **Controller**; Accounts Payable analyst checking paid invoices for uncredited short deliveries/returns (`macau-credits`) or OTA virtual-card (VCC) gaps. | Hotel/convention venue **Sales & Catering Director**; Sales coordinator turning free-text RFPs into room-block, function-space & banquet quotes. |
| **2. Sourced Macau scale & current pain** | **14.56M hotel guests (2025)**, 90.9% occ (2026), 1.8-night stay, **61,311 staff** (93% in $\ge 200$-staff properties), **3.4% unfilled vacancies (~2,100 roles)**, MOP 20,980–26,310/mo base wages, MOP 4.26B contractual services; Cloudbeds 2026 reports 21.8% OTA / 10.6% direct cancel rates; Gartner reports \$13.50 assisted vs \$1.84 self-service contact cost. **Gap**: Residual unstructured queue volume *after* WeChat/web self-service is unmeasured locally. | DSEC 2025 hotel goods + commissions = **MOP 4.60B** (scale only); IAM wholesale checks found 2/348 underweight vegetable batches (no hotel unpaid-credit leakage evidence). **Already rejected** in [macau-credits](../macau-credits/owner-review-01.md). | DSEC **1,861 total MICE events across all of Macau (2025)**; **1,288 Q1–Q3 2026** (**MOP 4.15B** non-gaming receipts; 17.9% govt, 39.3% assoc, 34.8% corp; 86.7% of meetings are 10–199 pax). Global speed data (`Cvent 2026` 5.08-day reply; `VenueSuite` 60% <30m vs 44% >24h; `hivr.ai` Flemings 9.2%→18.8%). **Gap**: Tiny territory-wide volume; 91%–99% Macau room occupancy limits room-block upside; zero Macau lost-RFP baseline. |
| **3. Source systems, APIs, permissions & integration** | Read-only Oracle OPERA Cloud **OHIP** REST APIs (`GET` reservation, availability, rate plan with cancel policy; 10k calls/mo incl., ~\$20/10k extra) or OPERA 5 / Shiji bridge + WeCom/WhatsApp/email inbox. Strict zero-egress on-prem Linux container (PDPA Law 8/2005 + Law 13/2019). Est. per-group integration: **MOP 24,000**. | Paid PO/receipt/invoice CSV exports + supplier mailbox folder (read-only). Est. mapping: **MOP 5,000** (excl. MOP 45k bilingual labeling). | OPERA S&C / Amadeus Delphi / Event Temple / Excel function calendar & banquet catalogue export. Est. integration: **MOP 10,000**. |
| **4. Learned model decision vs. deterministic software** | **Model**: Scope/safety gate (`Gemma 3 4B`, `T1`) + bounded 1–2 tool confirmation/date/action lookup (`Qwen3-0.6B`, `W1`). **Software**: Live OPERA rate/cutoff rules, 10% service charge, 5% Tourism Tax (Law 8/2021), AMCM 1.03 MOP/HKD FX, staff 1-click approval. | **Model**: Link informal credit promises to PO lines & quantities. **Software**: Unit prices, prior credits, settlement accounting. | **Model**: Classify Tier-1 standard package vs custom build + extract pax/dates/package SKUs. **Software**: Space capacity, MOP/HKD pricing, 10%/5% tax, bilingual PDF quote. |
| **5. Current process & inexpensive alternatives** | (a) **Deterministic WeChat/web "Manage My Booking" form** (MOP 60k–80k once, 100% accuracy — **must deploy first**); (b) **HiJiffy Premium** (5 props = **MOP 172k/yr**, EU cloud, no WeChat); (c) **RobosizeME Portfolio** (5 props, 40k–50k tx = **MOP 176k–196k Y1**, on-prem RPA, no NL parsing); (d) **Prompted on-prem Qwen3-14B/32B** (zero training, but 2026 literature shows prompted $\le 14\text{B}$ fails $<95\%$ and BF16 32B needs 4–6$\times$ VRAM); (e) **1 extra resident FTE** (**MOP 360k/yr**). | (a) Odoo/ERP 3-way match + OCR + **targeted clerk (MOP 45k/yr)** capturing 55% vs hypothetical AI 62% (25% fee ate MOP 162k of MOP 168k gain over clerk); (b) **RobosizeME OTA VCC Agent** (**MOP 33.6k/yr + \$699 + \$0.22/res**, on-prem available, 14-day free trial). | (a) **MicePro** (**MOP 14.3k/yr**, \$0 setup, AI proposal maker); (b) **Event Temple** (**MOP 31.9k Y1 / 23.9k Y2+**, OPERA Cloud, AI Sales Coordinator); (c) **Tripleseat** (**MOP 40k Y1 / 36k Y2+**); (d) **hivr.ai** (2,000+ hotels, 160+ langs); (e) **Prompted Cloud LLM API + Odoo/Excel** (**MOP 480/yr** API for 2k RFPs + MOP 25k script). |
| **6. Deliverable, price, benefit & economic verdict** | **Staged offer**: MOP 24k 4-wk Read-Only Audit (hard stop right) → MOP 30k 90-day Pilot (credited) → **MOP 120k/yr** on-prem license (5 props = US\$250/prop/mo). Only viable where buyer has $\ge 18.6\text{k}$ Tier-1 unstructured tickets/yr AND cancellable BPO/overtime/open-FTE cash spend. **Best remaining candidate — submitted for sceptical review.** | **REJECTED** (`owner-review-01.md`): Clerk dominates below 60.56% recovery; MOP 51k unfunded pilot gap; no local leakage proof; RobosizeME commoditises OTA VCC. | **RULED OUT AS LEAD**: Pure cash savings = **MOP 0** (only ~200h/yr saved per venue); territory-wide RFP API token spend is **<MOP 2,400/yr**; \$149–\$375/mo SaaS crushes custom SFT→GRPO price floor (needs 9+ Macau venues for Y1 R&D payback out of ~30–40 MICE hotels). |

---

## 3. Proposed Buyer Workflow & Staged Commercial Offer

### Target Buyer Qualification (Hard Eligibility Rule)
This product is **explicitly disqualified** for single small hotels, SME travel agencies (183 agencies averaging MOP 2.03M gross surplus), or any resort with surplus fixed salaried shift staff where saved minutes yield **MOP 0 cash savings** (Spec §7). It targets **only** a multi-property Macau hotel group (e.g., 5 properties, ~3,500 rooms, ~639k bookings/yr) that has:
1. High residual free-text WeChat / WhatsApp / Email / B2B-agent reservation-change volume **after** deploying deterministic self-service web/WeChat buttons; **and**
2. An identifiable cash labor cost displaced by saved hours: a cancellable reservations **BPO/outsourcing invoice**, recurring **paid overtime**, or **budgeted unfilled reservations vacancies** (consistent with Macau's verified 3.4% hotel vacancy rate and 14.8%/yr turnover).

### Staged Offer Structure (Explicit Downside Cap & Zero Unfunded Pilot Gap)

| Stage | Scope, Duration & Buyer Effort Cap | Price (MOP) | Tangible Deliverable Buyer Keeps | Stop / Exit Right |
|---|---|---|---|---|
| **Stage 0: Read-Only Queue Audit & Self-Service Diagnostic** | 4 weeks; read-only de-identified 90-day ticket export + rate/policy rules; **buyer cap $\le 18$ staff hrs** (MOP 3.6k). Zero PMS write access. | **MOP 24,000** fixed | (1) Channel/language/Tier-1 volume audit; (2) Deterministic WeChat/web self-service deflection blueprint; (3) Verified cash-ROI go/no-go model against buyer's real BPO/overtime/vacancy cost. | **Hard Stop Right**: If residual Tier-1 volume $<18{,}600/\text{yr}$ or projected net cash savings $<2\times$ license fee, STOP. Total buyer exposure capped at **MOP 24,000**. |
| **Stage 1: On-Premise 90-Day Shadow-to-Assist Pilot** | 90 days on buyer's Macau Linux server (1× 24 GB GPU, zero PII egress); **buyer cap $\le 45$ hrs** (IT + Ops + QA, MOP 9.0k); 0 autonomous PMS writes. | **MOP 30,000** fixed (100% credited to Year-1 license upon written sign-off) | Deployed on-prem read-only assistant + **head-to-head ablation report** (`deterministic form` vs `prompted base` vs `LoRA SFT` vs `continued SFT` vs `SFT→GRPO`) on $\ge 300$ double-reviewed Macau bilingual cases + paired shift handle-time measurement. | **Performance Gate**: Buyer scales ONLY if $\ge 95\%$ Tier-1 accuracy overall and separately in `zh-Hant` and `pt`, $<1\%$ wrong-booking rate, and positive net cash value vs best alternative. If SFT-only or prompted base beats SFT+GRPO, buyer gets the simpler winner. |
| **Stage 2: Annual On-Premise License & Support** | 12 months (up to 60,000 Tier-1 drafts/yr across up to 5 properties); quarterly drift & policy-rule audits, security patches, model updates. | **MOP 120,000/yr** (US\$250/prop/mo; MOP 90k balance in Y1 after Stage-1 credit) | Ongoing on-prem software, policy engine, bilingual checkpoints, SLA support, audit logs. Buyer keeps all local audit logs, rules, and datasets built from buyer data. | 30-day non-renewal notice at annual term; full data/log retention on buyer server; zero vendor lock-in; human 1-click approval remains mandatory. |

---

## 4. Numerical Business Case (Python-Verified, Spec §7)

**All volume, handle-time, and accuracy figures below are clearly labelled illustrative estimates** pending Stage-0 measurement. Wage and competitor prices are sourced from primary 2025–2026 records (`1 USD = 8.00 MOP`).

### 4.1 Illustrative Base-Case Assumptions (5-Property, 3,500-Room Macau Hotel Group)
- **Bookings scale**: $3{,}500 \text{ rooms} \times 365 \times 90\% \div 1.8 \text{ nights} = 638{,}750\text{ bookings/yr}$.
- **Residual unstructured queue (estimate, after OTA sync & 30% deterministic WeChat/web self-service deflection)**: **40,000** free-text WeChat / WhatsApp / Email / B2B-agency modification & cancellation-policy inquiries/yr = **28,000 Tier-1 solvable (70%)** + **12,000 Tier-2 complex exceptions (30%)**.
- **Baseline manual labor (estimate)**: Tier-1 at 6.0 min (2,800 hrs) + Tier-2 at 10.0 min (2,000 hrs) = **4,800 hrs/yr (2.50 FTE)**. At Macau's DSEC Q3 2026 loaded full-time hotel average (**MOP 287,006/yr $\approx$ MOP 150/hr**; conservative vs resident loaded rate **MOP 359,921/yr $\approx$ MOP 187.5/hr**), baseline cost = **MOP 720,000/yr**.
- **Assisted workflow (target, unvalidated locally)**:
  - Successful Tier-1 (95% of 28,000 = 26,600): agent verifies & clicks Approve in **2.0 min** (saves 4.0 min).
  - Failed/rework Tier-1 (5% = 1,400): agent spots error/fallback and handles manually in **7.5 min** (+1.5 min penalty).
  - Tier-2 cleanly escalated by Stage-1 Gate (96% of 12,000 = 11,520): saves 1.0 min triage (**9.0 min**).
  - Tier-2 false-positive misrouted as Tier-1 (4% = 480): +2.0 min rework (**12.0 min**).
  - **Net hours saved**: $4{,}800.0 - 2{,}885.7 = \mathbf{1{,}914.3\text{ hrs/yr}}$ (**1.00 FTE**). At 100% cash realization (avoided open-FTE hire / BPO / overtime at MOP 150/hr) = **MOP 287,150/yr gross cash value** (**MOP 10.26** per Tier-1 ticket).

### 4.2 Buyer Ledger (Separate from Provider, MOP before tax)

| Buyer Cost / Benefit Line | Year 1 (MOP) | Year 2+ Steady State (MOP) | Basis / Source |
|---|---:|---:|---|
| Gross cash labor displaced (1,914.3 hrs @ MOP 150/hr, 100% cash realization) | **287,150** | **287,150** | Estimate; strictly requires BPO / overtime / avoided open-FTE hire (DSEC Q3 2026 loaded rate) |
| Stage-0 Audit fee (one-time) | −24,000 | 0 | Fixed offer price |
| Annual On-Prem License fee (Stage-1 MOP 30k credited into MOP 120k) | −120,000 | −120,000 | Fixed offer price (US\$250/property/mo) |
| Buyer on-prem 1× 24 GB GPU server (MOP 50k / 3yr + power/rack) | −18,000 | −18,000 | Market estimate (1× L4/RTX 4090 Linux host) |
| OPERA OHIP metered API buffer (~80k calls/yr) | −4,000 | −4,000 | Oracle OHIP pricing (\$20/10k extra calls; conservative buffer) |
| Buyer IT / Ops oversight & quarterly drift audit (60 hrs/yr @ MOP 200) | −12,000 | −12,000 | Estimate (includes internal review governance) |
| Buyer Year-1 onboarding time (18h Stage 0 + 45h Stage 1 = 63 hrs @ MOP 200) | −12,600 | 0 | Explicit effort cap |
| **Total Buyer Cash & Opportunity Cost** | **−190,600** | **−154,000** | All-in Y2 cost = **MOP 5.50** per Tier-1 ticket |
| **Buyer Net Value After Fees & Costs** | **+96,550** | **+133,150** | **Positive ONLY when cash realization holds** |

### 4.3 Buyer Sensitivity & Break-Even Analysis (MOP 120,000/yr Fee)

| Scenario | Hours Saved / yr | Gross Cash Value (MOP) | Buyer Net Y1 (MOP) | Buyer Net Y2+ (MOP) |
|---|---:|---:|---:|---:|
| **Base case** (28k T1 + 12k T2, 95% acc, 2.0m review, 100% cash BPO/open-FTE) | 1,914.3 | 287,150 | **+96,550** | **+133,150** |
| **Conservative cash realization (70%)** (partial overtime/BPO reduction) | 1,914.3 | 201,005 | **+10,405** | **+47,005** |
| **Fixed salaried shifts (0% cash realization — DISQUALIFIED)** | 1,914.3 | 0 | **−190,600** | **−154,000** |
| **Lower volume** (18k T1 + 8k T2, 100% cash) | 1,234.8 | 185,225 | **−5,375** | **+31,225** |
| **Low volume** (14k T1 + 6k T2, 100% cash) | 957.2 | 143,575 | **−47,025** | **−10,425** |
| **Accuracy shortfall** (85% T1 acc instead of 95%, 100% cash) | 1,657.7 | 248,650 | **+58,050** | **+94,650** |
| **Slower agent verification** (3.0 min/draft instead of 2.0 min, 100% cash) | 1,471.0 | 220,650 | **+30,050** | **+66,650** |
| **Larger integrated resort** (45k T1 + 15k T2, 100% cash) | 3,013.8 | 452,062 | **+261,462** | **+298,062** |

- **Buyer Break-Even Volume (100% cash @ MOP 150/hr)**: **18,585 Tier-1/yr (26,551 total)** in Year 1; **15,017 Tier-1/yr (21,452 total)** in Year 2+.
- **Head-to-Head vs. Alternatives (Year 2+ Annualized Buyer TCO, 5 Properties)**:
  - **1 extra resident reservations FTE (DSEC Q3 2026 loaded)**: **MOP 359,921/yr** (overall hotel FTE **MOP 287,006/yr**) → our all-in MOP 154,000/yr saves **MOP 133k–206k/yr** against hiring 1 open FTE.
  - **HiJiffy Premium (5 properties × \$359/mo)**: **MOP 172,320/yr** (+ setup) — higher fee, EU cloud (PDPA Art. 19–20 / Law 13/2019 friction), **no WeChat**.
  - **RobosizeME Portfolio RPA (5 properties, 40k–50k tx, on-prem)**: **~MOP 176k–196k Y1** — higher fee, back-office RPA only (no Cantonese/PT free-text parsing).
  - **Upgraded WeChat/Web Deterministic Form**: **MOP 60k–80k one-time** (~MOP 30k–40k/yr over 2 yr) — cheaper and 100% accurate on clean direct clicks; **mandatory Step 0 prerequisite**, NOT a competitor to residual unstructured messaging.
  - **Internal IT Prompted On-Prem Qwen3-14B/32B**: ~MOP 60k–80k internal build + GPU (note: BF16 32B needs 80 GB GPU ~MOP 100k+/yr vs 24 GB ~MOP 18k/yr; prompted $\le 14\text{B}$ sits below 95% in `ToolRLA`/`Troiani`/`SafeQuery`). **Stage-1 ablation tests this directly** so the buyer never overpays if prompted base or SFT-only suffices.

### 4.4 Provider Ledger (Separate from Buyer, MOP before tax)

Unlike the prior rejected `macau-credits` study (which loaded MOP 105k of build+labeling onto a single MOP 54k pilot), reusable core product R&D is **self-funded by the vendor** as a multi-group vertical product targeting Macau's 6 gaming concessionaires and regional HK/Macau multi-property hotel operators, while **every customer engagement is direct-margin positive from Stage 0**:

| Provider Cost / Margin Component | Amount (MOP) | Breakdown & Notes |
|---|---:|---|
| **Core Reusable Product R&D (one-time, seller-funded)** | **130,000** | OHIP/PMS read-only adapter + Macau tax/FX/policy engine (180h @ 250 = 45k) + 1,800 double-reviewed bilingual cases (300h @ 150 = 45k) + SFT/GRPO training & ablation harness (80h @ 250 + 5k cloud GPU = 25k) + PDPA/Law 13/2019 container hardening (60h @ 250 = 15k) |
| **Per-Group Stage-0 Audit Only** (if STOP) | **+8,000** | Revenue MOP 24,000 − Direct audit cost MOP 16,000 (64h @ 250) |
| **Per-Group Stage 0 + Stage 1 Walk-Away** (if buyer declines Stage 2) | **+14,000** | Revenue MOP 54,000 − Direct audit/integration/ablation cost MOP 40,000 (160h @ 250 incl. 2k GPU). **No unfunded pilot gap.** |
| **Per-Group Full Year 1 Contribution** | **+74,000** | Revenue MOP 144,000 (24k audit + 120k license) − Direct cost MOP 70,000 (16k audit + 24k pilot/integration + 18k support/drift QA + 12k enterprise sales/admin) |
| **Per-Group Year 2+ Recurring Contribution** | **+96,000** | Revenue MOP 120,000 − Direct cost MOP 24,000 (18k support/monitoring/QA + 6k renewal/admin) |
| **Core R&D Payback (MOP 130,000)** | **1.76 groups (Y1)** / **0.76 groups (24 mo)** | **2 hotel groups** in Year 1 recover 100% of Core R&D with **+MOP 18,000** Year-1 net profit; even **1 retained group** reaches cumulative profit (**+MOP 40,000**) by Month 19. *(Risk: Macau has only 6 gaming concessionaires + ~4–6 mid-size multi-property groups; enterprise sales cycles may take 6–12 months.)* |

---

## 5. Independent Business Owner Review, Errata, Post-Review Empirical Proof & Final Spec §8 Decision

### 5.1 Independent Review Outcome & Acknowledged Pitch 01 Errata
On 2026-12-25, Pitch 01 ([owner-pitch-01.md](owner-pitch-01.md)) was submitted to the independent sceptical reviewer ([agents/business-owner.md](../../agents/business-owner.md)) in a fresh initial context (`macau-business-owner`, conversation `f20dfebbdae7b55a14448b530003f256`; harness disclosure: `gpt-6.3-astra` is not exposed by `invoke_subagent`, so the review ran on `Model: "inherit"`). The reviewer returned a clear **`REJECT`** ([owner-review-01.md](owner-review-01.md)) and identified four drafting/assumption flaws in Sections 3–4 above, all acknowledged and corrected in [owner-response-01.md](owner-response-01.md):

1. **Contradictory Stage-0 stop rule (Line 52)**: Line 52 set the stop gate at *"projected **net** cash savings < 2× license fee"* (MOP 240,000), which Pitch 01's own Base Case (+MOP 96,550 Y1 / +MOP 133,150 Y2+) failed; `owner-pitch-01.md` used gross wording while pairing it with an 18,600 Tier-1 threshold (MOP 190,750 gross < MOP 240,000).
2. **Provider payback math & line-item inconsistency (Lines 116 & 119)**: Under Pitch 01's original figures (Core R&D MOP 130k, Y1 +74k, Y2+ +96k/yr = +8k/mo), **Month 19 reaches MOP 0 break-even**, whereas **+MOP 40,000 cumulative profit is reached at Month 24** (not Month 19). Also, Line 116 wrote `160h @ 250 incl. 2k GPU = 40,000` when `160 × 250` already equals MOP 40,000 (152h @ 250 + 2k GPU = 40,000).
3. **All-grades hotel wage vs. actual frontline reservations wages (Line 14 / §4.1)**: DSEC's MOP 20,980/mo overall (MOP 26,310/mo resident) average blends directors, managers, chefs (`Cooks in Hotels`: MOP 22,880/mo), IT, and finance — overstating frontline reservations clerk cost.
4. **Consumer GPU licensing & non-HA hardware understatement (Line 80)**: NVIDIA's official GeForce Software License prohibits data-center deployment (`"The SOFTWARE is not licensed for datacenter deployment"`), disqualifying consumer RTX 4090 boxes in Law No. 13/2019 hotel data centers.

### 5.2 Post-Review Primary-Source Verification & Closed Price Corridor (Python-Verified)

Rather than adjusting assumptions to chase a simulated `BUY`, we verified all three of the reviewer's structural objections against primary 2025–2026 Macau employer, legal, hardware, and regional competitor records:

- **Verified Macau Frontline Wages & GBA Wage Arbitrage**: Within DSEC's Q3 2026 report (`E_NECI_FR_2026_Q3.aspx`), frontline hotel roles earn **MOP 12,550/mo** (housekeeping) and **MOP 13,400/mo** (waiters); Macau hospitality hiring scales place Front Office Agents at **MOP 9,000–12,000/mo** (Supervisors MOP 13,000–18,000/mo); and **Sands China's Jan 12, 2026** and **Galaxy Entertainment's Jan 2026** official salary notices both cap the non-management frontline raise bracket at **up to MOP 16,000/mo**. Loaded at $1.14\times$ over 1,920 hrs/yr, frontline reservations agents cost **MOP 85.50–114.00/hr** (**MOP 164k–219k/yr**), not MOP 150–187.5/hr. Sands China also operates a cross-border Zhuhai Hengqin shared-services unit (`Zhuhai Hengqin Cotai Information Services Co.`).
- **Verified Enterprise Hardware Floor**: Enterprise **NVIDIA L4 24GB** PCIe cards cost **US\$2,000–\$3,469/card** (OEM up to \$6,100); a Law No. 13/2019-compliant active-passive HA pair (2× enterprise L4 servers + warranty/rack/power) amortizes to **~MOP 56,000/yr** over 3 years. Adding OHIP + WeCom/WhatsApp API fees (MOP 12,000/yr) and IT/Law 13/2019 oversight (MOP 25,000/yr) yields a **MOP 93,000/yr buyer fixed non-fee recurring floor BEFORE any vendor fee**.
- **Verified Regional WeChat/WhatsApp AI Competitors & Macau Sovereign AI Platforms**: Pitch 01 omitted local HK/Macau/GBA platforms that already support native **WeChat + WhatsApp + Cantonese/Mandarin**:
  - **SleekFlow** (HK-based, 7,000+ businesses; WeChat Service Account + WhatsApp Business API + booking/CRM webhooks + PII data masking): Pro **US\$99–\$109/mo (~MOP 9.5k–10.5k/yr)**, Premium **US\$279–\$299/mo (~MOP 26.8k–28.7k/yr)**.
  - **Respond.io** (WeChat + WhatsApp + AI workflows): from **US\$79/mo (~MOP 7.6k/yr)**; **Chatwoot** (open-source self-hosted): **MOP 0 license**.
  - **CTM AI Hub (Huawei-backed, Aug 2026)** and **CITIC Telecom SmartTiDa (launched Dec 21–22, 2026, Macau Daily Times)**: incumbent telecom-backed HK/Macau sovereign data & AI platforms partnered with CTM and Shenzhen Data Exchange.
  - **Tightening Cybersecurity Governance (Dec 24, 2026, Macau Daily Times)**: Macau police are reviewing Law No. 13/2019 as daily critical-infrastructure attacks exceed **10,000/day**, with tighter AI/data rules planned — raising third-party startup InfoSec friction for Macau's 6 gaming concessionaires.

#### Recalculated Buyer & Provider Economics (Upper Frontline Wage MOP 114/hr, Realistic Ops & Enterprise Costs)

| Economic Metric (Annual Steady State, 28,000 T1 + 12,000 T2 Residual Queue) | Buyer @ 100% Cash (MOP 114/hr) | Buyer @ 70% Cash (MOP 114/hr) | Provider Realistic Ledger (MOP 500/hr SI/ML) |
|---|---:|---:|---|
| **Net hours saved** (3.0m verify+manual PMS write, 0m T2 triage, 4% T2 misroute) | 1,279.0 hrs/yr | 1,279.0 hrs/yr | Core reusable R&D (one-time): **MOP 500,000** |
| **Gross cash labor displaced** | +145,806 | +102,064 | Y1 direct per-group cost (sales/InfoSec 80k + 5-prop integration/pilot 125k + 24/7 SLA 72k): **MOP 277,000** |
| **Slipped-error dispute reserve** (0.5% of 28k = 140 cases @ MOP 300) | −42,000 | −42,000 | Steady-state annual 24/7 SLA / drift QA floor: **MOP 72,000/yr** |
| **Net buyer value after disputes** (per Tier-1 ticket) | **+103,806** (MOP 3.71/T1) | **+60,064** (MOP 2.15/T1) | Macau eligible TAM (~10 multi-property groups; 40% share @ MOP 120k = **MOP 480k/yr ARR**) |
| **Buyer fixed non-fee recurring cost** (HA 2× L4 56k + APIs 12k + IT/InfoSec 25k) | −93,000 | −93,000 | — |
| **Buyer surplus BEFORE any vendor fee** | **+10,806** | **−32,936** | **Buyer WTP ceiling (≤MOP 10.8k/yr) < Provider support floor (MOP 72k/yr)** |
| **Outcome @ MOP 60,000/yr fee** (reviewer's architecture-tiered ceiling) | **−49,194/yr (LOSS)** | **−92,936/yr (LOSS)** | Provider Y1 **−MOP 217,000**; Y2+ **−MOP 12,000/yr forever** |
| **Outcome @ MOP 120,000/yr fee** (Pitch 01 price) | **−109,194/yr (LOSS)** | **−152,936/yr (LOSS)** | Provider Y1 **−MOP 157,000**; Y2+ +MOP 48,000/yr (3.27 yrs just to repay Y1 deficit before R&D) |
| **Break-even residual Tier-1 volume** (100% cash @ MOP 114/hr) | **41,269 T1/yr** (@ 60k) / **57,453 T1/yr** (@ 120k) | Unattainable | **Deterministic WeChat/web card** (MOP 11.40/T1, 0% hallucination) breaks even at **7,807 T1 (Y1) / 1,667 T1 (Y2+)** |

**Technical Composition Ceiling**: Even before any Portuguese or Cantonese multilingual transfer loss, composing the only two commercially licensable qualifying $\le 35\text{B}$ models (`T1` Gemma 3 4B 96.13% $\times$ `W1` Qwen3-0.6B 98%–99%) starts at **94.2%–95.2%** (lower 95% CI product **90.6%**). Meanwhile, residual post-self-service free-text booking chats skew heavily toward multi-turn exceptions where $\le 35\text{B}$ SFT→GRPO fails (`ComplexFuncBench Booking.com` **31.1%**, `Tau-Bench Airline` **66.7%–69.5%**), and Dialpad (`L1`) shows LoRA SFT beats SFT→GRPO in **15/18** in-distribution settings.

### 5.3 Unified Cross-Candidate Proof Summary (All Three Spec §2 Workflows)

| Spec §2 Candidate Workflow | Independent Review | Decisive Technical & Economic Disproof (Under Stated Limits) | Spec §8 Decision |
|---|---|---|---|
| **1. Reservation Changes & Cancellations** (`research/macau-reservations/`) | **`REJECT`** (`owner-review-01.md`) | Verified frontline wages (MOP 85.5–114/hr) + GeForce EULA forcing HA 2× L4 (MOP 93k/yr buyer non-fee floor) + 3m verify/write + 0.5% disputes leave only **MOP 10.8k/yr** buyer surplus before vendor fee vs **MOP 72k/yr** provider SLA floor (**closed price corridor**); dominated by deterministic WeChat/web cards (~MOP 19k/yr Y2+) & native HK/Macau WeChat/WhatsApp AI platforms (**SleekFlow** MOP 9.5k–28.7k/yr, **Respond.io** MOP 7.6k/yr, **CTM AI Hub**, **CITIC SmartTiDa**); serial `T1×W1` starts at **94.2%–95.2%** (lower CI **90.6%**) before multilingual loss. | **Candidate proven not working within its stated limits** |
| **2. Supplier / OTA Invoice Reconciliation** (`research/macau-credits/`) | **`REJECT`** (`../macau-credits/owner-review-01.md`) | Targeted clerk (MOP 45k/yr) captures 55% vs hypothetical AI 62%; 25% fee over routine controls takes MOP 162k of MOP 168k gain over clerk (clerk wins below 60.56%); unfunded MOP 51k pilot gap; no local hotel unpaid-credit leakage evidence; OTA VCC reconciliation already commoditised by on-prem **RobosizeME (\$349/mo + \$699 + \$0.22/res, 14-day free trial)**. | **Candidate proven not working within its stated limits** |
| **3. Event / MICE Service Quotation Preparation** (`README.md` §2) | Ruled out before pitch | Entire Macau territory had only **1,861 MICE events in 2025** (1,288 in Q1–Q3 2026; 86.7% of meetings 10–199 pax); pure cash savings = **MOP 0** (~200h/yr salaried per venue); territory-wide frontier API token cost is **<MOP 2,400/yr** (MOP 480/yr for 2,000 RFPs); turnkey MICE AI SaaS costs **US\$149–\$375/mo (MOP 14.3k–36k/yr)** (**MicePro**, **Event Temple** with OPERA Cloud, **Tripleseat**, **hivr.ai**); 91%–99% hotel occupancy limits peak room-block lift. | **Candidate proven not working within its stated limits** |

### 5.4 Final Spec §8 Decision, Stated Limits & Validation / Disclosure Rules
- **Final Supported Decision (Spec §8)**: **`Candidate proven not working within its stated limits`** across all three evaluated Macau hospitality and MICE workflows as **standalone Macau-market custom $\le 35\text{B}$ SFT→GRPO products**. Notably, this proof does **not** rely on missing customer access, unvalidated Portuguese/Traditional Chinese accuracy, or a limited literature search: even granting **100% zero-loss multilingual transfer**, verified 2026 Macau wages, hardware licensing, competing SaaS/telecom platforms, provider delivery floors, and $\le 35\text{B}$ composition/multi-turn accuracy limits independently close the feasible price corridor.
- **Stated Limits of This Proof (Spec §8)**: This finding applies strictly to standalone Macau-market custom $\le 35\text{B}$ SFT→GRPO products for the three evaluated hospitality/MICE workflows under 2026 hardware/SaaS pricing, Macau frontline wages, Law No. 8/2005 & Law No. 13/2019 governance, and 2026 $\le 35\text{B}$ model capabilities. It does **not** prove universal infeasibility of hospitality AI in Macau, nor does it rule out:
  1. Multi-market APAC/GBA incumbents (e.g., Oracle OPERA, Shiji, SleekFlow, CTM/CITIC Telecom) amortising deterministic forms or lightweight AI connectors across hundreds of regional properties;
  2. Non-hospitality Macau workflows or cross-border GBA products with substantially larger TAM and higher per-transaction cash economics; or
  3. Future model generations that reliably execute end-to-end multi-turn booking/finance workflows at $\ge 95\%$ without heavy human verification overhead.
- **Validation & Promotional Disclosure Rule (Spec §8)**: Any future attempt to revisit a related direction must first satisfy the Spec §6/§7 validation criteria (paired 5-arm ablation including deterministic rules, prompted base, LoRA SFT, continued SFT, and SFT→GRPO on case-disjoint `zh-Hant` and `pt` splits; $\ge 95\%$ end-to-end success overall and per language; $<1\%$ wrong-action rate; positive verified buyer net cash value after HA hardware, IT/InfoSec, and dispute costs; positive standalone provider margin). Any external summary must clearly distinguish published English benchmark results (`T1`, `W1`, `SQ`) from unvalidated Macau local performance and preserve the independent simulated `REJECT` verdicts.

