# Independent Macau Hotel Group Owner Review — Sales Pitch 01

> **Review Harness Disclosure (`AGENTS.md` / `agents/business-owner.md`):** Invoked as an independent subagent (`macau-business-owner`, conversation `f20dfebbdae7b55a14448b530003f256`) with a fresh initial context (equivalent to `fork_turns="none"`). The requested model `gpt-6.3-astra` at `reasoning_effort="high"` is not exposed by this tool harness (which only accepts `inherit`, `flash_lite`, `flash`, or `pro`), so the reviewer ran on `Model: "inherit"` (highest available reasoning model in this session). The verbatim verdict and review text are preserved below without modification.

---

## 1. Simulated Buying Verdict

**VERDICT: `REJECT`**

*(Note: This is a simulated role-play verdict on this exact offer and does not prove that hospitality AI in Macau is infeasible as a direction. It does establish that this specific commercial package, pricing, architecture, and provider cost model have not earned my money.)*

---

## 2. Plain-Language Spending Decision, Price & Conditions

I will **not** spend **MOP 24,000** today on your Stage-0 audit, nor will I sign on to the **MOP 30,000** Stage-1 pilot or **MOP 120,000/year** on-premise license under these terms.

Here is why in plain business terms:
1. **You are charging me MOP 24,000 to tell me what my own Reservations Manager can count in-house.** Your Stage-0 pitch requires *my* staff to export 90 days of WeChat, WhatsApp, email, and B2B tickets across five properties, de-identify all guest PII for PDPA compliance, and hand over our rate rules and BPO/overtime payroll records—only for an external vendor I have never worked with to classify a sample in a spreadsheet and recommend that I build a deterministic WeChat/web self-service form first. I will run that queue sample internally for **MOP 0 external cash** and zero third-party PII exposure, and I will build or upgrade my WeChat interactive "Manage My Booking" card first before talking to any AI vendor.
2. **Your own ROI breaks under realistic operational friction, and your own Stage-0 stop rule contradicts itself.** In `README.md` (§3), you set the hard-stop trigger at *"projected **net** cash savings < 2× license fee"* (**MOP 240,000**), which your **own Base Case fails** (+MOP 96,550 Y1 / +MOP 133,150 Y2+). In `owner-pitch-01.md` (§2), you shift the wording to *"cash savings are below 2× our annual fee"*, yet pair it with an 18,600 Tier-1/yr volume floor that produces only **MOP 190,750 gross**—still below MOP 240,000. Sloppy contract gates on page one immediately tell me I cannot trust your delivery math.
3. **I will not commit to MOP 120,000/year when your own evidence fails to justify SFT→GRPO—and your price never drops if simpler software wins.** Even if Stage 1 proved a prompted open-weight model or LoRA SFT-only beat SFT→GRPO (as Dialpad `L1` found in 15/18 settings), your offer keeps the exact same MOP 120,000/yr license fee. Worse, your vendor P&L is so severely under-budgeted that I face real vendor-abandonment risk inside 18–24 months.

### What Would Make Me Reconsider (Price & Measurable Conditions — Future Work Only)
I am **not** asking for model downloads, training, or benchmark reproduction at this literature-research stage. To earn a serious meeting later, you would need to come back with a revised commercial proposal meeting **all** of these conditions:
- **Zero paid Stage-0 audit fee** (either provide a buyer-run self-diagnostic template, or charge MOP 0 for scoping once my internal team has already deployed a deterministic WeChat/web self-service form and measured the true residual queue).
- **Verified residual demand & cash-cost basis**: Residual clean Tier-1 volume post-self-service must clear break-even at **actual frontline reservations clerk / Zhuhai-GBA BPO hourly billing rates** (not all-grades Macau hotel average wages), accounting for **realistic ≥3.0-minute agent verification + manual PMS write execution**, **0 minutes of speculative Tier-2 triage savings**, **explicit slipped-error guest dispute costs**, and **realistic buyer IT/InfoSec/QA hours and HA enterprise hardware**.
- **Architecture-tiered pricing**: If Stage-1 ablation shows deterministic routing + prompted base or SFT-only matches/beats SFT→GRPO, the recurring annual support/license fee must drop materially (e.g., **≤MOP 48,000–60,000/yr** for software maintenance/connector support rather than MOP 120,000/yr for custom RL model hosting).
- **Credible vendor backing & regional competitive parity**: A market-realistic provider delivery budget (or partnership with an established regional PMS/WeCom SI) and an equal-terms comparison against **regional WeCom/Shiji/GBA hospitality bot vendors**, not just European SaaS that lacks WeChat.

---

## 3. Strongest Relevant Alternatives & Decisive Calculations

### Strongest Alternatives (Assessed on Equal Terms)
1. **Strongest alternative to Stage 0 — Existing Employee (Internal Reservations Ops Manager + Analyst)**:
   - *Verified / plausible comparison*: My own team already has lawful access to our WeChat/WeCom, WhatsApp, and email logs under Macau PDPA Law No. 8/2005 without scrubbing/exporting free-text guest threads to a third party. Sampling and tagging 500–1,000 historical threads across 5 properties takes roughly 25–35 internal hours (~MOP 5,000–7,000 opportunity cost, **MOP 0 incremental cash**) vs. Seller's **MOP 24,000 cash + 18+ buyer hours** (MOP 27,600+ stated, realistically higher once PII scrubbing is counted).
   - *Limit*: Internal ops staff may lack a formal WeChat UX blueprint—an **unresolved** gap that an existing WeChat Mini Program developer can quote directly.
2. **Strongest alternative to Stages 1–2 — Deterministic WeChat/WeCom Interactive Deflection Card + Web "Manage My Booking" Form (Built First, Zero LLM)**:
   - *Why it dominates on clean Tier-1 requests*: Your own architecture requires building the exact same **read-only OPERA OHIP adapter + Macau 10% service charge / 5% Tourism Tax / AMCM FX deterministic engine**. Instead of layering two fine-tuned LLMs, a GPU server, and a 2-minute human approval console on top of free-text chats, an automated WeChat/WhatsApp bilingual interactive card immediately replies with a structured button (*"Check/Modify Booking — enter Confirmation # & Surname"*) and a button (*"Waiver / VIP / OTA / Agent"*).
   - *Equal-terms limit (UNRESOLVED)*: We have **zero measured Macau hotel data** on what percentage of WeChat/WhatsApp/B2B messaging guests will click a structured interactive card vs. insist on free-text chat (especially B2B travel-agency email threads or high-touch older guests). Do not assume 100% deflection—but equally, you cannot assume 28,000 clean Tier-1 unstructured tickets survive *after* such a card is deployed.
3. **Other Alternatives Audited**:
   - **Hiring 1 Extra Reservations FTE / Existing BPO**: Seller compares MOP 154k/yr against **MOP 359,921/yr** (resident all-hotel average) or **MOP 287,006/yr** (overall all-hotel average). This is an **apples-to-oranges comparison**: (a) a human agent also executes actual PMS writes, handles phone calls, Tier-2 waivers, VIP/casino comps, and upsells, with zero InfoSec/GPU overhead; (b) DSEC's MOP 20,980–26,310/mo figures are **all-grade industry averages** (including managers, finance, IT, and executives), NOT verified frontline reservations-clerk wages or cancellable Zhuhai/GBA BPO hourly rates (**missing evidence / UNRESOLVED**).
   - **Internal IT Prompted On-Prem Model or SFT-Only (`Qwen3-4B`/`14B`)**: Your own `README.md` sensitivity row shows **85% Tier-1 accuracy** still yields +MOP 58,050 Y1 / +MOP 94,650 Y2+ under your math, and Dialpad (`L1`) shows LoRA SFT beats SFT→GRPO in 15/18 settings. While untuned ≤14B models sit below 95% on published benchmarks, an internal IT build using constrained JSON decoding + SFT-only avoids GRPO complexity and perpetual MOP 120k/yr fees (exact internal build/maintenance cost is **UNRESOLVED**).
   - **HiJiffy / RobosizeME vs. Omitted Regional Vendors**: Your sourced critique of HiJiffy (MOP 172k/yr, EU cloud PDPA friction, no native WeChat) and RobosizeME (MOP 176k–196k Y1, RPA without NL parsing) is fair. **Critical omission**: You never compared your offer against **regional Mainland/HK/GBA WeCom & hospitality desk vendors** (e.g., Shiji ecosystem, Tencent WeCom/Qidian bots, local SI WeChat tools) that natively handle WeChat + Cantonese/Mandarin (**UNRESOLVED competitive gap**).
   - **Trusted Friend / Accountant**: Correctly dismissed—accountants do not run reservations ops, and a trusted friend cannot satisfy Law No. 13/2019 critical-infrastructure security or 24/7 SLAs.

---

### Decisive Calculations

#### Calculation 1 — Deterministic Self-Service Form vs. Seller's Dual-Model AI (Same MOP 150/hr Rate)
Using the seller's own cost estimate for an upgraded WeChat/web self-service form (MOP 60k–80k once; MOP 70k midpoint + MOP 15k/yr maintenance + MOP 4k/yr OHIP API = **MOP 89,000 Y1 / MOP 19,000 Y2+**) vs. Seller's AI (MOP 190,600 Y1 / MOP 154,000 Y2+):
- **Deterministic Form** eliminates the full **6.0 min/ticket** (no agent review) = **MOP 15.00/ticket** at 100% cash realization:
  - **Year-1 break-even**: $\text{MOP } 89,000 \div 15.00 = \mathbf{5,933\text{ Tier-1 tickets/yr}}$
  - **Year-2+ break-even**: $\text{MOP } 19,000 \div 15.00 = \mathbf{1,267\text{ Tier-1 tickets/yr}}$ (0% hallucination, zero GPU, zero drift audit).
- **Seller's AI Assistant** (on Tier-1 alone, excluding speculative T2 triage savings, at Seller's optimistic 95% acc & 2.0-min verify): net time saved = $0.95(4.0) - 0.05(1.5) = 3.725\text{ min/ticket} = \mathbf{\text{MOP } 9.31/\text{ticket}}$:
  - **Year-1 break-even (100% cash)**: $\text{MOP } 190,600 \div 9.3125 = \mathbf{20,467\text{ residual Tier-1 tickets/yr}}$ (**29,239/yr** at 70% cash realization).
  - **Year-2+ recurring cost** is **MOP 154,000/yr** — **8.1× higher** than maintaining the deterministic form (~MOP 19,000/yr).

#### Calculation 2 — Operational Stress-Test of Seller's Base Case (28,000 T1 + 12,000 T2)
Start from Seller's Base Case (**+MOP 96,550 Y1 / +MOP 133,150 Y2+** on MOP 287,150 gross cash) and apply four realistic operational corrections (labelled buyer stress-test assumptions, since local measurements do not exist):
1. **3.0-minute agent verification + read-only write overhead** (already a row in Seller's table: because the AI does zero PMS writes, agents must still verify source threads/OPERA and manually commit accepted changes): T1 saved = $28,000 \times [0.95(3.0) - 0.05(1.5)] / 60 = \mathbf{1,295.0\text{ hrs/yr}}$.
2. **Remove speculative 1.0-min Tier-2 triage saving** (an escalated agent still reads the full message and opens OPERA; retain Seller's −2.0 min penalty on 4% = 480 false-positive misroutes = **−16.0 hrs/yr**): Net saved = $\mathbf{1,279.0\text{ hrs/yr}}$.
3. **70% cash realization** (Seller's own conservative realization factor for multi-shift friction—or equivalently 100% realization at a realistic **MOP 105/hr** frontline clerk / BPO rate instead of the MOP 150/hr all-hotel average): Gross cash value = $1,279.0 \times 150 \times 0.70 = \mathbf{\text{MOP } 134,295/\text{yr}}$.
4. **Slipped-error guest dispute cost (MOP 0 in Seller's model)**: Assume just **0.5% of Tier-1 tickets** (140 incidents/yr—half of Seller's own `<1%` wrong-booking acceptance ceiling) slip past busy staff and require supervisor recovery or goodwill rate adjustment at MOP 300/incident (a fraction of a MOP 1,348–1,506 Macau room night) = **−MOP 42,000/yr**.

**Stress-Tested Buyer Net (even BEFORE fixing Seller's understated IT/QA/HA-server costs)**:
- **Year 1**: $\text{MOP } 134,295 - \text{MOP } 42,000 - \text{MOP } 190,600 = \mathbf{-\text{MOP } 98,305\text{ (LOSS)}}$
- **Year 2+**: $\text{MOP } 134,295 - \text{MOP } 42,000 - \text{MOP } 154,000 = \mathbf{-\text{MOP } 61,705/\text{yr (PERMANENT LOSS)}}$

#### Calculation 3 — Arithmetic & Internal Contradiction Audit
- **Broken Stop Rule**: `README.md` line 52 stops if *"projected net cash savings < 2× license fee"* (MOP 240,000). Seller's own Base Case net is MOP 96,550 Y1 / MOP 133,150 Y2+ → **automatic STOP**. Even under `owner-pitch-01.md`'s softer gross wording, Seller's 18,600 Tier-1 threshold generates only $18,600 \times 10.255 = \text{MOP } 190,750$ gross (< MOP 240,000).
- **Provider Payback Math Error**: `README.md` line 119 states that 1 retained group *"reaches cumulative profit (+MOP 40,000) by Month 19."* False: Y1 contribution (+74k) minus Core R&D (130k) leaves −56k; at Y2 contribution of +96k/yr (+8k/mo), Month 19 ($12 + 7$) reaches **MOP 0 break-even**, not +MOP 40,000 (+MOP 40,000 is reached at **Month 24**: $74k + 96k - 130k = +40k$). Minor inconsistency also in `README.md` line 116 ("160h @ 250 incl. 2k GPU" = MOP 40,000, when $160 \times 250$ is already 40,000).

---

## 4. Three Most Important Objections & Required Evidence / Concrete Changes

### Objection 1: Implausible Residual Volume (Selection Bias), Inflated Wage/Time Savings, and Severely Understated Buyer Risk & TCO
- **The flaw**:
  1. *Selection-bias contradiction*: You assume 40,000 residual unstructured tickets/yr **after** OTA sync and self-service forms, AND assume **70% (28,000)** are clean, single-room, direct, modifiable Tier-1 lookups. In actual Macau resorts (where casino comps, VIP hosts, OTA channel-locked bookings, and group blocks represent a massive share of the 90%–99% occupancy, all immediately escalated by your own schema), clean direct modifications are the exact requests deflected by WeChat/web self-service buttons. Residual free-text chats are overwhelmingly messy Tier-2 exceptions.
  2. *Unfunded error & write-execution friction*: Because your tool is strictly read-only, staff still swivel-chair across WeCom/WhatsApp, a new Approval Console, and OPERA to verify threads and manually commit changes—making 2.0-minute total handling unsubstantiated—while **MOP 0** is budgeted for slipped errors, honoured bad quotes, or guest disputes.
  3. *Unrealistic buyer IT/InfoSec/QA cap & hardware*: Capping 5-property buyer onboarding at **63 hours @ MOP 200/hr** (MOP 12,600) under Macau Cybersecurity Law No. 13/2019 is not credible. Double-reviewing your own required **300+ bilingual test cases** at 5 min/case × 2 senior QA reviewers already consumes **~50 hours alone**, before PII scrubbing 90 days of raw chats, Law 13/2019 InfoSec audits, OHIP/WeCom/WhatsApp wiring (unpriced in Buyer TCO!), staff training, or provisioning enterprise HA hardware (a regulated Macau resort will not run a 5-property desk on a single MOP 50k consumer RTX 4090 box with zero failover and GeForce data-center EULA violations).
- **What would address it**:
  - Remove the contradictory Stage-0 stop rule and fix the Buyer P&L to: (a) source actual Macau frontline reservations-clerk wages and/or GBA BPO billing rates instead of all-grades hotel averages; (b) explicitly model manual PMS write-execution time, zero T2 triage savings, and a non-zero slipped-error dispute cost reserve; (c) price enterprise server HA/support, WeCom/WhatsApp/ticketing integration, and realistic buyer InfoSec/QA hours (e.g., 150–250 hrs at actual IT/management rates); and (d) treat deployment of the deterministic WeChat/web self-service form as a **completed prerequisite** before any AI pilot scoping.

### Objection 2: The Composed Two-Model Architecture Fails Serial Accuracy Math, Lacks Multilingual/Domain Evidence, and Overcharges Even If Simpler Methods Win
- **The flaw**:
  1. *Serial compound error starts below 95% before transfer*: Even if your two English benchmarks transferred with **zero degradation**, multiplying `T1`'s 96.13% gate accuracy × `W1`'s 98% SFT (or 99% SFT+GRPO) extractor gives **94.2%–95.2%** (and multiplying their 95% CI lower bounds gives **90.6%**). Stretching `T1`'s binary `bool` classifier into a 3-decision × 5-language × 10-reason-code hospitality router, and relying on `W1`'s 0.6B model (which was trained on 1 English template, collapsed from 88%→16% on BFCL, and mis-copied `21.59` as `1.59`) to extract confirmation numbers, dates, and surnames from noisy colloquial Cantonese/Portuguese/code-switched WeChat threads is commercially reckless.
  2. *Pricing decoupled from technical value*: Your own Dialpad (`L1`) evidence shows LoRA SFT beats SFT→GRPO in 15/18 settings, `W1` already hit 98% with SFT alone, and your own sensitivity table shows 85% accuracy still supposedly makes money—yet your contract charges **MOP 120,000/yr** even if SFT→GRPO loses the Stage-1 ablation to a prompted model or LoRA SFT.
- **What would address it**:
  - Replace the brittle two-model (`Gemma 3 4B` + `Qwen3-0.6B`) narrative with an honest single-model or encoder-classifier + structured-extractor comparison plan (explicitly acknowledging where literature evidence does vs. does not yet meet ≥95%, rather than pretending `W1` validates multilingual reservation extraction).
  - Introduce **tiered commercial pricing** tied directly to the Stage-1 ablation winner (so I pay software-support pricing, not custom-RL license pricing, if deterministic rules, prompted base, or LoRA SFT wins), and include an explicit **SLA penalty / fee-rebate clause** if live quarterly drift drops below the 95% or <1% wrong-booking gate.

### Objection 3: Under-Budgeted Provider Ledger, Tiny Macau TAM, Missing Regional Competitors, and High Vendor-Abandonment Risk
- **The flaw**:
  1. *Unrealistic seller delivery costs*: Your Core R&D and pilot budgets rely on **MOP 250/hr** (~US\$31/hr) fully burdened for senior ML + Oracle OPERA OHIP + Law 13/2019 InfoSec engineers; **MOP 150/hr and 10.0 minutes total per case** to native-author, construct PMS ground truth, and independently double-review **1,800 Cantonese/Portuguese/Mandarin/English cases**; **MOP 12,000** total enterprise sales cost to clear a Macau gaming concessionaire's 6–12 month RFP/legal/InfoSec cycle; and **MOP 24,000** (~96 hrs + MOP 2k GPU) to integrate 5 properties' PMS + 3 messaging channels + run a 5-arm × 3-seed ablation across 3 models + support a 90-day pilot. That budget will blow up by 3–5× in real delivery.
  2. *Unsustainable ARR ceiling*: Macau has only ~10–12 eligible multi-property hotel groups (and the 6 gaming concessionaires have large internal IT teams). Even winning 40% of Macau (4 groups × MOP 120k/yr = **MOP 480k/yr / US\$60k/yr**) cannot fund even a 2-person 24/7 enterprise support, drift-monitoring, and security-patching team. As a buyer, I would be wiring a critical guest channel into an undercapitalized micro-vendor likely to abandon the product.
  3. *Missing regional competition*: Benchmarking only against EU/US SaaS (HiJiffy/Duve/Osvi) while ignoring WeCom/Shiji/GBA hospitality desk providers leaves a glaring blind spot.
- **What would address it**:
  - Re-estimate the provider ledger at realistic Macau/HK senior engineering, native Portuguese/Cantonese specialist annotation, enterprise sales/InfoSec compliance, and 5-property integration costs—and verify whether the product is still financially viable at a buyer-acceptable price.
  - Either present a credible **regional multi-market (Macau + HK + GBA) distribution plan / capitalization** or structure delivery as a **software module through an established PMS/WeCom SI** (eliminating single-vendor abandonment risk), alongside a documented equal-terms comparison against regional WeCom/Shiji/GBA hospitality desk alternatives.

---

## 5. Direct Audit of the ≤35B SFT→GRPO Technical Literature

You did a disciplined, honest literature search and correctly resisted hiding counterevidence. However, here is what your cited literature **actually earns** vs. where your pitch overreaches:

### What Is Verified in the Literature
- **≤35B parameter ceiling & precision discipline**: Properly respected. Qualifying models are dense ≤4.3B (`Gemma 3 4B` at 4.3B, `Qwen3-0.6B` at 0.61B, `Tiny Aya Global` at 3.35B); MoE total-parameter accounting (`Qwen3-30B-A3B` = 30.5B total / 3.3B active) is accurate; evaluated precision (`BF16` for `T1`/`W1`; unreported for `SQ`) is tied strictly to published scores, with FP8/INT8/4-bit properly marked as unevaluated future optimizations.
- **Exact `<95% → ≥95%` check and real GRPO contribution**:
  1. **`T1` (Troiani et al., Oct 2026, Cisco, SLM-Agents Workshop, `arXiv:2610.03213`) — ONLY solid peer-reviewed qualifying evidence**: Dense `Gemma 3 4B` (BF16, commercial Gemma Terms of Use), $N=9,736$ server-disjoint English MCP pairs: **87.48% Base → 91.58% GEPA → 93.78% LoRA SFT → 96.13% SFT+Dr. GRPO** (95% BCa CI $[95.73\%, 96.50\%]$). Genuine **+2.35 pp** statistically significant GRPO crossing of 95%. **Hard limit**: Binary classification (`appropriate: true/false`) only—no argument extraction, no tool execution, and still 5.42% FPR / 2.94% FNR on clean English.
  2. **`W1` (Wang, Aug 2026, non-peer-reviewed GitHub report) — Technically qualifies on paper, commercially weak**: Dense `Qwen3-0.6B` (BF16, Apache 2.0), $N=100$ English 2-step toy shopping tasks (1 template, 48 unique strings, 8 items): **0/100 Base → 98/100 SFT → 99/100 SFT+GRPO** (95% Wilson CI $[94.6\%, 99.8\%]$). **Hard limits**: SFT already hit 98% (**GRPO lift is +1/100, statistically inconclusive**); 0% base largely reflects custom `<tool_call>` tags; external BFCL Simple Python collapsed **88% → 12% → 16%**; `eval-0031` mis-copied `21.59` as `1.59`.
  3. **`SQ` (Sivaram, Nov 2026, non-peer-reviewed HF blog) — Disqualified for commercial weights**: `Tiny Aya Global 3.35B` (**CC-BY-NC 4.0**, serving dtype unreported), $N=111$ SQLite tasks: **18.0% → 97.3% SFT → 99.1% GRPO** unwrapped (+1.8 pp), **99.1% SFT → 99.1% GRPO** wrapped (**+0.0 pp**, 90% zero-variance steps), BFCL collapsed `0.92 → 0.24–0.45`.
- **Counterevidence proves the hard ceiling of ≤35B models**: Realistic multi-turn hospitality/travel booking agents fail far below 95% (`ComplexFuncBench Booking.com` Qwen3-8B: **31.1%** SFT+GRPO; `Tau-Bench Airline`: **66.7%** on 4B / **69.5%** on 30B-A3B). Enterprise multi-API tool calling also plateaus below 95% (`ToolRLA` 14B: **88%** SFT+GRPO / 91% +DPO; `T-Tech` 32B FP8 RU: **66.73%** BFCL / 79% in-house). Dialpad (`L1`) shows LoRA SFT beats SFT→GRPO in **15/18 in-distribution** settings, and `S1` shows RL safety tuning misses **74%** of unseen blocked escalations—which legitimately justifies your strict read-only + deterministic pricing + human approval guardrails.

### Unresolved Gaps & Transfer Limits (Explicitly Labelled `UNRESOLVED`)
1. **Multilingual transfer (`UNRESOLVED`)**: Zero published evidence for Traditional Chinese (`zh-Hant-MO`), colloquial Cantonese, code-switched chats, or Portuguese (`pt-MO`/`pt-PT`) tool calling crossing 95% at ≤35B (and `T-Tech` warns machine-translating English FC datasets breaks parameter/enum execution).
2. **Two-stage pipeline composition (`UNRESOLVED`)**: Composing `Gemma 3 4B` (`T1`) + `Qwen3-0.6B` (`W1`) + live OPERA OHIP has never been tested; serial error math already sits at the 94%–95% cliff before any language or domain transfer loss.
3. **True Macau demand, self-service deflection & frontline wage baseline (`UNRESOLVED`)**: Residual clean Tier-1 volume after a deterministic WeChat/web card, actual frontline reservations-clerk / GBA BPO cash hourly cost, and competitive pricing from regional WeCom/Shiji/GBA vendors remain unmeasured.

**Bottom Line**: The literature proves that a ≤4B BF16 model with SFT→GRPO can exceed 95% on a **narrow English binary gate** (`T1`), while **failing to establish** that SFT→GRPO is superior to LoRA SFT for structured extraction (`W1`, `L1`) or that a composed 4B+0.6B stack will hold ≥95% on noisy multilingual Macau hotel chats. Combined with fragile buyer unit economics, understated IT/QA/dispute costs, a contradictory Stage-0 stop gate, and an under-budgeted vendor ledger, this exact offer is a clear **`REJECT`**.
