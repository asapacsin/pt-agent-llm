# Recovering missed supplier credits for Macau resorts

**Current status — The [independent business owner review](owner-review-01.md) rejects the offer.** The earlier success recommendation is withdrawn. The [seller response](owner-response-01.md) records the unresolved issues. The owner brief and workbook below are historical scenarios. The technical evidence is evaluated against the [literature-only specification](../../docs/specs/macau-sft-grpo-product-requirements.md). Offer a controller a review of paid invoices for goods returned or short-delivered where the vendor agreed to credit the difference. Charge a share of extra money actually returned. Start with the finance team of a multi-property resort group using one shared accounts-payable system.

[Owner brief](Macau-credit-recovery.pdf) · [Editable MOP model](Macau-credit-model.xlsx) · [Evidence and limitations](research-packet.md) · [Product and Linux plan](implementation.md)

The qualifying result is a public technical report. On the same 100 English shopping tasks, Qwen3-0.6B went from **0 correct totals to 98 after SFT and 99 after GRPO** with executable tools. The evaluation used a BF16 base. This supports testing a tightly specified lookup and calculation. It leaves open whether GRPO adds value, whether the model can read supplier messages in Macau and whether a buyer would pay. No models were downloaded, trained or evaluated for this recommendation.

## What the customer gets

> Give us a closed period of paid bills, receiving exceptions, supplier acknowledgements and later credits. We'll return a list of unmatched commitments, each linked to its source documents, and reconcile what actually comes back. Your controller approves every contact. Our proposed fee is 25% of incremental verified recovery.

An accounts-payable clerk sees “Six cases short, credit agreed on invoice F-182, line 7.” The system links a signed receiving note and supplier acknowledgement to a paid line at MOP 320 per case. Six cases × 320 = 1,920. Two cases already credited = 640. **The review draft is MOP 1,280.** An agreed replacement, duplicate refund, unverified acknowledgement or expired claim changes the outcome. A draft earns no fee. Example invented for illustration.

Start with a CSV export and a designated mailbox folder. A controller receives one evidence file per claim and a settlement report. No automatic debits, supplier communications or ledger changes. No sale based on staff cuts or projected new bookings.

## Why this market and this workflow

* [DSEC hotel expenditure](https://github.com/ronlam1981/macau-data-map-site/blob/14bbdfd85d4ad58ecb0006b1c95b5b8f6dc69652/data/series/75a5213f-caa4-4169-bc7f-0d17ec64c3b9_5167.json), via a community mirror, shows 2025 goods purchases **plus commissions** of 4,599,764 thousand MOP. This establishes scale only. There is no supported leakage percentage.
* The [IAM wholesale market checks](https://github.com/ronlam1981/macau-data-map-site/blob/14bbdfd85d4ad58ecb0006b1c95b5b8f6dc69652/data/previews/87021240-e9e6-4d12-ad29-7da3f4297886.json) in the same mirror found 1 of 109 vegetable batches over 5% underweight in June 2026, 0 of 113 in July and 1 of 126 in August. **Only two of 348** were short by that measure. Another 196 exceeded weight by over 5%. These are wholesale spot checks. They establish a local quantity mismatch, with no evidence of corresponding unpaid hotel claims. Never apply this rate to hotel spend. A product confined to underweight vegetables has a weak case.
* A [secondary extraction of SJM Holdings' 2025 disclosure](https://github.com/hughie2026/macau-hotel-dashboard/blob/10a19e63cb8dd942c8f6fc39dd2fc8c720ecfd9d/data_raw/macau_six_gaming_operators_esg_2021_2025.csv) lists 2,172 group suppliers, 1,582 in Macao. This suggests a large supplier network. The original filing was inaccessible for cross-checking. SJM is an example of scale only. No relationship, missed credits or purchase interest is implied.
* [Odoo's received-quantity and three-way controls](https://github.com/odoo/documentation/blob/9b847d9baefa8cc59174cbc27af8e23d9b01ffb1/content/applications/inventory_and_mrp/purchase/manage_deals/control_bills.rst), [bill and refund OCR](https://github.com/odoo/documentation/blob/9b847d9baefa8cc59174cbc27af8e23d9b01ffb1/content/applications/finance/accounting/vendor_bills/invoice_digitization.rst) and [vendor credit entry](https://github.com/odoo/documentation/blob/9b847d9baefa8cc59174cbc27af8e23d9b01ffb1/content/applications/finance/accounting/customer_invoices/credit_notes.rst) document existing solutions. Sell only where informal promises or returns after payment escape them. [Box Audit](https://github.com/BOX-AUDIT/BOX-AUDIT.github.io/blob/17fa28631d546616693fe2b9316d4c5b249acc6f/README.md) advertises review of returns never credited and payment upon recovery. This provides precedent for the offer, without independent evidence of its revenue, price or results.

The commercial hypothesis is that the finance team misses some commitments buried in mixed-language documents and can collect them with timely evidence. None of those sources measures that backlog at a Macau customer. **First sell a ledger review. Do not fund training on sector spend alone.**

## Three workflows considered on equal terms

The examples below are proposed Macau applications of documented workflows. No customer system access or installed vendor is assumed. Quotes and costs are illustrative MOP for a year. All options require permissioned exports and a staff decision.

| Criterion | Paid supplier shortages and returns | Booking change or cancellation | Event service quotation |
|---|---|---|---|
| Buyer, user and request | Group controller, payables analyst. What is still owed on this paid line? | Hotel rooms director, reservations agent. What fee applies to moving these dates? | Convention venue sales head, coordinator. Quote rooms and catering for this group. |
| Local scale and current process | Hotel spending and IAM checks above. Match receipt to bill, then enter later refunds. | [14,559,784 guest registrations in 2025](https://github.com/ronlam1981/macau-data-map-site/blob/14bbdfd85d4ad58ecb0006b1c95b5b8f6dc69652/data/series/00eae9c4-a51d-4fa2-bd36-7e2db18374a8_4384.json), sum of monthly data. Agent looks up booking, checks policy and confirms. | [1,860 events in 2025](https://github.com/ronlam1981/macau-data-map-site/blob/14bbdfd85d4ad58ecb0006b1c95b5b8f6dc69652/data/series/e500021d-190e-4f1a-95c1-a6efeec60245_4448.json), sum of quarters. Coordinator selects packages and edits a template. |
| Inputs, access and integration | Read paid PO lines, receipts, return notes, credit ledger and selected email. Single standard export mapping 5k. | [OPERA reporting GraphQL](https://github.com/oracle/hospitality-api-docs/blob/5ecefbfd1bb4765fc8248b1626b626492607a0a8/graphql/data-apis/BookingsReservation.graphql) exposes dates and reservation details. Separate live inventory and policy rights required. Read only, 15k. | [Odoo quotation templates](https://github.com/odoo/documentation/blob/9b847d9baefa8cc59174cbc27af8e23d9b01ffb1/content/applications/sales/sales/sales_quotations/quote_template.rst) cover lines and options. Read price export and approved calendar, 5k. |
| Learned choice and software | Interpret proof, select line and unit. Software prices, checks credits and protects approvals. | Resolve intent, ID and dates. Software applies inventory, refund policy and fees. | Map prose to items and headcount. Software checks capacity, sums and adds charges. |
| Inexpensive alternative | Statement reconciliation, OCR, PO rules and targeted human review. | Booking form with policy calculator and staff approval. | Reusable package templates plus price list. |
| Proposed offer and decision | Evidence drafts, 25% of additional collections. Both parties can gain with a sufficiently valuable backlog. | Approval draft, 36k annual fee. Even optimistic paid-time reduction below gives a buyer loss. | Draft quote, 24k annual fee. Too little paid time displaced at the assumed volume. |

For the two time-saving offers assume a genuinely cancellable external invoice at 150/hour. Fixed staff minutes alone save zero. Even with this favourable assumption, booking support at 6,000 × 6 minutes costs 90k today. Removing 2 paid minutes saves 30k before 5k setup, 6k review/corrections and a 36k fee, leaving **−17k** to the buyer. Quoting at 600 × 30 minutes costs 45k. Removing 10 paid minutes saves 15k before 3k setup, 3k review/corrections and a 24k fee, leaving **−15k**. At unchanged quality these prices require more than 9,400 and 1,200 requests respectively if other costs stay fixed. These are scenarios, independent of aggregate visitor and event counts.

| Supplier costs in thousands of MOP | Setup and build | Integration | Data | Training | Hosting | Monitoring | Support and maintenance | QA | Sales and admin | Total | Margin at proposed fee |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bookings | 18 | 15 | 8 | 2 | 3 | 2 | 4 | 4 | 4 | 60 | −24 |
| Quotes | 15 | 5 | 6 | 2 | 2 | 2 | 3 | 3 | 4 | 42 | −18 |
| Supplier credits, example below | 25 | 5 | 10 | 2 | 1 | 2 | 2 | 6 | 4 | 57 + 3 reserve | +15 |

## Economics of one recovery engagement

**All figures below are assumptions for a 12-month portfolio, in MOP.** The first example assumes existing labelled data. The [first-customer calculation](#the-first-customer-pays-for-a-different-cost-base) adds that expense and corresponds to the owner brief. First check the records. Assume 6,000 message threads after cheap filtering, of which 600 have a valid residual of 2,000 on average. Face value is 1,200,000. It is the same opportunity set for every option. Staff must verify exposure independently, including cases a model misses. The example treats these 600 as the potential population, with no list of their identities supplied to the model.

The common baseline includes 200 hours of routine matching and follow-up at 150/hour, or 30,000. It continues under every option. Recovery percentages are shares of eligible **value** eventually realised after reversals. They have no mathematical link to published accuracy.

| Alternative | Collected | Above baseline | Extra operating cost | Fee | Buyer net above baseline |
|---|---:|---:|---:|---:|---:|
| Routine team plus rules at 35% | 420,000 | 0 | 0 | 0 | 0 |
| Extra clerk at 55%, screening 6,000 threads for 5 min + reviewing 600 for 10 min | 660,000 | 240,000 | 90,000 | 0 | 150,000 |
| Targeted clerk at 55%, if rules isolate 600 cases at 30 min each | 660,000 | 240,000 | 45,000 | 0 | 195,000 |
| Assisted at 60% | 720,000 | 300,000 | 25,000 | 75,000 | **200,000** |

The **advantage over the cheaper human option is only 5,000**. At a 60% human recovery rate the targeted clerk nets 255,000 and wins by 55,000. This is the first question to test. Human review costs include use of staff time at the assumed loaded rate even for salaried workers. No freed time or payroll saving is credited.

* Buyer costs include 600 review slots × 10 minutes at 150/hour = 15,000, plus 6,000 onboarding and 4,000 corrections. Count rejected suggestions and unproductive work. If false positives expand the queue, increase the review slots. The fee is 25% of positive incremental value over normal controls **including the rules**. Negative differences remain losses to the buyer. The extra dedicated clerk is a separate purchasing alternative.
* Provider costs include 100 hours of build, 20 of mapping and 40 of bilingual preparation at 250/hour, 40 hours of QA at 150/hour, plus the cash allowances in the table. **60,000** is a lean budget for one existing export format, shared compute, short batch jobs, no continuous GPU and no live integration. At 75,000 revenue the provider keeps 15,000 before tax, a 20% margin. Another 60 engineering hours at 250 erase it. Obtain quotes for data rights, labelling, security and infrastructure before sale. Exceeding budget or charging the client extra requires a new calculation.
* The 1,000 hosting allowance is 1.67 per reviewed slot. Fully loaded provider cost is 100 per slot. At an illustrative 360 successful recoveries it would be 166.67 per recovery, or 236.11 including buyer costs and excluding the fee transfer. **Count settlements separately** because a 60% recovery by value does not imply 360 cases.

| Assisted uplift over rules | Additional recovery | Fee | Buyer net | Provider margin | Buyer vs targeted clerk |
|---|---:|---:|---:|---:|---:|
| 0 points | 0 | 0 | −25,000 | −60,000 | −220,000 |
| 10 points | 120,000 | 30,000 | 65,000 | −30,000 | −130,000 |
| 20 points | 240,000 | 60,000 | 155,000 | 0 | −40,000 |
| 25 points | 300,000 | 75,000 | 200,000 | 15,000 | 5,000 |
| 30 points | 360,000 | 90,000 | 245,000 | 30,000 | 50,000 |

At fixed costs the buyer needs more than 25,000 ÷ 0.75 = 33,333.33 additional recovery to beat routine controls. The provider needs more than 60,000 ÷ 0.25 = 240,000. To beat the targeted clerk as well requires more than (195,000 + 25,000) ÷ 0.75 = **293,333.33** extra, or **24.44 percentage points** on this portfolio. With 25 points of lift, provider break-even alone requires 960,000 face value, or 480 cases of 2,000. A smaller book may be unsuitable. The first-customer budget below adds independent bilingual labelling. Even perfect recovery cannot cover the provider if residual value after normal collections is at most 240,000.

## First customer test and decision

1. **Before development**, obtain written read-only access from a group controller to one mature 12-month cohort, with identifiers masked. Reconcile supplier statements to invoices, receipts, posted credits, replacements and existing open cases. Have staff manually audit a stratified random sample of threads including unmatched ones. Estimate collectible exposure with uncertainty by property, supplier and age. Exclude known claims and expired rights. If the maximum residual cannot pay for delivery, stop for this account. If a cheap rule identifies the eligible queue, price the clerk first.
2. **During a proposed 90-day pilot**, keep ordinary recovery work running. Preassign comparable supplier groups to routine plus rules, extra targeted staff, or assistant plus approval. Use the least costly feasible staffed alternative. Block by property, category, age and value before assignment. Avoid suppliers spanning arms. Start shadow-only and require security and accuracy clearance before any staff-approved outreach. Do not defer time-sensitive claims. Log failures, repeat requests, handoffs, false matches, disputes and labour. Charge neither for shadow drafts nor for the full hypothetical portfolio.
3. **Settlement** occurs on actual paid refunds or applied credit notes. At equal maturity, compute each arm's net settled value divided by independently verified eligible face allocated to it. Apply the difference vs routine plus rules to the actual assisted exposure only. Subtract reversals, exclude earlier collections that would occur anyway, and reconcile again at 180 days or the agreed longer maturation window. Cap payment at verified additional line-level receipts, credit reversals back to buyer. A controller signs the statement. Account for screening, labelling, monitoring and pilot-only costs at actuals in both ledgers.
4. **Scale only** after local validation, a paid customer acceptance, positive provider margin, and buyer net exceeding both rules and the best staffed option using a conservative supplier-cluster interval. If assignment is too small to discriminate a 5,000 advantage, extend observation or decline the contract. A foreign technical score cannot settle that purchasing decision.

See the [future product, training and deployment design](implementation.md) for the technical decision criteria. The commercial case is a conditional offer that can be rejected from customer records before building.

### The first customer pays for a different cost base

The lean 60,000 budget assumes a usable, rights-cleared labelled set already exists. For the first deployment assume **another 45,000** to create one. Two qualified reviewers spend five minutes each on 1,800 cases at 150/hour, or 300 hours total. The original 40 hours of data work cover preparation, adjudication and templates. This raises delivery cost to **105,000**. Longer annotation or licensing raises it further. The 1.2 million example now loses the provider **30,000**.

At 25 points of uplift and a 25% fee, first-deployment provider break-even requires 420,000 additional collection, or 1.68 million in eligible face value. Also compare the targeted clerk. A larger illustrative portfolio of the same 600 cases averaging **4,000** with a **62%** assisted collection rate vs 35% routine and 55% targeted yields 648,000 incremental, 162,000 fee, **461,000 buyer net**, **435,000 targeted clerk net**, **57,000 provider margin**. This is a hurdle example. There is no evidence a local buyer has that portfolio. At a 60% assisted rate the clerk wins by 10,000 on that same larger book. Volume alone cannot justify buying the system.

For that larger account, the buyer must receive more than (435,000 + 25,000) ÷ 0.75 = **613,333.33** incremental. Add 840,000 routine collections and divide by 2.4 million. The required assisted rate is about **60.56%**. The apparent 26,000 advantage at 62% disappears if nine additional average-sized credits fail to settle (9 × 4,000 × 75% = 27,000). This narrow margin makes the manual baseline central to the purchasing decision.
