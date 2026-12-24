# Business plan: the hotel inbox

**Owner's verdict: worth it, at €149 a month — but not for the reason this repository was built around, and not for the reason the previous draft of this plan argued.**

Three pain points were tested against external evidence. Two are dead, including the one this plan led with last week. The one that works has a break-even of **0.76%** against a pool of enquiries that 98% of hotels never touch at all.

Persona figures are stated assumptions for a fictional buyer, in the spirit of `hotel-case-simulation.pdf`. Evidence figures come from Altek AI's *Inside the Hotel Inbox 2026* — 2 million emails, 48 hotels in Norway, Sweden, Denmark, France and Switzerland, booking findings on **9,239 guest enquiries**, December 2024 to September 2026 — confirmed against the Hospitality Net report of the study and a secondary write-up. All arithmetic on this page was recomputed by script. Prices in EUR.

---

## 1. Three pain points rejected, with numbers

### Rejected A — "typing the four fields is slow"

This is what the repository measures. At a 118-room hotel with **309** staff-handled enquiries a month, a 50% draft hit rate saving 70 seconds on a hit yields **3.01 hours a month**. At €9.06/h loaded and a 40% avoidable share:

**Payroll ceiling = €10.91 a month.**

No price above €11 is justified by this pain point. `business-case.md` reached the same conclusion by a different route ("keep the human process at this price").

It survives only at volume: a 6-property CRO at 6,200 enquiries clears year one at a **56.9% hit rate** — seven points above what is measured, and exactly €0 of year-one margin at that threshold. That is a real but small business, and it is not a hotel sale.

### Rejected B — "slow replies lose bookings"

**This was the previous draft's primary claim. The evidence kills it.**

| Reply time | Booking rate |
|---|---:|
| Within 15 minutes | **37%** |
| 15–60 minutes | **46%** |

The fastest band converted **worse** than the slower one. Speed is a weak predictor in this dataset. A plan built on "we make you reply faster" is built on the one variable the data says does not matter. Retracted.

### Rejected C — "slow replies hurt your OTA ranking"

Tempting and unprovable. Booking.com's own partner-hub pages list the ranking factors as conversion, ADR, cancellations, property page score and guest review score. **No communication, response-rate or response-time metric appears.** A third-party optimisation site asserts a "reply score" influence; Booking's documentation does not support it. Never claim this to a customer.

---

## 2. The pain point that works

### Incomplete replies

Same dataset, split by reply **content** instead of reply speed:

| Reply contains | Booking rate |
|---|---:|
| All four basics | **58%** |
| None of the four | **4%** |

The four basics: **said if a room was available · recommended one room · answered every question · asked for the booking.** Only about **1 reply in 8** contains all four.

### Abandoned follow-up

- **34%** of guests went quiet after receiving an offer.
- **2%** of those received a follow-up.
- The study's own words: *"We do not know how many of these offers a follow-up could turn into bookings. Almost no hotel has tried."*

**This is the wedge.** Not a productivity gain, not a speed gain — an unworked pool, 98% untouched, in an area where no industry benchmark exists because nobody has run the experiment.

### The caveat that stays attached to both

The study reports **relationships, not proof of cause and effect**. A clear, easy enquiry plausibly produces *both* a complete reply *and* a booking, so part of the 58%/4% gap is selection rather than craft. The vendor sells hotel software. Email-only visibility makes every rate a **floor** — phone, web and OTA bookings are invisible — and group, meeting and event bookings are out of scope.

Neither figure is used below as a promised lift. Both set a **break-even**, and the break-even is small enough that the causal discount does not decide the deal.

---

## 3. Owner simulation

**Margarida, owner-GM, 118-room 4-star, Lisbon.**

| Input | Value | Basis |
|---|---|---|
| Room-nights / yr | 118 × 365 × 0.78 = **33,595** | assumption |
| Bookings / yr | ÷ 1.9 nights = **17,681** | assumption |
| Human-handled enquiries | 10% of bookings × 2.1 enquiries = 3,713/yr → **309/mo** | assumption |
| Current conversion | **26%** | assumption, inside the study's 19–55% hotel range |
| Contribution per booking | €128 × 1.9 × 0.78 = **€189.7** | assumption |
| Loaded agent cost | €1,450 ÷ 160 h = **€9.06/h** | assumption |
| Replies with all four basics | **12.5%** | study |
| Go quiet after an offer | **34%**, of whom **2%** are followed up | study |

### Lever 1 — completeness

Implied booking rate for an incomplete reply, solved from her observed 26%:

`(26 − 0.125 × 58) ÷ 0.875 = **21.43%**`

Move complete replies from 12.5% to 25% — one in eight becomes one in four:

`Δconversion = 0.125 × (58 − 21.43) = **+4.571 points**`
`Gross = 309 × 4.571% = **14.13 bookings/mo = €2,680/mo**`

That assumes the correlation is entirely causal. It is not, so apply a belief factor:

| Belief in the causal effect | Extra bookings/mo | Value/mo |
|---:|---:|---:|
| 100% (naive) | 14.13 | €2,680 |
| 20% | 2.83 | €536 |
| 10% | 1.41 | €268 |
| 5% | 0.71 | €134 |

### Lever 2 — follow-up

`309 × 34% × (1 − 2%) = **103.0 unworked enquiries per month**`

| Recovery rate | Bookings/mo | Value/mo |
|---:|---:|---:|
| **0.763%** | 0.79 | **€149 — exactly the price** |
| 1% | 1.03 | €195 |
| 2% | 2.06 | €391 |
| 3% | 3.09 | €586 |
| 5% | 5.15 | €977 |

Break-even at €149/mo: **0.785 bookings = 0.763% recovery = 0.254% of all enquiries.**
Break-even at €299/mo: **1.576 bookings = 1.531% recovery = 0.510% of all enquiries.**

### Verdict at €149/month, €400 setup

| Scenario | Payroll | Completeness | Follow-up | Total/mo | Net/mo | Year one |
|---|---:|---:|---:|---:|---:|---:|
| Base (20% belief, 3% recovery) | €11 | €536 | €586 | €1,133 | €984 | **+€11,405** |
| Harsh (5% belief, 1% recovery) | €11 | €134 | €195 | €340 | €191 | **+€1,894** |
| Brutal (0% belief, 0.5% recovery) | €11 | €0 | €98 | €109 | −€40 | **−€885** |

The deal fails only if the completeness finding is worth **nothing** *and* follow-up recovers under half a percent. In every row the payroll saving — the thing this repository has been optimising — is a **€11 rounding error**.

### In her own words

> "You are not selling me 35 seconds. Forget that. I have done that arithmetic myself and it is worth eleven euros.
>
> You are telling me a third of the people I send an offer to simply vanish, and I chase two percent of them. That is 103 people a month who asked me for a price, got it, and heard nothing else. I cannot argue with the number, because it is my own inbox and I have never counted it.
>
> And you are telling me only one reply in eight does the four obvious things — says whether the room is free, recommends one room instead of a menu, answers what was actually asked, and asks for the booking. I know that is true. My agents paste availability and hope.
>
> €149 a month against 0.76% of the people I am already dropping. Fine. But your study says correlation, not cause, and the people who published it sell software. So: ninety days, randomise it across my own enquiries, follow-up arm against a control arm that gets nothing. Under 0.76% and I stop paying."

**She buys. She buys the follow-up, not the extractor.**

---

## 4. What the repository actually covers

| Basic | Status |
|---|---|
| 1. Said if a room was available | **Partly built.** `search_hotel(city, check_in, check_out, guests)` is the prerequisite: 50% exact-draft rate on 30 pt-PT cases, 0 unwanted searches on 10 controls. |
| 2. Recommended one room | **Not built.** A ranking rule over availability results — small. |
| 3. Answered every question | **Not built; the hard one.** Needs question extraction plus a reply judge. `README.md` already names the gap: no-call prompts stay in SFT and evaluation *"until a semantic reply judge is validated."* |
| 4. Asked for the booking | **Not built.** Template plus booking link — small. |
| Follow-up on unanswered offers | **Not built.** Detect offer-sent-no-reply, schedule, send, report. Workflow code, no ML. |

**The commercial gap and the research gap are the same gap.** The repository's evaluation currently "only verifies that a reply exists" and flags semantic review as required; basic 3 needs precisely that missing judge, and SFT → DPO/SimPO/GRPO is the mechanism to train against it. The eight recoverable miss classes in `desk-results.csv` — four relative dates, four corrections — are basic 1's remaining work.

Build order, 10–12 weeks: **follow-up engine (weeks 1–3, no ML, carries the strongest break-even)** → basics 2 and 4 (weeks 3–5, rules) → reply judge (weeks 5–9) → basic 3 (weeks 9–12+).

**Sell the follow-up first.** It needs no model, its break-even is the clearest number in this document, and it is the part the industry has not tested.

---

## 5. The offer

| Tier | Contents | Price | Break-even |
|---|---|---|---|
| **Follow-up** | Detect offer-sent-no-reply, scheduled chase, dashboard of the unworked pool | **€149/mo** · €400 setup | 0.763% recovery on 103 unworked enquiries |
| **Reply assembly** | Follow-up + the four basics: availability from the extractor, one recommended room, answered questions, explicit ask | **€299/mo** · €1,200 setup | 1.531% recovery, or 1.58 bookings/mo |
| **Desk / CRO** | Multi-property extraction, queue integration, payroll case | **€249/mo** ≤6 properties · €2,000 integration | Year one closes on payroll alone at a 56.9% hit rate; **+€1,657** at 85% |

**Guarantee, every tier.** Ninety days, randomised at message level: follow-up arm versus a control arm that receives nothing. If the measured recovery rate is below the tier's break-even, the quarter is free. The study says almost no hotel has run this experiment — the guarantee makes us the one that does, on the customer's own traffic.

**Price sanity.** €149–€299/month sits inside the established band for hotel guest-messaging software: Duve publishes $120/$150/$200 tiers, HiJiffy starts from $115/month priced by rooms plus setup, Conversana $300/month, Bookboost's unified inbox $400–500/month, D3x €5/room/month (≈€590 for 118 rooms), Valiris €5–12 per property. **Price is not the objection. The value story was.**

**Desk pricing is deliberately the floor, and that is a mistake to keep.** €149 for 309 enquiries is **€482 per 1,000 enquiries**; €249 for a 6,200-enquiry desk is **€40 per 1,000** — a twelve-fold volume discount justified only because the desk case is argued on payroll alone. Run the same conversion levers at desk volume and they are not small: at the harshest assumptions (5% belief, 1% recovery) the desk preset in `hotel-inbox-economics.html` shows €2,596/mo from completeness and €3,562/mo from follow-up against a €249 price. Either the study's individual-enquiry findings do not transfer to a central desk, or €249 is far below value. Desk contracts should therefore be quoted **per 1,000 enquiries**, with the flat €249 used only where the buyer will accept a payroll-only argument.

---

## 6. Seller economics

| | Direct hotels | Desks / CRO / DMC | Channel (PMS embed) |
|---|---|---|---|
| Year-one accounts | 25 (18 follow-up + 7 assembly) | 8 | 1 vendor, 300 properties |
| Monthly recurring | **€4,775** (avg €191) | **€2,640** | 300 × €149 × 70% = **€31,290** |
| One-time | €15,600 | €16,000 | vendor-funded |
| Year one | **€72,900** | **€47,680** | **€375,480** |

Combined year one **€496,060**, of which €38,705/month is recurring. COGS is near zero on the follow-up tier (no model hosting). Break-even for a two-person venture at €14,000/month cost: **94 follow-up hotels, or 134 channel properties, or 42 desks.** Channel is the only route that reaches single hotels without an acquisition cost exceeding their lifetime value — and it is only reachable once the follow-up tier has proof from direct accounts.

---

## 7. Go-to-market

1. **Now, no new ML.** Build the follow-up engine: offer sent with no reply in N hours → queue a chase → report the size of the unworked pool. Sell at €149 with the randomised guarantee.
2. **Week one of every pilot, before any pitch.** Hand the owner their own number — how many enquiries received an offer and then nothing. They have never counted it. That number does the selling.
3. **Weeks 3–5.** Basics 2 and 4 by rule: one recommended room, explicit ask with a booking link.
4. **Weeks 5–12.** Reply judge, then basic 3. Raise the extractor's hit rate on the eight recoverable classes with the existing pipeline, scored on independently authored data — never on the 30 dev-visible pilot cases.
5. **Month 4+.** One PMS or booking-engine vendor, revenue share, follow-up tier only.

---

## 8. Honesty ledger

**Externally evidenced** (Altek AI, *Inside the Hotel Inbox 2026*, via Hospitality Net and Innspeed)

- 15-minute replies booked 37%; 15–60-minute replies booked 46%.
- All four basics present: 58%. None present: 4%. About 1 reply in 8 had all four.
- 34% of guests went quiet after an offer; 2% of those were followed up.
- 2 million emails, 48 hotels, 9,239 enquiries, Dec 2024 – Sep 2026.

**Limits attached to that evidence**

- Relationships, **not** cause and effect. The vendor sells hotel software.
- Email only: phone, web and OTA bookings invisible, so every rate is a **floor**.
- Group, meeting and event bookings excluded; hotels anonymised.
- Follow-up effectiveness explicitly unknown — *"almost no hotel has tried."*
- The percentages were read from the Hospitality Net report and a secondary write-up; the study's own landing page confirms scope and the floor caveat but not the individual figures, which sit in a PDF.

**Measured in this repository**

- 50% exact-draft rate (10/20 valid searches), 0 unwanted searches (0/10 controls), 4/4 calendar boundaries, 4/4 relative-date deferrals, 4/4 correction deferrals.
- 52-week payroll simulation on 12,000 enquiries: 53.65 staff hours freed, 27.75 of them paid overtime.

**Assumed for this plan, measured nowhere**

- Persona A's 309 enquiries/month, 26% conversion, €189.7 contribution, €9.06/h loaded cost, 40% avoidable share.
- That complete replies can be moved from 12.5% to 25%.
- Every recovery rate in section 3.
- 50 seconds to verify a prefilled draft versus 120 seconds manual.

**Retracted from the previous version of this plan**

- Speed-to-quote as the primary value driver (Rejected B) — including the owner monologue built on it.
- Any OTA ranking benefit (Rejected C).
- The €29 payroll-priced single-hotel tier: €11 of monthly value cannot support it, and it only looked viable by leaning on Rejected B.
- The 3% and 39% published handling-time lifts still enter no figure. The 95.50% Berkeley number remains a general function-call benchmark, not a claim about Portuguese date corrections.

---

## 9. Kill criteria

Stop if any of these hold after three pilots:

- Measured follow-up recovery below **0.763%** on randomised arms.
- The unworked pool is under **15%** of enquiries at real properties, rather than the study's 33%.
- Complete-reply share cannot be moved above **20%** without a human rewriting every reply.
- Extractor hit rate still 50% after one training cycle on independently authored data.
- Guarantee calls exceed **one in four**.
- A customer's own re-roster beats the tool — the €975 staffing change in `business-case.md`. Say so and sell nothing.

---

Companion calculators: `docs/hotel-inbox-economics.html` (conversion levers — primary) and `docs/hotel-deal-simulator.html` (payroll levers — desk/CRO case).
Repository sources: `docs/business-case.md` · `research/desk-results.csv` · `eval/cases.csv` · `README.md` · `docs/hotel-case-simulation.pdf`.
`docs/hotel-pitch.html` is superseded by this plan and must not be sent to a customer.

**Arithmetic provenance.** Every euro figure above is computed at exactly 309 enquiries/month, not at the unrounded 309.4 the persona derivation produces. Both calculators were verified by extracting their own inline JavaScript and executing it in Node against a stub DOM, then comparing all four presets against an independent recomputation of the same model — `PAGE_LOGIC_OK` for both. Where this document and a calculator disagreed, the calculator won and the document was corrected.

**Evidence URLs.** Study: https://www.altek.ai/inside-the-hotel-inbox · reports: https://www.hospitalitynet.org/news/4135144/the-fastest-hotel-replies-dont-win-the-most-bookings-how-you-answer-does and https://www.hospitalitynet.org/report/4135143/inside-the-hotel-inbox-2026-the-fastest-replies-dont-win-the-most-bookings and https://www.hospitalitynet.org/opinion/4135156/the-fastest-reply-isnt-the-one-that-wins-the-booking · secondary: https://www.innspeed.com/blog/complete-answers-win-hotel-bookings and https://qvery.ai/blog/hotel-email-response-statistics/ and https://quantana.com.au/hotels/email-response-self-check
Rejected C (Booking.com ranking factors, as published by Booking.com): https://partner.booking.com/en-us/help/growing-your-business/analytics-reports/search-results-ranking-and-visibility · https://partner.booking.com/en-us/advice/improve-visibility-and-ranking
