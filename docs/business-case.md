# Is a hotel search assistant worth funding?

**A pilot is worth funding if we have a credible way to recover 48 bookings a month.** At 20,000 eligible search sessions, that means turning roughly one more visitor in 417 into a paying guest. If the booking rate rises from 3.0% to 3.3%, the business gains **$800 a month** after running costs and **$4,600 in the first year** after paying for the pilot.

These are illustrative figures in USD. The project has yet to measure customer traffic, conversion lift or operating costs. The studies below make a case for testing the idea. None establishes a booking lift for this product.

## What we could recover

A guest asks for Porto for two, then changes checkout from May 14 to May 15. An assistant that keeps the original date can show a room that is unavailable for the full stay. Getting the correction right saves the guest a second search. If the dates are unclear, the assistant should ask before searching. The guest still chooses the hotel and confirms the booking. [Example requests](../eval/cases.csv)

**Start with a count of recoverable losses.** Suppose 5% of 20,000 monthly searches have a wrong or missing detail and 20% of those customers leave. That gives us 200 abandoned searches to investigate. We would need 48 of those 200 customers, or **24%**, to complete an additional booking to meet the one-year target. If fewer than 48 bookings a month are realistically recoverable, stop before paying for model training.

## What the owner earns at different booking rates

The example assumes 600 completed bookings today (3.0% of 20,000 eligible sessions), $30 per extra booking after cancellations and variable costs, $1,000 per month for added hosting, monitoring and support, and a one-time $5,000 pilot. Each 0.1 percentage point of lift buys 20 bookings worth $600 per month. The model gives no credit for support savings.

| Booking rate after launch | Extra bookings/month | Monthly gain after running costs | First 12 months after pilot cost |
|---:|---:|---:|---:|
| 3.00% | 0 | −$1,000 | −$17,000 |
| 3.10% | 20 | −$400 | −$9,800 |
| 3.17% | 34 | +$20 | −$4,760 |
| **3.24%** | **48** | **+$440** | **+$280** |
| 3.30% | 60 | +$800 | +$4,600 |
| 3.50% | 100 | +$2,000 | +$19,000 |

**Operating break-even takes 34 extra bookings per month.** To recover the pilot in 12 months, divide monthly costs plus one-twelfth of the pilot by contribution per booking, then round up. At 3.30% the pilot pays back in 6.25 months after launch. These scenarios assume 12 full months at the stated volume and rate. With only 10,000 eligible sessions, the same 48 bookings would require a 3.48% booking rate.

## What the literature changes about the investment

| Evidence | Decision for this pilot |
|---|---|
| In Taobao customer-service tests, ChatMap researchers reported better customer satisfaction. A second team reported fewer transfers to human agents in online service tests. Neither abstract establishes hotel revenue. [Jiang et al.](https://aclanthology.org/2025.findings-acl.617/) · [Gao et al.](https://aclanthology.org/2026.acl-long.439/) | Count corrections and support contacts per eligible session. Price any savings from our own records. |
| In the DiaTool-DPO team’s results, accuracy on filling in details rose from 63.9% to 91.7%, while the score for making the call rose from 84.3% to 85.7%. The gains depend on the task. [Jung et al., performance table](https://github.com/kakao/diatool-dpo#performance) | Find out whether guests struggle with missing details or with incorrect searches. Test each separately. |
| In When2Call, one model improved at declining irrelevant actions from 41.1% to 77.4%, while its score for producing valid structured calls fell from 57.9% to 54.0%. [Ross et al., MNM 4B results](https://github.com/NVIDIA/When2Call#results) | A cautious assistant can also lose valid searches. Measure both unnecessary searches and missed opportunities. |
| MASSIVE-Agents found wide differences across 52 languages. PriceBench found that the model itself influenced which hotels it chose on 3,600 tasks. [MASSIVE-Agents](https://aclanthology.org/2025.findings-emnlp.1099/) · [PriceBench](https://aclanthology.org/2026.emnlp-industry.57/) | Test European Portuguese independently. Keep property selection and payment with the customer. |

## How to decide whether to launch

1. **Check the economics first.** Replace the assumptions with eligible traffic, contribution per completed stay, observed search errors and a quote for integration and operations. Use the existing flow as the comparison. Treat the $5,000 as a proposed spending ceiling.
2. **Test search quality offline.** The repository has 30 pilot scenarios. Its proposed standard requires 388 correct first searches out of 400 independent Portuguese requests for a one-sided 95% lower confidence bound of at least 95%. Review another 100 cases where the assistant should hold off. Start with the base model and pay for extra training only if it improves validation results enough to justify the cost. [Evaluation plan](../eval/README.md)
3. **Measure incremental bookings.** A live trial requires a connection to the hotel search service and booking analytics. Randomly assign eligible visitors to the current flow or the assistant. Use the same booking window and cancellation rules for both. Track contribution per eligible session, wrong searches and support contacts. Expand only when the lower confidence bound on incremental contribution covers the agreed cost target and service quality holds.

With 10,000 independent sessions per group, 300 bookings versus 330 would give an estimated lift of 0.30 percentage points with an approximate 95% interval of **−0.18 to +0.78 points**. One month like that leaves the decision open. Set the sample size and spending limit before launch, accounting for repeat visitors. If the budget cannot resolve the decision, stop at the offline test.

---

**Review scope.** Targeted review of English-language ACL Anthology records from 2024–2026 and author-reported benchmark tables. We screened for online customer service, hotel choices, multilingual search and errors in deciding when to act. The service, language and hotel findings come from abstracts. The two training comparisons use authors’ tables with incomplete denominator information. Benchmark percentages describe different tasks and do not enter the financial model. Direct evidence of booking lift for this Portuguese search flow remains unavailable in the reviewed sources.

[Study details](../research/evidence-matrix.csv) · [Search log](../research/search-log.csv) · [Screening decisions](../research/excluded-sources.csv) · [References](../research/references.bib)
