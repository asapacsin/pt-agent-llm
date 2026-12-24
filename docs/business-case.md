# Should we pay for a hotel search assistant?

**Try the existing form helper with reservations staff before spending on model training.** The opportunity is in the inbox. When guests send requests by email or chat, staff read the message and copy the city, arrival date, departure date and party size into a search form. A draft lets staff check those four details and handle exceptions. Where guests already fill out the form themselves, this step is already done.

[Download the offline trial and cost calculator](desk-trial.html) and open it in a browser. Choose **Nights** to see a stay cross New Year, or **Correction** to see the handoff. The trial runs locally and previews a search. Staff still use their usual system for live availability and reservations.

## What worked

A guest writes *“Hotéis em Lisboa para duas pessoas por duas noites a partir de 31 de dezembro de 2027?”* The helper fills in **Lisboa · 31 Dec 2027 → 2 Jan 2028 · 2 guests**. The employee checks the dates and party size. They can edit every field.

I ran the form on all 30 European Portuguese examples in the repository. The browser received just the guest text. The project scorer checked each proposed search against the expected answer.

| Requests | Result | Work left for staff |
|---|---|---|
| 20 valid searches | 10 exact drafts, 10 left blank | Verify 40 prefilled values across 10 drafts. Enter the other 10 searches manually. |
| 10 requests that should trigger no search | 0 unwanted drafts | Clarify missing details or handle the request directly. |

The helper uses simple date and language rules. It handled all four calendar-boundary cases and deferred all four relative-date requests and all four corrections. These examples were visible during development. The exercise establishes that a usable draft can be generated locally. Staff time saved, performance on new messages and Qwen accuracy on this task still need measurement. [Case results](../research/desk-results.csv) · [Original messages](../eval/cases.csv) · [Scoring rules](../eval/README.md)

## What the owner can afford

**Assume zero new bookings.** Every 10 seconds saved across 1,000 enquiries frees 2 hours 47 minutes. At $25 per hour, that is worth at most **$69.44** in avoided payroll or contractor charges. If the roster stays fixed, the immediate benefit is time to clear the queue. Count cash savings only when the business can actually reduce paid work.

The earlier example assumed two minutes of staff time per enquiry, $25 per hour, $5,000 setup, $1,000 monthly upkeep and zero usage fees. Those illustrative prices put the first-year bill at **$17,000**, equivalent to 680 paid hours. Use the calculator to replace them with actual quotes and payroll costs.

| Monthly staff-handled enquiries | Cost of manual work per year | Average seconds to save per enquiry to cover year one |
|---:|---:|---:|
| 1,000 | $10,000 | 204 seconds. The whole task takes only 120. |
| 5,000 | $50,000 | 40.8 seconds |
| 10,000 | $100,000 | 20.4 seconds |

The table assumes every saved hour reduces paid work. If only half can be removed, double the time thresholds. At 1,000 enquiries **keep the human process at this price**. Even eliminating the entire task would leave a $7,000 gap.

At 10,000 enquiries, **how many drafts actually help** matters. If one in three saves time and the others cost exactly the same as before, each successful draft must save 61.2 seconds to average 20.4 seconds across the queue. That is a demanding target for four fields. Use the measured mix of real enquiries when setting a budget. The small development set supplies no estimate of that mix.

## Payroll simulation for a 100-room hotel

The simulation compares 52 weeks of manual and assisted handling for the same 12,000 enquiries. It assumes a fixed $52,000 salary, seven regular inbox hours per week, and $37.50 an hour for overtime. It assumes zero additional bookings.

- The helper frees 53.65 staff hours. Of those, 27.75 hours reduce paid overtime, saving **$1,040.47** before tool costs. The example tool price of $17,000 in year one raises total cash spending by **$15,959.53**.
- A staffing change alone saves **$975** if the team can assign two more regular hours to the inbox in each of the 13 peak weeks. That removes 26 paid overtime hours. The saving depends on fitting the displaced work into existing shifts.

These are results from the stated assumptions for a fictional hotel. The workbook exposes the weekly workload, handling times and pay rates. [One-page simulation (PDF)](hotel-case-simulation.pdf) · [Editable 52-week workbook (Excel)](hotel-case-simulation.xlsx)

## Why test a model at all?

A guest may write “tomorrow for three nights” or correct a date halfway through a message. Staff handle those cases in this demo. A model could take on some of that work. Berkeley reports **95.50%** for the configured Qwen3-4B-Instruct-2507 model on a 400-question benchmark where each question supplies one function. That makes a trial technically plausible. The benchmark measures general function calls. Portuguese date corrections and the decision to ask a guest for missing information need their own tests. [Benchmark results](https://github.com/ShishirPatil/gorilla/blob/gh-pages/data_non_live.csv) · [Questions](https://github.com/ShishirPatil/gorilla/blob/main/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_simple_python.json)

Two deployed support systems illustrate how much the scope of work matters. Wu and colleagues reported **3% shorter handling time** after moving from bulk summaries to incremental notes. Borovkov and colleagues reported **39% shorter handling time** while automating **45% of sessions** in a broader enterprise workflow. These figures come from the authors’ abstracts, which omit trial counts and duration. The workflows differ from hotel intake. Neither percentage enters the calculator. [Wu et al.](https://aclanthology.org/2025.emnlp-industry.140/) · [Borovkov et al.](https://aclanthology.org/2026.acl-industry.141/)

## A decision the reservations manager can make

1. **Time the work.** Start with a consecutive sample of recent, de-identified Portuguese messages, including incomplete and changed requests. Have two employees independently handle each message, one manually and one with a draft. Randomly alternate the roles across messages. Compare against the fastest existing workflow, including any form shortcuts. Include copying, verification, corrections, follow-up and all handoffs in both times.
2. **Check quality.** Have another reviewer check the final fields and whether a search was appropriate, without seeing the method. Track wrong searches, missed searches and rework. Compare average seconds across the full sample. Include the cases the helper passed back to staff.
3. **Set the spending ceiling.** Multiply monthly volume by average seconds saved, divide by 3,600, then multiply by the avoidable share and hourly cost. This is the maximum monthly spend before setup. Deduct one-twelfth of setup for first-year payback. If final errors rise or savings fall short, keep the current workflow.
4. **Require the model to earn its extra cost.** Compare the base model with the better of manual entry and the rules helper on new messages. Evaluate the extra time it saves against its additional hosting, integration and review costs. The repository already supports scoring the base model before training. Paid fine-tuning makes sense only if recurring errors leave enough room for additional savings. [Evaluation plan](../eval/README.md)

### Evidence and limits

The review screened English-language ACL Anthology abstracts from 2024–2026, author tables and the Berkeley leaderboard. The controlled comparisons below inform what to measure. The financial model uses no published lift or inferred extra bookings.

- Taobao service tests reported better customer satisfaction, and a separate team reported fewer human transfers. Count repeat contacts and escalations locally. [Jiang et al.](https://aclanthology.org/2025.findings-acl.617/) · [Gao et al.](https://aclanthology.org/2026.acl-long.439/)
- DiaTool-DPO showed a larger improvement on filling in details than on making a call. When2Call showed that better rejection of irrelevant actions could coincide with fewer correct structured calls. Measure both. [Jung et al.](https://github.com/kakao/diatool-dpo#performance) · [Ross et al.](https://github.com/NVIDIA/When2Call#results)
- MASSIVE-Agents found wide differences across languages. PriceBench found that model choice affected which property an agent selected. Keep language results separate and leave the hotel choice to the guest. [MASSIVE-Agents](https://aclanthology.org/2025.findings-emnlp.1099/) · [PriceBench](https://aclanthology.org/2026.emnlp-industry.57/)

[Study details](../research/evidence-matrix.csv) · [Search log](../research/search-log.csv) · [Screening decisions](../research/excluded-sources.csv) · [References](../research/references.bib)
