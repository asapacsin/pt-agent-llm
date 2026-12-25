# Macau industry AI product requirements

Status is a specification for literature-based direction selection and future implementation. Published English results may support a direction while Portuguese and Macau workflow performance remain unvalidated.

## 1. Objective

Find a commercially credible AI product direction for a significant Macau industry using supervised fine-tuning followed by Group Relative Policy Optimization, abbreviated SFT and GRPO. Support the method with published research showing tool-calling performance improving from below 95% to at least 95%. Explain how the approach could solve a local business problem and be sold as an AI solution.

**The current task is research, direction selection and specification. Use reference papers as technical evidence. Do not download model weights, train or fine-tune models, run GRPO or reproduce benchmarks for this task. Those activities require a later explicit request for implementation or training.**

**Published results in English are acceptable. Portuguese performance does not need to be demonstrated at this stage. Record Portuguese adaptation and validation as future work. Identify Traditional Chinese evidence or validation gaps in the same way.**

This scope rule takes precedence over wording that could imply a requirement for local experiments, trained checkpoints, a live integration or a paid pilot before selecting a direction. Existing experiments are historical material and do not define the required workflow for this task. A published score supports the method on its reported task and language. It must not be presented as a measured Macau product result.

### Model size, quantization and cost

The candidate model must have **35 billion parameters or fewer (≤35B)**. Dense models and mixture-of-experts models (MoE) are eligible. For this specification, the ceiling applies to total parameters, including all MoE experts. Record active parameters per token separately because they affect compute cost. Quantization changes storage and computation precision, but does not reduce the parameter count used for this limit.

Consider different supported precision and quantization configurations, including BF16, FP16, FP8, INT8 and 4-bit methods where relevant. Record the exact method and bit width. A model's published accuracy at one precision does not automatically establish the same accuracy for its quantized variants. Link any reported ≥95% result to the actual model, training method, benchmark and evaluated precision. Mark an unevaluated quantized variant as a proposed cost optimisation requiring later validation.

Among configurations supported by the required SFT plus GRPO evidence and meeting the ≥95% accuracy requirement, **prefer smaller models and lower total delivery cost**. Compare total and active parameters, weight and runtime memory, hardware, latency, throughput and cost per successfully completed business request where evidence is available. Include training or adaptation, serving and necessary human review in the commercial cost comparison. Label estimates and missing measurements. A larger model or lower bit width alone does not establish a better choice.

## 2. Direction selection

Prioritise tourism, hospitality and integrated resort operations, with meetings, incentives, conferences and exhibitions as an adjacent market. This is a proposed initial focus. Verify the chosen sector's local significance using current Macau statistics before publishing market claims.

Compare narrowly defined workflows using the same selection criteria.

| Candidate workflow | Prospective buyer | Tool work to evaluate | Potential measurable benefit |
|---|---|---|---|
| Reservation changes and cancellations | Hotel group or travel agency operations manager | Identify reservation, retrieve policy and availability, calculate charges, prepare an approved change | Lower paid handling and correction costs per resolved request |
| Supplier invoice reconciliation | Hotel, resort or event operator finance manager | Retrieve purchase order, receipt and invoice, identify discrepancy, prepare an evidence-backed review | Additional retained credits or avoided overpayments after normal controls |
| Event service quotation preparation | Convention venue or event agency sales operations manager | Check date, capacity, service catalogue and prices, prepare a quotation for approval | Lower quotation delivery costs at equivalent accuracy and completion quality |

These are hypotheses. Selection requires evidence of a local problem, current practice, a plausible buyer, relevant published technical results and defensible economics. Public sources and documented deployments elsewhere may support the direction. Identify assumptions about transaction volume, budget and system access. Customer records, interviews and live API access are useful when available, but are not prerequisites for this research task. Do not assume that an industry label establishes demand.

For each candidate, document the following during direction selection.

1. The exact customer, employee and recurring business request.
2. Sourced examples of the workflow, the existing process and where it incurs expense or loses value. State when examples come from another market or are proposed.
3. The source systems, available APIs, required permissions and cost of integration.
4. The decision or action the model must learn and the deterministic work handled by ordinary software.
5. A comparison with the customer's current process and an inexpensive alternative such as existing software, rules or retrieval.
6. The proposed deliverable, price, measurable benefit and complete cost model.

Choose one workflow for the proposed first product. Support it with the cited literature, local business evidence and an adaptation plan. The shortlist is a design proposal. Distinguish documented facts, published results, transfer assumptions and future validation.

## 3. Proposed product behaviour

The following describes the intended product. Portuguese and Traditional Chinese support remain design and future validation requirements unless language-specific evidence is available. Implementing or measuring these behaviours is outside the current task.

The assistant must interpret Portuguese and Traditional Chinese requests, select the correct tools, supply valid business arguments, handle tool results and complete the intended workflow. Include English when a selected buyer's normal work requires it.

Support Macau dates, Asia/Macau time, local names and addresses, and separate MOP and HKD amounts. Currency conversion must use an identified rate and date when required. Requirements for policy, fees, inventory and authorisation must come from the selected buyer's systems.

For a reservation change, a representative sequence is to retrieve the specified booking, read the applicable change rules, check availability, calculate the difference and prepare the change for confirmation. The booking and dates must be correctly resolved. A plausible reply with an incorrect booking or fee fails.

The first interface may assist staff. Identify which actions require staff or customer confirmation. Execute writes only with the permissions and approvals defined by the buyer. Corrections made by staff must be recorded when measuring model performance and delivery cost.

## 4. Published SFT and GRPO evidence

Inspect original papers and supporting material. For each result used to justify the method, record the following.

1. Paper title, authors, year, stable link and the exact table, figure or section supporting the claim.
2. Model name, total parameters, active MoE parameters where applicable, evaluated precision or quantization method, benchmark or task, evaluation language and metric. The qualifying candidate must meet the ≤35B total-parameter ceiling.
3. A reported baseline below 95% and corresponding SFT plus GRPO result at or above 95% on the same benchmark under comparable conditions.
4. The role of SFT, the GRPO procedure, reward design and tool environment.
5. Test denominator, data separation, uncertainty and relevant comparisons where reported. Mark missing details as unreported.
6. Changes in model size, data, prompts, tools or decoding that limit attribution of the improvement to training.
7. The connection to the proposed Macau workflow and what must be localised or validated later.

English results may meet this evidence requirement. A Portuguese reproduction is not required to select a direction. Do not claim that the published score has already transferred to Portuguese, Traditional Chinese or a Macau customer's operations.

A paper using another RL algorithm does not establish an SFT plus GRPO result. Multiple papers may support different design choices, but distinguish a directly evaluated SFT plus GRPO pipeline from a proposed combination that has never been evaluated together. Compare SFT alone with SFT plus GRPO where the paper reports both and state whether GRPO contributes a measured gain.

These are literature checks. They do not require downloading a model or running experiments.

## 5. Meaning of the 95% requirement

At direction-selection stage, the numerical threshold applies to the cited published result. The baseline and final score must refer to the same task, metric and comparable evaluation conditions. Do not combine a baseline from one benchmark with a final score from another to create an apparent improvement.

Preserve the reported metric's meaning. Distinguish tool selection, argument correctness, schema validity, first-attempt execution success, pass@k and completion of an entire workflow. Do not relabel a tool-name classifier or syntax score as successful execution of a complete business request. Prefer evidence covering correct arguments and tool execution. Explain the limitations of narrower evidence when assessing relevance to the proposed product.

Record denominators, error counts and confidence intervals where the source supplies them. Do not invent missing statistics or treat an observed 95% score as a population reliability guarantee.

For a future Macau implementation, the proposed target is at least 95% successful tool execution overall and separately in Portuguese and Traditional Chinese. Each business request counts once, including all required choices, arguments, business rules and resulting state. Per-call and syntax scores are separate. An unnecessary handoff on a solvable request fails. A guard blocking an incorrect proposed action does not turn it into success.

That local target is a future validation requirement. It does not have to be measured now. A missing Portuguese result is a transfer question to document, not a reason to reject an otherwise supported direction.

## 6. Future implementation and validation plan

Prepare a plan another coding agent can follow after implementation is requested. The requirements in this section describe future work and do not authorise executing it during direction selection.

* Identify a candidate pretrained causal language model from the literature with ≤35B total parameters, its dense or MoE architecture, active parameters, licence, precision or quantization, resource needs and a checkpoint-pinning strategy. Prefer the smaller, cheaper configuration that meets the accuracy requirement with adequate supporting evidence.
* Plan reviewed SFT examples covering tool names, arguments, sequences, clarification and handoff. Plan continuation from the SFT checkpoint with GRPO, multiple sampled trajectories and group-relative advantages.
* Specify executable tool feedback, rewards for business outcomes and intermediate checks, and independent outcome scoring. Schema validity alone is insufficient.
* Address reward hacking, fabricated IDs, repeated actions, unnecessary handoff, bypassed confirmation and unintended changes. Neither SFT nor GRPO is assumed to eliminate these behaviours.
* Plan comparisons among a prompted base model, SFT, continued SFT, SFT plus GRPO and the customer's existing process or an inexpensive software alternative. Keep evaluation conditions comparable and disclose differences in training data, compute and grammar constraints.
* Plan representative, permissioned Portuguese and Traditional Chinese cases, with independently reviewed expected outcomes. Include ordinary work, ambiguity, corrections, missing information, invalid dates, policy exceptions and tool failures.
* Separate training, validation and final test data by original business case. Keep translations, paraphrases and related transactions in one split. Select sample sizes for the expected improvement and desired precision. Reserve a final test and report paired comparisons and run variation when experiments are later performed.

Supply a Linux cloud deployment design covering installation, dependency versions, CPU and GPU resources, an isolated tool simulator, permissions, smoke tests, configuration and commands to train, evaluate and resume. This is documentation for later execution. Do not install a training stack, download weights or run training to satisfy the current task.

Earlier repository experiments do not substitute for published evidence or establish that a Macau product is deployed, commercially successful or infeasible.

## 7. Business case and later commercial validation

For direction selection, identify the prospective Macau buyer, recurring problem, existing process, proposed deliverable, pricing basis, likely integration and a measurable value mechanism. Use published deployments or other sourced evidence where relevant, and explain the changes needed for Macau.

Build a numerical business case using sourced amounts where available and clearly labelled estimates elsewhere. Include transaction volume, current cost, achievable benefit, review and correction costs, setup, integration, data preparation, training, hosting, monitoring, support, maintenance and the proposed fee. Calculate buyer benefit after fees and supplier margin separately. Avoid double-counting and show break-even conditions and sensitivity to assumptions.

For a cost-saving offer, saved minutes count as cash savings only when they reduce an invoice, overtime, outsourcing, temporary staffing or another paid expense. Capacity improvements may support a separate claim. For recovery, exclude amounts normal controls would recover. For sales, use additional contribution after refunds and variable costs.

An evidence-backed commercial case is sufficient to recommend a direction for future validation. A real paying customer is not required to finish the current research task. Do not describe assumed savings, a proposed price or a forecast margin as an observed result.

A later pilot should agree on a Macau customer, baseline, price, value measure, duration and acceptance criteria. Count corrections, repeat requests, handoffs and failures. Actual paid acceptance, positive measured buyer value after fees and positive supplier margin establish later commercial success.

## 8. Decisions and deliverables

The direction-setting research should reach one of the following supported decisions for a defined candidate.

| Decision | Required evidence at the current stage |
|---|---|
| Direction meets the specification | Verified published SFT plus GRPO evidence for a model with ≤35B total parameters meets the below-95% to at-least-95% requirement on an identified task, the evaluated precision is recorded, the task is relevant to a sourced Macau business problem, and the proposed product has a defensible commercial case and localisation plan with preference for smaller, cheaper qualifying configurations |
| Candidate proven not working within its stated limits | Specific technical or economic evidence rules out a stated requirement for the candidate under its defined workflow, assumptions and offer |

The first decision establishes a research-supported direction. It does not certify Portuguese accuracy, completed training, deployment readiness or paid commercial success. The second applies only within the analysed limits. Missing customer access, an unvalidated language, an inconclusive sample or a limited literature search leaves an evidence gap. Those conditions cannot by themselves prove infeasibility.

Deliver the direction brief, cited paper evidence table, Macau problem evidence, buyer workflow, proposed tools and API contracts, Portuguese and Traditional Chinese adaptation plan, numerical business case, future implementation and Linux deployment plan, validation criteria and decision rationale.

Trained weights, experiment logs, model error traces, locally reproduced benchmarks and completed paid pilot records are not required deliverables for this task. Research and specification are the authorised work until the user explicitly requests implementation or training.

Promotional material must identify which results were published elsewhere, the languages and benchmarks they concern, and which Macau outcomes remain proposals. Leave unmeasured local accuracy, savings and revenue out of factual sales claims.

## 9. Independent business owner review

Before recommending a direction or material revision as commercially ready, invoke the [business owner reviewer](../../agents/business-owner.md) using `gpt-6.3-astra` at `high` reasoning effort. The reviewer assumes the seller is incompetent until evidence earns confidence. Present the actual offer and attempt to justify a purchase against a trusted friend, employee, accountant, existing software and cheap automation on equal terms.

Save the submitted pitch, objections, response and simulated buying verdict with the research. Revise using evidence and concrete changes. Do not manufacture assumptions to persuade the reviewer. A rejection may identify an unsupported offer without proving the entire direction infeasible. A favourable role-play verdict is an internal challenge check and does not establish demand, payment or commercial success.
