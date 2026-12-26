# Local specialist reference

The user supplied a Pathion case study in this conversation. No original source URL or benchmark artifacts were supplied. The figures below are reference claims awaiting verification. They are separate from the [SQL measurements](sql-slm-mvp-smoke.json).

The implementation is now defined by the [distilled specialist specification](specs/distilled-local-specialist.md). Its joint quality and latency requirements supersede the earlier provisional targets in this reference.

The business hypothesis is that a small specialist can answer a frequent, bounded task accurately and quickly on the user's device, reducing recurring hosted inference expense. The local specialist MVP remains an expertise-building experiment that can test the technical and cost assumptions.

## Claims supplied in the reference

| Claim | Reported figure |
| --- | --- |
| Cloud hint latency using GPT-5-mini | 17.8 seconds |
| Optimized browser hint latency using Qwen3.5-0.8B | 2–3 seconds |
| Browser latency before optimization | 23.65 seconds |
| Prefill before and after graph optimization | 47.8 to 1.41 milliseconds per token |
| Browser decode throughput | About 53.7 tokens per second |

The reference attributes the improvement to direct output from a distilled small model, runtime optimization and removal of cloud waiting. It also describes a logits readback optimization. Its attribution of each component needs traces and matched measurements. Network delay, provider queues, reasoning settings and device throughput vary. Hosting the same small model on a cloud accelerator may be faster, depending on batching, utilization and network conditions.

## Application to the local specialist MVP

Keep 0.5B–0.8B as the first model class to test. Distill concise task-appropriate answers and record prompt and completion lengths. Select the task through a feasibility pilot. SQL fences are needed only if the selected task uses them. A larger model is an experimental option if the small model misses the accuracy goal, with its browser memory and latency costs measured too. SFT and GRPO do not guarantee that a small model acquires the teacher's accuracy.

The proposed quality target from the discussion is at least 90% first-try task success on a declared narrow task set. Freeze that scope before evaluation and report counts, confidence intervals and results by difficulty. Keep abstentions and errors visible. Changing task coverage changes the product capability and must be reported. This target is unmeasured and open for review.

Use the following comparisons to decide where any gain comes from.

| Comparison | What it establishes |
| --- | --- |
| Hosted teacher vs. hosted specialist | Quality, output length, latency and cost change from specialization |
| Same specialist hosted vs. browser | Delivery latency and cost tradeoff, with identical weights, prompts and decoding where possible |
| Browser export before vs. after optimization | Runtime improvement with accuracy checked after each change |

For each comparison record submission to first token, prefill, decode, task validation or execution and complete response time. Record cloud queue or reasoning information only when exposed by the provider. Report median, p95, errors, device, runtime, cache state and sample size. Benchmark cold downloads separately from warm requests. The claimed 2–3 seconds is a useful stretch goal for short warm requests, pending our own device measurements.

The Arrow result handling fixed in the SQL smoke check is independent of model prefill. ONNX graph and logits settings from the reference apply only if our chosen export stack exposes the corresponding behavior. Profile WebLLM before choosing an optimization or changing runtimes.

## Economics to test

Browser inference uses client hardware and energy. Serving weights still has storage, transfer, versioning and support costs. Training, teacher data and maintenance are upfront and recurring project costs. Compare total cost at a specified usage level and required accuracy.

Estimate hosted cost from requests multiplied by measured tokens and current provider rates, or dedicated GPU hours. Estimate browser delivery cost from uncached downloads multiplied by artifact size and transfer price, plus hosting and maintenance. Include any cloud fallback fraction in both cost and latency results. Record the request volume where accumulated savings cover training and integration work.

This reference supports testing a local specialist business model. Customer value, acceptable failure rates, supported device coverage and willingness to pay still need evidence.
