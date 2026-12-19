# Evaluation contract

One example is one first-response decision. The only supported read-only tool is `search_hotel(city, check_in, check_out, guests)`. A search passes only with exactly one call, the exact function name, exactly four argument keys, strict JSON types and the exact expected values. Duplicate JSON keys, a second call, a legacy/unparsed call, extra arguments and a false call all fail.

`expected_action` is `call`, `clarify` or `decline`. No-call controls fail if any tool call is proposed. The executable scorer can only establish a nonempty reply on a no-call row; it cannot determine if a clarification is relevant or in the correct language. Those replies require blinded human review and should be reported separately. Do not describe no-call accuracy as semantic success until that review is complete.

Required JSONL fields are `id`, `scenario_id`, `language` (`pt-PT`, `en` or `zh-TW`), `reference_date` (`YYYY-MM-DD`), `timezone` (`Europe/Lisbon`), `user`, and `expected_action`. Search rows add `expected_call` with exactly `city`, `check_in`, `check_out`, and integer `guests`. Clarify/decline rows add a reviewed `reference_reply` and set `expected_call` to null.

The pilot is intended to check integration and discover error families. A final test needs 400 independently authored, unseen pt-PT searches and 100 controls. Report exact counts and a one-sided 95% Clopper–Pearson lower bound. 380/400 is 95% observed accuracy; 388/400 is the first count whose one-sided exact lower limit reaches 95%. Keep English and Traditional Chinese as separately reported paired controls; they do not increase the pt-PT sample size.

Inference is performed directly in the Python process using `transformers.generate`; there is no HTTP server, socket endpoint, or port. The scripts save raw generations, parsed calls, per-case scores and aggregate JSON locally.
