# SQL SLM MVP

A learning project for training and self-hosting a small text-to-SQL model. The MVP takes a plain-English question about a synthetic e-commerce database, generates a SQL query, and checks the returned rows against a reference result in DuckDB. The proposed base is `Qwen/Qwen2.5-Coder-0.5B-Instruct`.

## MVP plan

1. **Verify queries and pilot the data.** Build an eight-table fixture and check the scorer against hand-reviewed SQL. Measure how many teacher-generated pairs pass review before scaling to 700–800 accepted pairs. Freeze a clean test set and a set with legacy table and column names.
2. **Measure the training gains.** Compare the base model, supervised fine-tuning (SFT), and GRPO on the same tasks. Use held-out execution accuracy as the primary metric. Run generated SQL in an isolated, read-only DuckDB worker and keep reference answers in a separate scorer. Log validation accuracy, reward, throughput, and GPU time.
3. **Check the browser build.** Export the model to 4-bit and run inference with WebGPU and SQL with DuckDB-WASM. Measure how much accuracy the quantized model retains, verify browser results against Python DuckDB, and record cold startup and warm p95 response times.

## Status

The SQL MVP is at the planning stage. The initial target is two weeks and under US$20 in GPU compute. The checklist defines the evidence needed for each stage, and the resource record lists the hardware, software, and costs to track. [Evaluation checklist](docs/sql-slm-mvp-checklist.md) · [Resource record](docs/sql-slm-mvp-resources.md)

The earlier hotel experiment and Macau business research are documented in the project history, which links to the existing Python training and evaluation harness. [Project history](HISTORY.md)
