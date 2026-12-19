# Experiment data

The checked-in `eval/cases.csv` is a 30-scenario diagnostic pilot (20 searches and 10 no-call controls), translated into pt-PT, English and Traditional Chinese. `scripts/prepare_data.py` converts it to `data/pilot.jsonl`. It is too small, and translations are not independent scenarios; it is not the training corpus or the final test.

Provide independently authored and reviewed JSONL files at the paths in `configs/experiment.yaml` before training:

- `train.jsonl`: target starting point 1,600 complete searches plus 400 controls.
- `validation.jsonl`: target 300 searches plus 100 controls.
- `test.jsonl`: target 400 unseen pt-PT searches plus 100 separately sampled controls. Keep translations and paraphrases in the same scenario split. Do not inspect this set for model selection.

Each line uses the schema documented in `eval/README.md`. Every row needs a stable `scenario_id`; all three split files must have disjoint scenario IDs. The scripts validate dates, actions, types, tool arguments and split leakage. Store authorship, native-speaker review and provenance with the dataset release before making an accuracy claim. Synthetic/template-expanded rows can aid training but cannot count as independent final-test evidence.

Preference data is generated from actual errors on training prompts only. Never fill missing corpus sizes with copied pilot rows or mine preferences from validation/test.
