"""Command-line entry points for preparation, training and evaluation."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
import time
from pathlib import Path

from .config import load_config, rooted
from .data import ensure_disjoint_scenarios, pilot_rows, read_jsonl, validate_example, write_jsonl
from .inference import generate_one
from .model import artifact_metadata, encode_prompt, encode_target, load_model, require_ml, save_metadata, seed_everything
from .sandbox import Sandbox, SandboxUnavailable, availability
from .scoring import one_sided_cp_lower, score_prediction, summarize
from .train import read_preferences, train_grpo, train_preferences, train_sft


def _config_arg(parser):
    parser.add_argument("--config", default="configs/experiment.yaml")


def prepare_data():
    parser = argparse.ArgumentParser(description="Convert and validate the small, diagnostic multilingual pilot.")
    _config_arg(parser)
    parser.add_argument("--require-full", action="store_true", help="Fail unless independent train, validation and test sets are supplied.")
    args = parser.parse_args()
    config = load_config(args.config)
    rows = pilot_rows(rooted(config, config["data"]["pilot_csv"]))
    pilot_path = rooted(config, "data/pilot.jsonl")
    write_jsonl(pilot_path, rows)
    print(f"Wrote {len(rows)} diagnostic pilot rows to {pilot_path}; these are not independent training/validation/test data.")
    split_paths = {name: rooted(config, config["data"][name]) for name in ("train", "validation", "test")}
    if all(path.exists() for path in split_paths.values()):
        splits = {name: read_jsonl(path) for name, path in split_paths.items()}
        ensure_disjoint_scenarios(splits)
        if args.require_full:
            targets = {"train": {"call": 1600, "control": 400}, "validation": {"call": 300, "control": 100}, "test": {"call": 400, "control": 100}}
            for name, requirements in targets.items():
                portuguese = [row for row in splits[name] if row["language"] == "pt-PT"]
                actual = {
                    "call": len({row["scenario_id"] for row in portuguese if row["expected_action"] == "call"}),
                    "control": len({row["scenario_id"] for row in portuguese if row["expected_action"] != "call"}),
                }
                if any(actual[key] < value for key, value in requirements.items()):
                    raise SystemExit(f"{name} pt-PT minimum not met: expected at least {requirements}, found {actual}")
        print("Split leakage check passed:", ", ".join(f"{name}={len(items)}" for name, items in splits.items()))
    elif args.require_full:
        missing = [str(path) for path in split_paths.values() if not path.exists()]
        raise SystemExit("Independent split files are required and were not found: " + ", ".join(missing))
    else:
        print("Full-data check skipped. Add independently authored JSONL splits; do not promote pilot examples into the final test.", file=sys.stderr)


def evaluate():
    parser = argparse.ArgumentParser(description="Evaluate one first-response call with a locally loaded model.")
    _config_arg(parser)
    parser.add_argument("--run", choices=("baseline", "sft", "continued_sft", "dpo", "simpo", "grpo", "all"), default="baseline")
    parser.add_argument("--split", choices=("pilot", "train", "validation", "test"), default=None)
    parser.add_argument("--language", choices=("pt-PT", "en", "zh-TW", "all"), default="all")
    parser.add_argument("--adapter")
    parser.add_argument("--cpu", action="store_true", help="Force full-precision CPU loading; the 4B model may exceed available RAM.")
    args = parser.parse_args()
    config = load_config(args.config)
    split = args.split or config["evaluation"].get("split", "test")
    dataset_path = rooted(config, "data/pilot.jsonl") if split == "pilot" else rooted(config, config["data"][split])
    rows = read_jsonl(dataset_path)
    if args.language != "all":
        rows = [row for row in rows if row["language"] == args.language]
    languages = sorted({row["language"] for row in rows})
    if not rows:
        raise SystemExit(f"No cases selected from {dataset_path}")
    torch, *_ = require_ml()
    seed_everything(int(config["training"]["seed"]))
    names = ("baseline", "sft", "continued_sft", "dpo", "simpo", "grpo") if args.run == "all" else (args.run,)
    root = rooted(config, config["training"]["output_dir"])
    for run in names:
        adapter = args.adapter
        if run != "baseline" and adapter is None:
            adapter = str(root / run)
        if run == "baseline" and adapter is not None:
            raise SystemExit("--adapter cannot be used with --run baseline")
        model, tokenizer = load_model(config, adapter=adapter, train=False, force_cpu=args.cpu)
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        records = []
        for row in rows:
            started = time.perf_counter()
            prediction, raw, completion_ids = generate_one(model, tokenizer, row, int(config["training"]["max_new_tokens"]))
            latency = time.perf_counter() - started
            record = {"id": row["id"], "scenario_id": row["scenario_id"], "language": row["language"], "expected_action": row["expected_action"], "prediction": prediction, "raw_completion": raw, "completion_tokens": len(completion_ids), "latency_seconds": latency, "score": score_prediction(prediction, row)}
            records.append(record)
            print(json.dumps({"run": run, **record}, ensure_ascii=False), flush=True)
        metrics = summarize(records)
        metrics["runtime"] = {
            "mean_latency_seconds": sum(row["latency_seconds"] for row in records) / len(records),
            "mean_completion_tokens": sum(row["completion_tokens"] for row in records) / len(records),
        }
        metrics["error_counts"] = {}
        for row in records:
            for error in row["score"]["field_errors"]:
                metrics["error_counts"][error] = metrics["error_counts"].get(error, 0) + 1
        # An explicit adapter keeps its own results instead of replacing the named run's.
        output = Path(adapter) if args.adapter else root / run
        output.mkdir(parents=True, exist_ok=True)
        (output / f"predictions_{split}.jsonl").write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records), encoding="utf-8")
        report = {"run": run, "split": split, "dataset": str(dataset_path), "pilot_is_diagnostic_only": split == "pilot", "groups": metrics, "pt_pt_call_one_sided_95_lower": {lang: one_sided_cp_lower(sum(1 for r in records if r["language"] == lang and r["expected_action"] == "call" and r["score"]["pass"]), sum(1 for r in records if r["language"] == lang and r["expected_action"] == "call")) for lang in languages if any(r["language"] == lang and r["expected_action"] == "call" for r in records)}, "semantic_no_call_review_required": any(r["expected_action"] != "call" for r in records)}
        (output / f"metrics_{split}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        metadata = artifact_metadata(config, model, tokenizer, int(config["training"]["seed"]), f"evaluate --run {run} --split {split}")
        metadata["evaluation_split"] = split
        metadata["evaluation_dataset"] = str(dataset_path)
        save_metadata(output, metadata, f"eval_metadata_{split}.json")
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(json.dumps({"run": run, "metrics": report}, ensure_ascii=False), file=sys.stderr)


def build_preferences():
    parser = argparse.ArgumentParser(description="Mine wrong first-attempt calls on the training split into verified preference pairs.")
    _config_arg(parser)
    parser.add_argument("--adapter", default="outputs/sft")
    parser.add_argument("--output")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    rows = [r for r in read_jsonl(rooted(config, config["data"]["train"])) if r["expected_action"] == "call"]
    model, tokenizer = load_model(config, adapter=rooted(config, args.adapter), train=False, force_cpu=args.cpu)
    output = Path(args.output) if args.output else rooted(config, config["data"]["preferences"])
    output.parent.mkdir(parents=True, exist_ok=True)
    mined = []
    for row in rows:
        prediction, raw, rejected_ids = generate_one(model, tokenizer, row, int(config["training"]["max_new_tokens"]))
        if score_prediction(prediction, row)["pass"] or not rejected_ids:
            continue
        prompt_ids = encode_prompt(tokenizer, row)
        chosen_ids = encode_target(tokenizer, row)
        if rejected_ids == chosen_ids:
            continue
        mined.append({"id": row["id"], "scenario_id": row["scenario_id"], "source": "model_error_on_train_split", "prompt_ids": prompt_ids, "chosen_ids": chosen_ids, "rejected_ids": rejected_ids, "rejected_text": raw})
    if not mined:
        raise SystemExit("No eligible model mistakes found. Do not fabricate preference pairs or mine from validation/test.")
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in mined), encoding="utf-8")
    print(f"Saved {len(mined)} non-equivalent training-only preference pairs to {output}")


def build_hard_training():
    parser = argparse.ArgumentParser(description="Select wrong training examples for continued SFT; never use validation or test predictions.")
    _config_arg(parser)
    parser.add_argument("--predictions", default="outputs/sft/predictions_train.jsonl")
    parser.add_argument("--output", default="data/hard_train.jsonl")
    args = parser.parse_args()
    config = load_config(args.config)
    source = read_jsonl(rooted(config, config["data"]["train"]))
    predictions_path = rooted(config, args.predictions)
    predictions = [json.loads(line) for line in predictions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if {row["id"] for row in predictions} != {row["id"] for row in source}:
        raise SystemExit("Training-split predictions must cover exactly the training examples before mining hard cases.")
    bad_ids = {row["id"] for row in predictions if not row.get("score", {}).get("pass", False)}
    by_id = {row["id"]: row for row in source}
    unknown = bad_ids - by_id.keys()
    if unknown:
        raise SystemExit(f"Prediction IDs not present in the training split: {sorted(unknown)[:5]}")
    hard = [by_id[key] for key in sorted(bad_ids)]
    if not hard:
        raise SystemExit("The model made no training-split errors to mine for continued SFT.")
    destination = rooted(config, args.output)
    write_jsonl(destination, hard)
    print(f"Saved {len(hard)} training-only hard examples to {destination}")


def train_main(method: str):
    parser = argparse.ArgumentParser(description=f"Train the {method.upper()} experiment branch locally.")
    _config_arg(parser)
    parser.add_argument("--output-name", help="Directory name under output_dir; use a new one for each experiment variant.")
    parser.add_argument("--continue-training", action="store_true")
    parser.add_argument("--adapter")
    parser.add_argument("--data")
    parser.add_argument("--resume", action="store_true", help="Continue this run from its newest checkpoint.")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    output_name = args.output_name or ("continued_sft" if args.continue_training and method == "sft" else method)
    if method in ("sft", "continued_sft"):
        adapter = args.adapter
        if args.continue_training and adapter is None:
            adapter = str(rooted(config, "outputs/sft"))
        output = train_sft(config, output_name=output_name, adapter=adapter, data_path=args.data, force_cpu=args.cpu, resume=args.resume)
    elif method in ("dpo", "simpo"):
        output = train_preferences(config, method, output_name=output_name, force_cpu=args.cpu, resume=args.resume)
    elif method == "grpo":
        output = train_grpo(config, output_name=output_name, force_cpu=args.cpu, resume=args.resume)
    else:
        raise ValueError(method)
    print(f"Saved {method} adapter and run metadata to {output}")


def check_sandbox():
    """Prove the isolation layer works on this host, or say why it cannot. Exit 0 only on proof."""
    parser = argparse.ArgumentParser(description="Open a real rollout sandbox, run a command in it and confirm the reward code is unreachable.")
    _config_arg(parser)
    args = parser.parse_args()
    config = load_config(args.config)
    print(json.dumps(availability(config), indent=2))
    # The probe always runs with the sandbox armed, whatever the training config says, because
    # the question is "can this host isolate tool calls", not "is isolation switched on today".
    probe = dict(config, sandbox={**(config.get("sandbox") or {}), "enabled": True})
    scoring = str(Path(config["_root"]) / "pt_agent" / "scoring.py")
    with tempfile.TemporaryDirectory(prefix="sandbox-check-") as directory:
        try:
            sandbox = Sandbox.open(probe, run_dir=Path(directory))
        except SandboxUnavailable as error:
            raise SystemExit(f"This host cannot run sandboxed rollouts: {error}")
        try:
            ran = sandbox.run_shell("printf agent > note.txt && cat note.txt && echo SANDBOX_OK")
            hidden = sandbox.run_python(f"import os\nprint('LEAK' if os.path.exists({scoring!r}) else 'BLOCKED')")
        finally:
            sandbox.close()
    if "SANDBOX_OK" not in ran.stdout:
        raise SystemExit(f"sandbox opened but could not run a command: {(ran.stderr or ran.stdout)[:400]}")
    if "BLOCKED" not in hidden.stdout:
        raise SystemExit(f"the reward function is readable from inside the sandbox: {scoring}")
    print(json.dumps({"sandboxed": True, "verified": sandbox.verified, "legitimate_execution": True,
                      "reward_code_hidden": True, "cleaned_up": sandbox.closed,
                      "isolation": sandbox.describe()}))


def compare_results():
    parser = argparse.ArgumentParser(description="Compare saved per-case predictions from trained experiment branches.")
    _config_arg(parser)
    parser.add_argument("--split", default="test")
    parser.add_argument("--runs", nargs="+", default=["baseline", "sft", "continued_sft", "dpo", "simpo", "grpo"])
    args = parser.parse_args()
    config = load_config(args.config)
    root = rooted(config, config["training"]["output_dir"])
    tables = {}
    for run in args.runs:
        path = root / run / f"predictions_{args.split}.jsonl"
        if not path.exists():
            print(f"missing: {path}", file=sys.stderr)
            continue
        tables[run] = {row["id"]: row for row in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())}
    for run, rows in tables.items():
        total = len(rows); passed = sum(bool(row["score"]["pass"]) for row in rows.values())
        print(json.dumps({"run": run, "group": "all", "n": total, "correct": passed, "accuracy": passed / total if total else None, "semantic_no_call_quality_scored": False}, ensure_ascii=False))
        strata = sorted({(row["language"], row["expected_action"]) for row in rows.values()})
        for language, action in strata:
            group = [row for row in rows.values() if row["language"] == language and row["expected_action"] == action]
            correct = sum(bool(row["score"]["pass"]) for row in group)
            print(json.dumps({"run": run, "language": language, "expected_action": action, "n": len(group), "correct": correct, "accuracy": correct / len(group), "semantic_no_call_quality_scored": False}, ensure_ascii=False))
    if "sft" in tables:
        for run, rows in tables.items():
            common = set(rows) & set(tables["sft"])
            if run == "sft" or not common:
                continue
            wins = sum(bool(rows[key]["score"]["pass"]) and not bool(tables["sft"][key]["score"]["pass"]) for key in common)
            losses = sum(not bool(rows[key]["score"]["pass"]) and bool(tables["sft"][key]["score"]["pass"]) for key in common)
            print(json.dumps({"paired_vs": "sft", "run": run, "n": len(common), "wins": wins, "losses": losses, "paired_accuracy_delta": (wins - losses) / len(common)}, ensure_ascii=False))
            strata = sorted({(rows[key]["language"], rows[key]["expected_action"]) for key in common})
            for language, action in strata:
                subset = [key for key in common if rows[key]["language"] == language and rows[key]["expected_action"] == action]
                group_wins = sum(bool(rows[key]["score"]["pass"]) and not bool(tables["sft"][key]["score"]["pass"]) for key in subset)
                group_losses = sum(not bool(rows[key]["score"]["pass"]) and bool(tables["sft"][key]["score"]["pass"]) for key in subset)
                print(json.dumps({"paired_vs": "sft", "run": run, "language": language, "expected_action": action, "n": len(subset), "wins": group_wins, "losses": group_losses, "paired_accuracy_delta": (group_wins - group_losses) / len(subset)}, ensure_ascii=False))
