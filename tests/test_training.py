"""Training-loop checks on a tiny random CPU model; no downloads or GPU needed."""

import contextlib
import copy
import importlib.util
import io
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pt_agent import cli, model as model_module, train
from pt_agent.data import pilot_rows, write_jsonl
from pt_agent.train import trim_completion
from pt_agent.trainer import Trainer

HAS_ML = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "peft", "numpy"))
PAD, EOS = 0, 1
PROMPT = [3, 4, 5]


class TrimTests(unittest.TestCase):
    def test_keeps_tokens_through_first_eos(self):
        self.assertEqual([5, 6, EOS], trim_completion([5, 6, EOS, PAD, PAD], EOS))
        self.assertEqual([5, 6, 7], trim_completion([5, 6, 7], EOS))
        self.assertEqual([EOS], trim_completion([EOS, PAD, PAD], EOS))
        # Padding with the EOS token must still leave exactly one EOS.
        self.assertEqual([5, EOS], trim_completion([5, EOS, EOS, EOS], EOS))


@unittest.skipUnless(HAS_ML, "requires the train extra")
class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from tokenizers import Tokenizer, models
        from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

        cls.torch = torch
        threads = torch.get_num_threads()
        torch.set_num_threads(1)  # Faster than thread hand-offs on a model this small.
        cls.addClassCleanup(torch.set_num_threads, threads)
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        root = cls.root = Path(cls.temp.name)
        torch.manual_seed(0)
        Qwen3ForCausalLM(Qwen3Config(
            vocab_size=12, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=2, head_dim=16, pad_token_id=PAD, eos_token_id=EOS,
        )).save_pretrained(root / "base")
        vocab = {"<pad>": PAD, "<eos>": EOS, **{f"t{i}": i for i in range(2, 12)}}
        PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="t2")), pad_token="<pad>", eos_token="<eos>",
        ).save_pretrained(root / "base")
        cls.config = {
            "_root": root,
            "model": {"id": str(root / "base"), "revision": "main", "load_in_4bit": False, "lora_dropout": 0.5},
            "data": {"train": "data/train.jsonl", "preferences": "data/preferences.jsonl"},
            "training": {
                "output_dir": "outputs", "seed": 17, "max_length": 128, "max_new_tokens": 24, "learning_rate": 0.01,
                "gradient_accumulation_steps": 2, "epochs": 1, "beta": 0.1, "simpo_gamma": 0.5,
                "grpo_samples": 4, "grpo_temperature": 1.0,
            },
        }
        adapter, tokenizer = model_module.load_model(cls.config, train=True, force_cpu=True)
        with torch.no_grad():  # LoRA starts as a no-op; make the saved policy nontrivial.
            for name, parameter in adapter.named_parameters():
                if "lora_B" in name:
                    parameter.normal_(std=0.05)
        adapter.save_pretrained(root / "outputs/sft")
        tokenizer.save_pretrained(root / "outputs/sft")
        cls.rows = [row for row in pilot_rows("eval/cases.csv") if row["expected_action"] == "call"][:12]
        write_jsonl(root / "data/train.jsonl", cls.rows)

    def load(self):
        model, _ = model_module.load_model(self.config, adapter=self.root / "outputs/sft", train=True, force_cpu=True)
        model_module.disable_dropout(model)
        return model

    def quiet(self, function, *args, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            try:
                return function(*args, **kwargs)
            finally:
                self.printed = stream.getvalue()

    def grads(self, model):
        return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    def test_padded_batch_scores_match_unpadded_full_logits(self):
        torch, model = self.torch, self.load()
        completions = [[6, 7, 8, 9, EOS], [6, EOS], [10, 11, 2]]
        logps, mask = train.completion_logprobs(model, PROMPT, completions, PAD)
        self.assertEqual([5, 2, 3], mask.sum(-1).int().tolist())
        self.assertEqual(0, logps[mask == 0].abs().sum().item())
        for row, completion in zip(logps, completions):
            ids = torch.tensor([PROMPT + completion])
            logits = model(input_ids=ids).logits[0, len(PROMPT) - 1:-1]
            expected = logits.log_softmax(-1).gather(-1, torch.tensor(completion).unsqueeze(-1)).squeeze(-1)
            torch.testing.assert_close(row[:len(completion)], expected, atol=1e-5, rtol=0)

    def test_a_trainable_mask_keeps_tool_output_out_of_the_gradient(self):
        # An agentic completion contains observation tokens the policy never produced. Masking
        # them is what stops the model being credited for the sandbox's output, so the mask must
        # actually reach the loss rather than be carried alongside it.
        torch, model = self.torch, self.load()
        completions = [[6, 7, 8, EOS], [9, 10, EOS]]
        masks = [[1, 0, 0, 1], [1, 1, 1]]
        logps, mask = train.completion_logprobs(model, PROMPT, completions, PAD, masks)
        self.assertEqual([2, 3], mask.sum(-1).int().tolist())
        self.assertEqual(0.0, logps[0][1:3].abs().sum().item())
        self.assertGreater(train.completion_logprobs(model, PROMPT, completions, PAD)[0][0][1:3].abs().sum().item(), 0)
        train.grpo_loss(logps, mask, torch.tensor([1.0, -1.0])).backward()
        self.assertTrue(self.grads(model))
        for attempt in ([[1, 0], [1, 1, 1]], [[1, 2, 0, 1], [1, 1, 1]], [[1, 0, 0, 1]]):
            with self.subTest(mask=attempt), self.assertRaises(ValueError):
                train.completion_logprobs(model, PROMPT, completions, PAD, attempt)

    def test_grpo_loss_averages_tokens_then_completions(self):
        torch = self.torch
        logps = torch.tensor([[-1.0, -3.0], [-4.0, 0.0]])
        loss = train.grpo_loss(logps, torch.tensor([[1.0, 1.0], [1.0, 0.0]]), torch.tensor([1.0, -1.0]))
        self.assertAlmostEqual(-1.0, loss.item())  # -((1 * -2) + (-1 * -4)) / 2

    def test_reloaded_adapter_checkpoints_without_changing_gradients(self):
        torch, results = self.torch, []
        for enabled in (True, False):
            model = self.load()
            self.assertTrue(model.base_model.model.is_gradient_checkpointing)
            if not enabled:
                model.base_model.model.gradient_checkpointing_disable()
            passes = []
            model.base_model.model.model.layers[0].mlp.register_forward_pre_hook(lambda *_: passes.append(1))
            logps, mask = train.completion_logprobs(model, PROMPT, [[6, 7, EOS], [8, EOS]], PAD)
            train.grpo_loss(logps, mask, torch.tensor([1.0, -1.0])).backward()
            # A checkpointed layer runs again during the backward pass.
            self.assertEqual(2 if enabled else 1, len(passes))
            results.append(self.grads(model))
        self.assertTrue(results[0])
        self.assertEqual(results[0].keys(), results[1].keys())
        for name in results[0]:
            torch.testing.assert_close(results[0][name], results[1][name])

    def test_grpo_never_trains_past_eos(self):
        scored, original = [], train.completion_logprobs

        def spy(model, prompt, completions, pad_id, masks=None):
            if self.torch.is_grad_enabled():  # Skip the frozen-reference pass.
                self.assertTrue(model.training, "checkpointing only runs in training mode")
                scored.extend(completions)
                self.assertIsNone(masks, "a single-turn rollout has no trainable mask to pass")
            return original(model, prompt, completions, pad_id, masks)

        outcomes = iter([True, False] * 24)  # Every group is mixed, so none is skipped.
        with mock.patch.object(train, "completion_logprobs", spy), \
                mock.patch.object(train, "encode_prompt", lambda *_, **__: PROMPT), \
                mock.patch.object(train, "score_prediction", lambda *_: {"pass": next(outcomes)}):
            output = self.quiet(train.train_grpo, self.config, force_cpu=True)
        self.assertEqual(48, len(scored))
        self.assertGreater(len({len(completion) for completion in scored}), 1)
        for completion in scored:
            self.assertNotIn(EOS, completion[:-1])
        metrics = json.loads((output / "run_metadata.json").read_text())["metrics"]
        self.assertEqual(sum(map(len, scored)), metrics["sampled_tokens"])
        self.assertEqual(6, metrics["optimizer_steps"])

    def test_preference_losses_follow_their_formulas(self):
        torch = self.torch
        chosen, rejected = [6, 7, 8, EOS], [9, EOS]
        (self.root / "data/preferences.jsonl").write_text(
            json.dumps({"prompt_ids": PROMPT, "chosen_ids": chosen, "rejected_ids": rejected}) + "\n")
        with torch.no_grad():
            c, r = train.completion_logprobs(self.load(), PROMPT, [chosen, rejected], PAD)[0].sum(-1)
        # Policy equals reference at the first step, so DPO starts at log 2.
        expected = {"dpo": torch.log(torch.tensor(2.0)),
                    "simpo": -torch.nn.functional.logsigmoid(0.1 * (c / 4 - r / 2) - 0.5)}
        for method, value in expected.items():
            output = train.train_preferences(self.config, method, force_cpu=True)
            metrics = json.loads((output / "run_metadata.json").read_text())["metrics"]
            self.assertAlmostEqual(value.item(), metrics["mean_preference_loss"], places=5)

    def test_evaluation_keeps_training_metadata_and_other_runs(self):
        sft, checkpoint = self.root / "outputs/sft", self.root / "outputs/sft/candidate"
        (sft / "run_metadata.json").write_text('{"metrics": {"optimizer_steps": 7}}')
        adapter, tokenizer = model_module.load_model(self.config, adapter=sft, force_cpu=True)
        adapter.save_pretrained(checkpoint)
        config = copy.deepcopy(self.config)
        config["evaluation"] = {}

        def run(*extra):
            argv = ["evaluate", "--run", "sft", "--split", "train", "--cpu", *extra]
            generated = ({"calls": [], "content": "x"}, "x", [EOS])
            with mock.patch.object(sys, "argv", argv), mock.patch.object(cli, "load_config", lambda _: config), \
                    mock.patch.object(cli, "generate_one", lambda *_: generated), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                cli.evaluate()

        run("--adapter", os.fspath(checkpoint))
        self.assertTrue((checkpoint / "metrics_train.json").exists())
        self.assertFalse((sft / "metrics_train.json").exists())
        run()
        self.assertTrue((sft / "metrics_train.json").exists())
        self.assertTrue((sft / "eval_metadata_train.json").exists())
        self.assertEqual(7, json.loads((sft / "run_metadata.json").read_text())["metrics"]["optimizer_steps"])

    # Checkpoints, schedule and logs.

    def run_method(self, method, output_dir, *, resume=False, crash_at=None, **overrides):
        """Train with short deterministic data, optionally dying at the nth backward pass."""
        config = copy.deepcopy(self.config)
        config["training"].update({"output_dir": output_dir, "save_steps": 2, "logging_steps": 1, "rollout_log_steps": 1, "epochs": 2, **overrides})
        dropout = config["training"].pop("lora_dropout", None)
        if dropout is not None:
            config["model"]["lora_dropout"] = dropout
        order = {row["id"]: index for index, row in enumerate(self.rows)}
        calls, backward = [], Trainer.backward

        def counted(trainer, loss):
            calls.append(1)
            if len(calls) == crash_at:
                raise KeyboardInterrupt
            backward(trainer, loss)

        with mock.patch.object(train, "encode_prompt", lambda _, row, **__: PROMPT + [2 + order[row["id"]] % 10] * (order[row["id"]] % 3)), \
                mock.patch.object(train, "encode_target", lambda _, row: [2 + (order[row["id"]] * 7 + i) % 10 for i in range(1 + order[row["id"]] % 4)] + [EOS]), \
                mock.patch.object(train, "score_prediction", lambda prediction, _: {"pass": len(prediction["content"]) % 2 == 0}), \
                mock.patch.object(train, "graded_reward", lambda prediction, _: 0.125 * (len(prediction["content"]) % 4)), \
                mock.patch.object(Trainer, "backward", counted):
            if method == "sft":
                return self.quiet(train.train_sft, config, force_cpu=True, resume=resume)
            if method == "grpo":
                return self.quiet(train.train_grpo, config, force_cpu=True, resume=resume)
            return self.quiet(train.train_preferences, config, method, force_cpu=True, resume=resume)

    def write_preferences(self, count=12):
        rows = [{"prompt_ids": PROMPT, "chosen_ids": [2 + i % 10, 6, EOS], "rejected_ids": [2 + (3 * i + 1) % 10, 7, 8, EOS]} for i in range(count)]
        (self.root / "data/preferences.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    def weights(self, output):
        from safetensors.torch import load_file
        return load_file(output / "adapter_model.safetensors")

    def assert_same_weights(self, first, second, **tolerance):
        first, second = self.weights(first), self.weights(second)
        self.assertEqual(first.keys(), second.keys())
        for name in first:
            self.torch.testing.assert_close(first[name], second[name], **{"atol": 0, "rtol": 0, **tolerance})

    def log(self, output, name="train_log.jsonl"):
        rows = [json.loads(line) for line in (output / name).read_text().splitlines()]
        return [{key: value for key, value in row.items() if key != "tokens_per_second"} for row in rows]

    def test_interrupted_run_resumes_to_identical_result(self):
        self.write_preferences()
        # SFT keeps dropout on, so this also covers random state in training.
        for method, extra in (("sft", {"batch_size": 2}), ("dpo", {}), ("simpo", {}), ("grpo", {})):
            with self.subTest(method):
                straight = self.run_method(method, f"straight-{method}", **extra)
                with self.assertRaises(KeyboardInterrupt):
                    self.run_method(method, f"resumed-{method}", crash_at=8, **extra)
                saved = sorted((self.root / f"resumed-{method}/{method}/checkpoints").iterdir())
                self.assertEqual(["step-2"], [path.name for path in saved])
                resumed = self.run_method(method, f"resumed-{method}", resume=True, **extra)
                self.assert_same_weights(straight, resumed)
                self.assertEqual(self.log(straight), self.log(resumed))
                if method == "grpo":
                    self.assertEqual(self.log(straight, "rollouts.jsonl"), self.log(resumed, "rollouts.jsonl"))
                metrics = [json.loads((path / "run_metadata.json").read_text())["metrics"] for path in (straight, resumed)]
                self.assertEqual(metrics[0]["optimizer_steps"], metrics[1]["optimizer_steps"])

    def test_failed_save_leaves_previous_checkpoint_usable(self):
        original, calls = self.torch.save, []

        def failing(state, path, *args, **kwargs):
            if Path(path).name == "trainer_state.pt":
                calls.append(1)
                if len(calls) == 2:
                    Path(path).write_bytes(b"partial")
                    raise KeyboardInterrupt
            return original(state, path, *args, **kwargs)

        with mock.patch.object(self.torch, "save", failing), self.assertRaises(KeyboardInterrupt):
            self.run_method("sft", "badsave")
        self.assertEqual([".step-4.tmp", "step-2"], sorted(p.name for p in (self.root / "badsave/sft/checkpoints").iterdir()))
        self.assert_same_weights(self.run_method("sft", "goodsave"), self.run_method("sft", "badsave", resume=True))

    def test_resume_refuses_a_different_experiment(self):
        with self.assertRaisesRegex(SystemExit, "Nothing to resume"):
            self.run_method("sft", "refuse", resume=True)
        self.run_method("sft", "refuse")
        with self.assertRaisesRegex(SystemExit, "earlier run"):
            self.run_method("sft", "refuse")
        with self.assertRaisesRegex(SystemExit, "training.learning_rate"):
            self.run_method("sft", "refuse", resume=True, learning_rate=0.5)
        self.run_method("sft", "refuse", resume=True, logging_steps=3)  # Output settings may change.
        data = self.root / "data/train.jsonl"
        # Explicit utf-8: the fixtures hold Portuguese and zh-TW text, and a cp950 or cp1252
        # locale on Windows would fail to read them back.
        original = data.read_text(encoding="utf-8")
        self.addCleanup(lambda: data.write_text(original, encoding="utf-8"))
        data.write_text("".join(original.splitlines(keepends=True)[:-1]), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "changed since it was saved: dataset$"):
            self.run_method("sft", "refuse", resume=True)

    def test_batch_size_is_equivalent_to_accumulation(self):
        one = self.run_method("sft", "batch1", batch_size=1, gradient_accumulation_steps=4, lora_dropout=0.0)
        four = self.run_method("sft", "batch4", batch_size=4, gradient_accumulation_steps=1, lora_dropout=0.0)
        self.assert_same_weights(one, four, atol=1e-4)
        for a, b in zip(self.log(one), self.log(four)):
            self.assertAlmostEqual(a["loss"], b["loss"], places=4)

    def test_schedule_retention_and_max_steps(self):
        # 12 examples, 2 epochs, 2 per update: 12 updates if not capped at 8.
        output = self.run_method("sft", "cosine", lr_schedule="cosine", warmup_ratio=0.25, max_steps=8, save_steps=1, save_total_limit=2)
        rates = [row["learning_rate"] for row in self.log(output)]
        self.assertEqual(8, len(rates))
        self.assertAlmostEqual(0.005, rates[0])
        self.assertAlmostEqual(0.01, rates[1])
        self.assertEqual(sorted(rates[1:], reverse=True), rates[1:])
        self.assertAlmostEqual(0.001, rates[-1])
        self.assertEqual({"step-7", "step-8"}, {path.name for path in (output / "checkpoints").iterdir()})
        with self.assertRaisesRegex(ValueError, "lr_schedule"):
            self.run_method("sft", "typo", lr_schedule="cosin")

    def test_evaluated_checkpoints_are_not_pruned(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_method("sft", "keep", crash_at=6, save_total_limit=1)
        checkpoints = self.root / "keep/sft/checkpoints"
        (checkpoints / "step-2/metrics_validation.json").write_text("{}")
        self.run_method("sft", "keep", resume=True, save_total_limit=1)
        self.assertEqual({"step-2", "step-12"}, {path.name for path in checkpoints.iterdir()})

    # Experimental GRPO options.

    def test_clipped_loss_matches_default_at_ratio_one_and_stops_past_the_clip(self):
        torch = self.torch
        mask, advantages = torch.tensor([[1.0, 1.0], [1.0, 0.0]]), torch.tensor([1.0, -1.0])
        values = torch.tensor([[-1.0, -3.0], [-4.0, 0.0]])

        def gradient(**options):
            logps = values.clone().requires_grad_()
            train.grpo_loss(logps, mask, advantages, **options).backward()
            return logps.grad

        torch.testing.assert_close(gradient(), gradient(old=values))
        # Already moved past the clip in the rewarded direction: no further push.
        past = gradient(old=values - torch.tensor([[1.0, 0.0], [-1.0, 0.0]]))
        self.assertEqual([0.0, 0.0], [past[0, 0].item(), past[1, 0].item()])
        self.assertNotEqual(0.0, past[0, 1].item())

    def test_kl_penalty_pulls_toward_the_reference(self):
        torch = self.torch
        logps = torch.tensor([[-1.0, -3.0]], requires_grad=True)
        reference = torch.tensor([[-2.0, -2.0]])
        loss = train.grpo_loss(logps, torch.ones(1, 2), torch.zeros(1), reference=reference, kl_beta=0.5)
        self.assertAlmostEqual(0.5 * ((math.exp(-1) + 1 - 1) + (math.exp(1) - 1 - 1)) / 2, loss.item(), places=6)
        loss.backward()
        self.assertGreater(logps.grad[0, 0], 0)  # Descent lowers a token above the reference...
        self.assertLess(logps.grad[0, 1], 0)  # ...and raises one below it.

    def test_kl_option_reduces_drift(self):
        free, held = (self.log(self.run_method("grpo", f"kl-{beta}", grpo_kl_beta=beta))[-1]["kl_to_reference"] for beta in (0.0, 10.0))
        self.assertLess(held, free)

    def test_rollout_reuse_saves_only_between_windows_and_resumes_exactly(self):
        options = {"grpo_update_epochs": 3, "save_steps": 2, "grpo_kl_beta": 0.1}
        straight = self.run_method("grpo", "reuse", **options)
        # Two groups per window and three passes: the ninth pass is inside the second window.
        with self.assertRaises(KeyboardInterrupt):
            self.run_method("grpo", "reuse-crash", crash_at=9, **options)
        self.assertEqual(["step-3"], [path.name for path in (self.root / "reuse-crash/grpo/checkpoints").iterdir()])
        resumed = self.run_method("grpo", "reuse-crash", resume=True, **options)
        self.assert_same_weights(straight, resumed)
        self.assertEqual(self.log(straight), self.log(resumed))
        rows = self.log(straight)
        self.assertEqual(0, len(rows) % 3)
        self.assertIsNone(rows[0]["clip_fraction"])
        self.assertTrue(all(0 <= row["clip_fraction"] <= 1 for index, row in enumerate(rows) if index % 3))
        self.assertGreater(max(row["clip_fraction"] or 0 for row in rows), 0)

    def test_max_steps_can_end_inside_a_window(self):
        output = self.run_method("grpo", "reuse-max", grpo_update_epochs=3, max_steps=4, save_steps=1)
        self.assertEqual(4, len(self.log(output)))
        resumed = self.run_method("grpo", "reuse-max", grpo_update_epochs=3, max_steps=4, save_steps=1, resume=True)
        self.assertEqual(4, json.loads((resumed / "run_metadata.json").read_text())["metrics"]["optimizer_steps"])

    def test_graded_reward_trains_on_all_wrong_groups_and_keeps_strict_reporting(self):
        # An even content length passes; force every group to fail strictly.
        with mock.patch.object(train, "parse_generated", lambda text: {"calls": [], "content": text + "x" * (len(text) % 2 == 0)}):
            strict = self.run_method("grpo", "wrong-strict", epochs=1)
            self.assertIn("made no updates", self.printed)
            graded = self.run_method("grpo", "wrong-graded", epochs=1, grpo_reward="graded")
        self.assertEqual(0, json.loads((strict / "run_metadata.json").read_text())["metrics"]["optimizer_steps"])
        rows = self.log(graded)
        self.assertGreater(len(rows), 0)
        for row in rows:
            self.assertEqual(0, row["strict_pass_rate"])
            self.assertGreater(row["mean_reward"], 0)
            self.assertEqual(0, sum(counts["mixed"] for counts in row["groups"].values()))

    def test_invalid_grpo_options_are_rejected(self):
        for options in ({"grpo_reward": "partial"}, {"grpo_kl_beta": -1}, {"grpo_update_epochs": 0}, {"grpo_clip_epsilon": 0}):
            with self.subTest(options), self.assertRaises(ValueError):
                self.run_method("grpo", "invalid", **options)

    def test_grpo_log_reports_groups_and_reference_drift(self):
        output = self.run_method("grpo", "grpolog", gradient_accumulation_steps=1)
        rows = self.log(output)
        self.assertAlmostEqual(0.0, rows[0]["kl_to_reference"], places=6)
        self.assertGreater(rows[-1]["kl_to_reference"], 0)
        metrics = json.loads((output / "run_metadata.json").read_text())["metrics"]
        self.assertEqual(24, sum(sum(counts.values()) for counts in metrics["groups_by_language"].values()))
        self.assertEqual(metrics["optimizer_steps"], sum(counts["mixed"] for counts in metrics["groups_by_language"].values()))
        for row in rows:
            self.assertEqual(1, sum(counts["mixed"] for counts in row["groups"].values()))
        self.assertEqual(4, len(self.log(output, "rollouts.jsonl")[0]["completions"]))


class ConfigTests(unittest.TestCase):
    def test_output_name_reaches_every_method(self):
        for method, function in (("sft", "train_sft"), ("dpo", "train_preferences"), ("simpo", "train_preferences"), ("grpo", "train_grpo")):
            for argv, expected in (([], method), (["--output-name", "variant"], "variant")):
                with self.subTest(method=method, name=expected), mock.patch.object(cli, function) as called, \
                        mock.patch.object(sys, "argv", ["train", *argv]), contextlib.redirect_stdout(io.StringIO()):
                    cli.train_main(method)
                self.assertEqual(expected, called.call_args.kwargs["output_name"])

    def test_every_training_option_is_used(self):
        import yaml
        source = "".join(path.read_text(encoding="utf-8") for path in Path("pt_agent").glob("*.py"))
        for key in yaml.safe_load(Path("configs/experiment.yaml").read_text(encoding="utf-8"))["training"]:
            self.assertRegex(source, rf"(cfg|config\[\"training\"\]|train_cfg)(\.get\(|\[)\"{key}\"", key)


class ChatMLTokenizer:
    """Character-exact ChatML stand-in: one token per character, so ids decode back to the text.

    Enough of a real tokenizer to exercise what the rollout loop actually depends on — that a
    re-render keeps its prefix, that the mask tracks the ids, that a tool result comes back as
    context — without a model, a download or Linux. The glue is invented; only the fact that a
    longer conversation begins with the shorter one is relied on.
    """

    def apply_chat_template(self, messages, *, tools=None, tokenize=True, add_generation_prompt=True):
        text = f"tools:{len(tools or ())}\n"
        for message in messages:
            text += f"{message['role']}\n{message['content']}\n"
        if add_generation_prompt:
            text += "assistant\n"
        return self.encode(text) if tokenize else text

    def encode(self, text, add_special_tokens=False):
        return [ord(character) for character in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(token) for token in ids)


class FakeSandbox:
    """A rollout workspace without bubblewrap, so the loop can be driven on any host."""

    def __init__(self, root: Path, stdout: str):
        self.workspace, self.stdout = root, stdout
        self.policy = type("Policy", (), {"interpreter": "/usr/bin/python3"})()
        self.executions = 0

    def resolve(self, relative):
        return self.workspace / str(relative).replace("/workspace/", "").lstrip("/")

    def run(self, command, *, timeout=None):
        from pt_agent.sandbox import ExecResult
        self.executions += 1
        return ExecResult(argv=tuple(command), returncode=0, stdout=self.stdout, stderr="")

    def run_shell(self, script, *, timeout=None):
        return self.run(["/bin/bash", "-c", script])

    def run_python(self, source, *, timeout=None):
        return self.run(["/usr/bin/python3", str(self.resolve("spec.py"))])

    def write_file(self, relative, content):
        path = self.resolve(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def read_file(self, relative, *, limit=200000):
        return self.resolve(relative).read_text(encoding="utf-8")[:limit]

    def list_files(self, relative="."):
        return [path.name for path in self.workspace.rglob("*") if path.is_file()]

    def describe(self):
        return {"backend": "fake", "network": False}


class AgenticRolloutTests(unittest.TestCase):
    """The multi-turn loop driven by a scripted policy: no torch, no bwrap, no download.

    A turn is a string and a trailing "\\x01" is this fake tokenizer's end-of-turn token, so its
    absence means the turn was cut off by the budget instead of finished by the policy. The calls
    use the `to=name` form the parser accepts, so nothing here depends on a model's markers.
    """

    CALL = 'to=run_python {"source": "print(1)"}'
    ANSWER = 'to=search_hotel {"city": "Porto", "check_in": "2027-05-12"}'
    FINISHED = "\x01"

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tokenizer = ChatMLTokenizer()
        self.case = next(row for row in pilot_rows("eval/cases.csv") if row["expected_action"] == "call")

    def rollout(self, turns, *, row=None, extra=None, obs_tokens=256, obs_chars=4000, steps=4,
                max_new=64, max_length=4096, samples=1, stdout="ok"):
        """Drive `_agent_rollout` with a policy that says exactly `turns`, one per generation."""
        row = dict(self.case, inventory=[{"city": "Porto", "available": True}]) if row is None else row
        prompt = train.rollout_prompt(self.tokenizer, row, agentic=True)
        config = {"_root": self.root, "training": {"max_length": max_length, "max_new_tokens": max_new},
                  "sandbox": {"enabled": True, "max_tool_steps": steps, "max_observation_chars": obs_chars,
                              "max_observation_tokens": obs_tokens,
                              "max_rollout_tokens": len(prompt) + extra if extra else max_length}}
        sandbox, script = FakeSandbox(self.root, stdout), list(turns)

        def scripted(model, tokenizer, ids, budget, temperature, pad_id, eos_id):
            return self.tokenizer.encode(script.pop(0)) if script else []

        @contextlib.contextmanager
        def opened(cfg, *, run_dir=None, rollout_id=None, self_check=True):
            yield sandbox

        with mock.patch.object(train.Sandbox, "open", opened), mock.patch.object(train, "_generate", scripted):
            completions, decoded, masks, stats = train._agent_rollout(
                None, self.tokenizer, row, prompt, samples, max_new, 0.8, EOS, PAD, config, self.root)
        return {"prompt": prompt, "completions": completions, "decoded": decoded, "masks": masks,
                "stats": stats, "sandbox": sandbox, "row": row, "config": config}

    def test_a_tool_result_returns_as_context_and_stays_out_of_the_gradient(self):
        # The point of the agentic branch, and none of it had ever executed: the rollout prompt and
        # the conversation re-render must be built from one tool list, or the alignment guard
        # rejects turn one and no rollout ever reaches a sandbox.
        out = self.rollout([self.CALL + self.FINISHED, self.ANSWER + self.FINISHED], stdout="ROOMS")
        completion, mask, decoded, stats = out["completions"][0], out["masks"][0], out["decoded"][0], out["stats"]
        first = len(self.tokenizer.encode(self.CALL + self.FINISHED))
        last = len(self.tokenizer.encode(self.ANSWER + self.FINISHED))
        self.assertEqual(1, stats["calls"])
        self.assertEqual(1, out["sandbox"].executions)
        self.assertEqual(len(completion), len(mask))
        self.assertEqual([1] * first, mask[:first])
        self.assertEqual([1] * last, mask[-last:])
        self.assertEqual([0] * (len(mask) - first - last), mask[first:-last])
        self.assertGreater(len(mask) - first - last, 0, "the observation and its glue have to be there to be masked")
        self.assertIn("<observation tool=run_python ok=true>", decoded)
        # Safe to index because this fake tokenizer maps one character to one token.
        self.assertEqual(0, mask[decoded.index("ROOMS")], "the sandbox's own text must not be trainable")
        self.assertTrue(stats["tools"][0]["workspace"], "the case has an inventory, so it must be mounted")

    def test_a_prompt_built_on_other_tools_is_rejected_before_any_execution(self):
        # The mirror image: a single-call prompt cannot be re-rendered as an agent conversation, and
        # the run must say so rather than train on a mask shifted by the whole tool block. This is
        # the shape the loop had before `rollout_prompt` existed, so the failure below is the one the
        # agentic branch used to hit on its very first turn.
        row = dict(self.case, inventory=[{"city": "Porto"}])
        prompt = train.rollout_prompt(self.tokenizer, row, agentic=False)
        config = {"_root": self.root, "training": {"max_length": 4096, "max_new_tokens": 64},
                  "sandbox": {"enabled": True, "max_tool_steps": 4, "max_observation_chars": 4000,
                              "max_observation_tokens": 256, "max_rollout_tokens": 4096}}
        sandbox = FakeSandbox(self.root, "ok")

        @contextlib.contextmanager
        def opened(cfg, *, run_dir=None, rollout_id=None, self_check=True):
            yield sandbox

        with mock.patch.object(train.Sandbox, "open", opened), \
                mock.patch.object(train, "_generate", lambda *_: self.tokenizer.encode(self.CALL + self.FINISHED)):
            with self.assertRaisesRegex(ValueError, "re-render disagrees"):
                train._agent_rollout(None, self.tokenizer, row, prompt, 1, 64, 0.8, EOS, PAD, config, self.root)
        self.assertEqual(0, sandbox.executions, "a rejected rollout must not execute a tool")

    def test_a_turn_cut_off_by_the_budget_is_counted_every_time(self):
        # Only the last turn used to be inspected, so a policy that never finished a call looked
        # exactly like one that did. Three unfinished calls, three truncations.
        self.assertEqual(3, self.rollout([self.CALL] * 3)["stats"]["truncated"])

    def test_a_finished_turn_is_not_counted_as_truncated(self):
        self.assertEqual(0, self.rollout([self.CALL + self.FINISHED, self.ANSWER + self.FINISHED])["stats"]["truncated"])

    def test_the_conversation_stops_at_its_token_budget(self):
        # With no ceiling the sequence grows by a turn and an observation every step, and the only
        # thing that noticed was a max_length ValueError from the middle of training.
        out = self.rollout([self.CALL + self.FINISHED] * 8, extra=240, obs_tokens=40, steps=8)
        completion, mask, stats = out["completions"][0], out["masks"][0], out["stats"]
        self.assertLess(stats["calls"], 8, "the window must end the episode before the step budget does")
        self.assertGreater(stats["capped"], 0)
        self.assertLessEqual(len(out["prompt"]) + len(completion), 240 + len(out["prompt"]))
        self.assertEqual(len(completion), len(mask))
        self.assertEqual(1, mask[-1])

    def test_an_observation_beyond_its_token_budget_is_clipped(self):
        # 4000 characters is far more than 24 tokens, and an unclipped result can push the answer
        # out of the window: the character cap bounds the log, this one bounds the gradient.
        verbose = "x" * 1500
        out = self.rollout([self.CALL + self.FINISHED, self.ANSWER + self.FINISHED], stdout=verbose, obs_tokens=24)
        self.assertIn("<observation", out["decoded"][0])
        self.assertLess(len(out["decoded"][0]), 200)
        self.assertEqual(1, out["stats"]["calls"])

    def test_a_window_smaller_than_one_turn_stops_the_run(self):
        # The alternative is a loop that emits nothing, scores nothing and records a clean run.
        with self.assertRaises(SystemExit) as caught:
            self.rollout([self.CALL + self.FINISHED], extra=10)
        self.assertIn("max_length", str(caught.exception))

    def test_a_row_without_an_inventory_mounts_no_file(self):
        out = self.rollout([self.CALL + self.FINISHED, self.ANSWER + self.FINISHED],
                           row=dict(self.case), stdout="1")
        self.assertFalse(out["stats"]["tools"][0]["workspace"])
        self.assertNotIn("inventory.json", out["sandbox"].list_files("."))


if __name__ == "__main__":
    unittest.main()
