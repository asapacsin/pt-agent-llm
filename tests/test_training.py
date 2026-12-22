"""Training-loop checks on a tiny random CPU model; no downloads or GPU needed."""

import contextlib
import copy
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pt_agent import cli, model as model_module, train
from pt_agent.data import pilot_rows, write_jsonl
from pt_agent.train import trim_completion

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

        def spy(model, prompt, completions, pad_id):
            self.assertTrue(model.training, "checkpointing only runs in training mode")
            scored.extend(completions)
            return original(model, prompt, completions, pad_id)

        outcomes = iter([True, False] * 24)  # Every group is mixed, so none is skipped.
        with mock.patch.object(train, "completion_logprobs", spy), \
                mock.patch.object(train, "encode_prompt", lambda *_: PROMPT), \
                mock.patch.object(train, "score_prediction", lambda *_: {"pass": next(outcomes)}):
            output = train.train_grpo(self.config, force_cpu=True)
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


if __name__ == "__main__":
    unittest.main()
