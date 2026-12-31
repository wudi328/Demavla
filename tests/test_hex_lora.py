"""CPU checks of the expert-only update boundary and native adapter format."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from training_DeMaVLA.expert_checkpoint import (
    prepare_expert,
    read_settings,
    restore_weights,
    save_checkpoint,
)
from training_DeMaVLA.lora_utils import HEADS, TARGETS, merge_expert_lora
from training_DeMaVLA.train_hex_lora import (
    check_gradients,
    make_optimizer,
    parse_args,
    resume_settings,
    sample_indices,
    training_settings,
)


def tiny_policy():
    policy = nn.Module()
    model = policy.model = nn.Module()
    for name in HEADS:
        setattr(model, name, nn.Linear(4, 4))
    joint = model.qwen_with_expert = nn.Module()
    block = nn.Module()
    block.self_attn = nn.Module()
    block.mlp = nn.Module()
    for target in TARGETS:
        parent, name = target.split(".")
        setattr(getattr(block, parent), name, nn.Linear(4, 4))
    joint.qwen_vl = copy.deepcopy(block)
    joint.qwen_expert = nn.Module()
    joint.qwen_expert.layers = nn.ModuleList(copy.deepcopy(block) for _ in range(18))
    return policy


def predict(policy, x):
    model = policy.model
    layers = model.qwen_with_expert.qwen_expert.layers
    outputs = [layer.get_submodule(t)(x) for layer in layers for t in TARGETS]
    outputs.extend(getattr(model, name)(x) for name in HEADS)
    return torch.stack(outputs)


class TestHexConfig(unittest.TestCase):
    def parse(self, text, *flags):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.yaml"
            path.write_text(
                "dataset: {root: [hex_towel]}\npolicy: {chunk_size: 50}\n" + text
            )
            return parse_args(["--data-cfg", str(path), *flags])

    def test_cli_over_yaml_over_defaults(self):
        args = self.parse(
            "model: {base: my-base, qwen: my-qwen}\n"
            "training: {steps: 45, lr: 2e-4, workers: 0, scheduler: linear, weight_decay: 0.03}\n"
            "lora: {rank: 8}\ncheckpoint: {output_dir: out, save_steps: 3}",
            "--steps",
            "7",
            "--qwen",
            "override",
        )
        self.assertEqual(
            (args.base, args.qwen, args.output),
            (Path("my-base"), Path("override"), Path("out")),
        )
        self.assertEqual(
            (args.steps, args.lr, args.workers, args.scheduler), (7, 2e-4, 0, "linear")
        )
        self.assertEqual((args.rank, args.save_steps, args.batch_size), (8, 3, 4))
        self.assertEqual(args.weight_decay, 0.03)

    def test_retention_precedence(self):
        config = "checkpoint: {save_total_limit: 3}"
        self.assertEqual(self.parse("").save_total_limit, 1)
        self.assertEqual(self.parse(config).save_total_limit, 3)
        self.assertEqual(
            self.parse(config, "--save-total-limit", "0").save_total_limit, 0
        )

    def test_invalid_values(self):
        from contextlib import redirect_stderr
        from io import StringIO

        for invalid in [
            "training: {batch_size: 0}",
            "training: {warmup_ratio: 2}",
            "lora: {rank: 1.5}",
            "model: {freeze_backbone: false}",
            "training: {lr: .nan}",
            "training: {batc_size: 7}",
            "checkpoint: {save_total_limit: -1}",
        ]:
            with (
                self.subTest(invalid=invalid),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.parse(invalid)

    def test_legacy_resume(self):
        args = self.parse("")
        settings = training_settings(args, 123)
        old = copy.deepcopy(settings)
        for key in ("scheduler", "weight_decay", "max_grad_norm", "warmup_ratio"):
            del old[key]
        old["dataset_config"]["policy"] = {"chunk_size": 50}
        self.assertEqual(resume_settings(old), settings)
        args.workers = 0
        args.save_steps = 1
        args.save_total_limit = 0
        self.assertEqual(training_settings(args, 123), settings)
        args.warmup_ratio = 0.3
        self.assertNotEqual(training_settings(args, 123), settings)


class TestCheckpointRetention(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.policy = tiny_policy()
        prepare_expert(self.policy, {"rank": 2})

    def save(self, step, limit):
        path = self.root / f"checkpoint-{step}"
        save_checkpoint(
            path,
            self.policy,
            {"rank": 2},
            {},
            b"{}",
            {"step": step},
            save_total_limit=limit,
        )
        return path

    def test_rotation_by_step_and_scope(self):
        first = self.save(9, 0)
        second = self.save(10, 0)
        self.assertTrue(first.is_dir())
        third = self.save(100, 2)
        self.assertFalse(first.exists())
        self.assertTrue(second.is_dir())
        unrelated = self.root / "checkpoint-1"
        unrelated.mkdir()
        link = self.root / "checkpoint-2"
        link.symlink_to(third, target_is_directory=True)
        latest = self.save(101, 1)
        self.assertFalse(second.exists())
        self.assertFalse(third.exists())
        self.assertTrue(unrelated.is_dir())
        self.assertTrue(link.is_symlink())
        restore_weights(latest, self.policy)
        self.assertTrue((latest / "trainer_state.pt").is_file())

    def test_failed_save_preserves_last_checkpoint(self):
        first = self.save(1, 1)
        with (
            patch("torch.save", side_effect=OSError("disk full")),
            self.assertRaises(OSError),
        ):
            self.save(2, 1)
        self.assertEqual(list(self.root.iterdir()), [first])
        restore_weights(first, self.policy)


class TestExpertLoRA(unittest.TestCase):
    def test_update_reload_and_merge(self):
        torch.manual_seed(123)
        base = tiny_policy()
        policy = copy.deepcopy(base)
        x = torch.randn(8, 4)
        settings = {"rank": 2, "alpha": 4, "dropout": 0.0}
        prepare_expert(policy, settings)
        torch.testing.assert_close(predict(policy, x), predict(base, x))
        frozen = {
            n: p.clone() for n, p in policy.named_parameters() if not p.requires_grad
        }
        opt = make_optimizer(policy, 0.001, 0.0001)
        self.assertEqual([group["lr"] for group in opt.param_groups], [0.001, 0.0001])
        for _ in range(2):
            opt.zero_grad()
            predict(policy, x).square().mean().backward()
            check_gradients(policy)
            opt.step()
        for name, p in policy.named_parameters():
            if name in frozen:
                self.assertIsNone(p.grad)
                self.assertTrue(torch.equal(p, frozen[name]))
            else:
                self.assertNotIn("qwen_vl", name)
                self.assertGreater(p.grad.abs().max().item(), 0)
        expected = predict(policy, x)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint-2"
            save_checkpoint(path, policy, settings, {}, b"{}", {"step": 2})
            prepare_expert(base, read_settings(path))
            restore_weights(path, base)
        torch.testing.assert_close(predict(base, x), expected)
        self.assertEqual(merge_expert_lora(base), 126)
        self.assertFalse(any("lora" in n for n in base.state_dict()))
        torch.testing.assert_close(predict(base, x), expected)

    def test_resume_order(self):
        order = list(sample_indices(11, 42, 0, 40))
        self.assertEqual(sorted(order[:11]), list(range(11)))
        self.assertEqual(order[14:], list(sample_indices(11, 42, 14, 40)))
