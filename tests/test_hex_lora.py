"""CPU checks of the expert-only update boundary and native adapter format."""

import copy
import tempfile
import unittest
from pathlib import Path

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
    sample_indices,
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
