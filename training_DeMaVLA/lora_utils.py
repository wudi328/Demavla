# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at https://www.apache.org/licenses/LICENSE-2.0

"""Small, dependency-free LoRA wrappers for the custom DeMaVLA expert path."""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import nn

HEADS = (
    "state_proj",
    "action_in_proj",
    "action_out_proj",
    "action_time_mlp_in",
    "action_time_mlp_out",
)
TARGETS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


class LoRALinear(nn.Module):
    """Keep an existing Linear frozen and add a trainable low-rank residual."""

    def __init__(
        self,
        base_layer: nn.Linear,
        *,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if rank < 1 or not 0 < alpha < math.inf or not 0.0 <= dropout < 1.0:
            raise ValueError("LoRA rank/alpha must be positive and dropout in [0, 1)")
        self.base_layer = base_layer
        for parameter in self.base_layer.parameters():
            parameter.requires_grad_(False)
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.scaling = alpha / rank
        self.lora_dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(
            torch.empty(
                rank,
                self.in_features,
                device=base_layer.weight.device,
                dtype=torch.float32,
            )
        )
        self.lora_B = nn.Parameter(
            torch.zeros(
                self.out_features,
                rank,
                device=base_layer.weight.device,
                dtype=torch.float32,
            )
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self) -> nn.Parameter:
        """Expose the wrapped Linear weight for custom Qwen attention code."""
        return self.base_layer.weight

    @property
    def bias(self) -> nn.Parameter | None:
        return self.base_layer.bias

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base = self.base_layer(inputs)
        x = self.lora_dropout(inputs).to(self.lora_A.dtype)
        residual = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return base + (residual * self.scaling).to(base.dtype)

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        """Fold the trained low-rank update into and return the base Linear."""
        weight = self.base_layer.weight
        weight.copy_(
            torch.addmm(weight.float(), self.lora_B, self.lora_A, alpha=self.scaling)
        )
        return self.base_layer


def _targets(policy: nn.Module):
    """Visit exactly seven projections per expert block, never the VLM."""
    layers = policy.model.qwen_with_expert.qwen_expert.layers
    for index, layer in enumerate(layers):
        for target in TARGETS:
            parent, name = target.split(".")
            yield index, target, getattr(layer, parent), name


def inject_expert_lora(
    policy: nn.Module,
    *,
    rank: int = 16,
    alpha: float = 32,
    dropout: float = 0.05,
) -> list[str]:
    """Freeze the Qwen backbone/expert and LoRA-wrap only Action Expert linears."""
    policy.requires_grad_(False)
    replaced = []
    for index, target, parent, name in _targets(policy):
        module = getattr(parent, name)
        if not isinstance(module, nn.Linear):
            raise TypeError(f"Expected Linear at expert.layers.{index}.{target}")
        setattr(
            parent, name, LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout)
        )
        replaced.append(f"model.qwen_with_expert.qwen_expert.layers.{index}.{target}")
    for name in HEADS:
        getattr(policy.model, name).float().requires_grad_(True)
    if not replaced:
        raise RuntimeError("No Action Expert Linear layers matched LoRA targets")
    return replaced


def adapter_state_dict(policy: nn.Module) -> dict[str, torch.Tensor]:
    """Return only Expert LoRA matrices and the trainable action projection heads."""
    return {
        name: value.detach().cpu().contiguous()
        for name, value in policy.named_parameters()
        if value.requires_grad
    }


def load_adapter_state_dict(
    policy: nn.Module, state: Mapping[str, torch.Tensor]
) -> None:
    """Copy a saved adapter/head state into an already-injected policy."""
    current = {k: p for k, p in policy.named_parameters() if p.requires_grad}
    if set(current) != set(state):
        missing = set(current) - set(state)
        extra = set(state) - set(current)
        raise ValueError(
            f"Adapter keys differ; missing={sorted(missing)}, extra={sorted(extra)}"
        )
    with torch.no_grad():
        for name, value in state.items():
            target = current[name]
            if target.shape != value.shape:
                raise ValueError(
                    f"Shape mismatch for {name}: {target.shape} vs {value.shape}"
                )
            target.copy_(value.to(device=target.device, dtype=target.dtype))


def merge_expert_lora(policy: nn.Module) -> int:
    """Merge every Expert LoRA update in place and return the merged layer count."""
    count = 0
    for _, _, parent, name in _targets(policy):
        module = getattr(parent, name)
        if not isinstance(module, LoRALinear):
            raise TypeError("Missing LoRA projection; was the model already merged?")
        setattr(parent, name, module.merge())
        count += 1
    return count
