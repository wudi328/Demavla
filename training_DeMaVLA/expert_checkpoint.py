"""Load HEX base policies and persist only expert LoRA, heads and training state."""

from __future__ import annotations

import json
import re
import shutil
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

from training_DeMaVLA.lora_utils import (
    adapter_state_dict,
    inject_expert_lora,
    load_adapter_state_dict,
)

STATS = "hex_towel_stats.json"
FORMAT = "demavla-expert-lora-v1"


def load_base(base: Path, qwen: Path):
    """Use the same policy and BF16 base weights as the RPent inference process."""
    from data_utils.constants import TASK_CONFIGS
    from models.DeMaVLA.configuration_DeMaVLA import DeMaVLAConfig
    from models.DeMaVLA.modeling_DeMaVLA import DeMaVLAPolicy

    cfg = DeMaVLAConfig.from_pretrained(str(base))
    if (cfg.action_dim, cfg.state_dim, cfg.chunk_size, cfg.n_action_steps) != (
        14,
        14,
        50,
        50,
    ):
        raise ValueError(
            "Expected a joint14, 50-step pretrain checkpoint, not RoboTwin"
        )
    cfg.image_features = [
        f"observation.images.{c}" for c in TASK_CONFIGS["hex_towel"]["camera_names"]
    ]
    cfg.resize_imgs_with_padding = (224, 224)
    options = {
        "qwen_model_path": str(qwen),
        "freeze_vision_encoder": True,
        "train_expert_only": True,
        "stop_gradient": True,
    }
    for key, value in options.items():
        setattr(cfg, key, value)
        nested = cfg.qwen_with_expert_config
        if isinstance(nested, dict):
            nested[key] = value
        else:
            setattr(nested, key, value)
    policy, info = DeMaVLAPolicy.from_pretrained(
        str(base), config=cfg, dtype=torch.bfloat16, output_loading_info=True
    )
    missing = [
        name for name in info["missing_keys"] if not name.endswith("lm_head.weight")
    ]
    if missing or info["mismatched_keys"]:
        raise ValueError(
            f"Incomplete base checkpoint: {missing}, {info['mismatched_keys']}"
        )
    policy.set_normalize(None)
    return policy


def prepare_expert(policy, settings: dict) -> None:
    """Activate LoRA only after the unmodified pretrained weights have loaded."""
    names = inject_expert_lora(policy, **settings)
    if len(names) != 126:
        raise ValueError(f"Expected 18 x 7 expert targets, got {len(names)}")
    print(f"Expert LoRA: {len(names)} projections; VLM and expert base frozen")


def _rotate_checkpoints(latest: Path, limit: int) -> None:
    """Keep the just-published checkpoint and up to limit-1 older native saves."""
    match = re.fullmatch(r"checkpoint-([0-9]+)", latest.name)
    if not limit or not match:
        return
    step = int(match[1])
    older = []
    for path in latest.parent.glob("checkpoint-*"):
        candidate = re.fullmatch(r"checkpoint-([0-9]+)", path.name)
        if not candidate or int(candidate[1]) >= step:
            continue
        if path.is_symlink() or not path.is_dir():
            continue
        # Do not treat unrelated output or incomplete copies as native saves.
        if not all(
            (path / name).is_file()
            for name in (
                "adapter_model.safetensors",
                "action_heads.safetensors",
                "training_config.json",
                "trainer_state.pt",
                STATS,
            )
        ):
            continue
        try:
            read_settings(path)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        older.append((int(candidate[1]), path))
    for _, path in sorted(older, reverse=True)[limit - 1 :]:
        try:
            shutil.rmtree(path)
        except OSError as exc:
            warnings.warn(
                f"Could not remove old checkpoint {path}: {exc}", stacklevel=2
            )
        else:
            print(f"Removed old checkpoint {path}", flush=True)


def save_checkpoint(
    directory: Path,
    policy,
    settings: dict,
    training: dict,
    stats: bytes,
    state: dict,
    *,
    save_total_limit: int = 0,
) -> None:
    """Publish a complete checkpoint atomically before pruning any older saves."""
    if save_total_limit < 0:
        raise ValueError("save_total_limit must be non-negative")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as tmp:
        out = Path(tmp) / "checkpoint"
        out.mkdir()
        params = adapter_state_dict(policy)
        for adapter, filename in [(True, "adapter_model"), (False, "action_heads")]:
            tensors = {k: v for k, v in params.items() if (".lora_" in k) == adapter}
            save_file(tensors, out / f"{filename}.safetensors")
        (out / "adapter_config.json").write_text(
            json.dumps({"format": FORMAT, **settings}, indent=2)
        )
        (out / "training_config.json").write_text(json.dumps(training, indent=2))
        (out / STATS).write_bytes(stats)
        torch.save(state, out / "trainer_state.pt")
        out.rename(directory)
    _rotate_checkpoints(directory, save_total_limit)


def read_settings(directory: Path) -> dict:
    settings = json.loads((directory / "adapter_config.json").read_text())
    if settings.pop("format") != FORMAT:
        raise ValueError("Expected a native DeMaVLA expert adapter")
    return settings


def restore_weights(directory: Path, policy) -> None:
    """Load both adapter matrices and projection heads with exact key/shape checks."""
    params = load_file(directory / "adapter_model.safetensors")
    params.update(load_file(directory / "action_heads.safetensors"))
    load_adapter_state_dict(policy, params)
