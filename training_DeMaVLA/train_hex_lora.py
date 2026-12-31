"""Single-GPU HEX Action Expert LoRA. The legacy full-training path is unchanged."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import yaml
from training_DeMaVLA.expert_checkpoint import (
    STATS,
    load_base,
    prepare_expert,
    read_settings,
    restore_weights,
    save_checkpoint,
)
from training_DeMaVLA.lora_utils import HEADS

# Defaults also allow older dataset-only YAML files to run unchanged.
DEFAULTS = {
    "model": {
        "base": Path("../models/DeMaVLA/pretrain"),
        "qwen": Path("../models/Qwen3-VL-4B-Instruct"),
    },
    "lora": {"rank": 16, "alpha": 32.0, "dropout": 0.05},
    "training": {
        "steps": 5000,
        "batch_size": 4,
        "accumulation": 2,
        "workers": 2,
        "seed": 0,
        "lr": 1e-4,
        "head_lr": 1e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.05,
        "max_grad_norm": 1.0,
        "scheduler": "cosine",
    },
    "checkpoint": {
        "save_steps": 500,
        "save_total_limit": 1,
        "output_dir": Path("../checkpoints/demavla_hex_expert_lora"),
    },
}
# These are invariants of this training mode, not switches to full fine-tuning.
FIXED = {
    "model": {"freeze_backbone": True, "freeze_vision": True, "stop_gradient": True},
    "policy": {
        "state_dim": 14,
        "action_dim": 14,
        "relative_control": False,
        "chunk_size": 50,
    },
    "lora": {"train_action_heads": True},
    "training": {"optimizer": "adamw", "precision": "bf16"},
}


def parse_args(argv=None):
    """Resolve explicit CLI flags over YAML over the legacy defaults."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--data-cfg", type=Path, default=Path("yaml/cfg_hex_parallel.yaml")
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Show resolved settings and exit before loading weights or data",
    )
    for fields in DEFAULTS.values():
        for key, default in fields.items():
            flag = "output" if key == "output_dir" else key.replace("_", "-")
            parser.add_argument(
                f"--{flag}", type=type(default), default=argparse.SUPPRESS
            )
    args = parser.parse_args(argv)
    try:
        cfg = yaml.safe_load(args.data_cfg.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if not isinstance(cfg, dict) or not isinstance(cfg.get("dataset"), dict):
        parser.error("Expected a YAML mapping with a dataset section")
    unknown = set(cfg) - set(DEFAULTS) - set(FIXED) - {"dataset"}
    if unknown:
        parser.error(f"Unknown config sections: {unknown}")
    for section in sorted(DEFAULTS.keys() | FIXED.keys()):
        values = cfg.get(section, {})
        fields = DEFAULTS.get(section, {})
        fixed = FIXED.get(section, {})
        if not isinstance(values, dict):
            parser.error(f"{section} must be a mapping")
        unknown = set(values) - set(fields) - set(fixed)
        if unknown:
            parser.error(f"Unknown {section} settings: {unknown}")
        for key, expected in fixed.items():
            value = values.get(key, expected)
            if type(value) is not type(expected) or value != expected:
                parser.error(f"HEX expert LoRA requires {section}.{key}={expected}")
        for key, default in fields.items():
            dest = "output" if key == "output_dir" else key
            if hasattr(args, dest):
                continue
            value = values.get(key, default)
            if (
                isinstance(value, bool)
                or value is None
                or (isinstance(default, int) and isinstance(value, float))
            ):
                parser.error(f"Invalid {section}.{key}: {value}")
            try:
                setattr(args, dest, type(default)(value))
            except (ValueError, TypeError):
                parser.error(f"Invalid {section}.{key}: {value}")
    if any(isinstance(v, float) and not math.isfinite(v) for v in vars(args).values()):
        parser.error("Training parameters must be finite")
    if (
        min(
            args.steps,
            args.save_steps,
            args.batch_size,
            args.accumulation,
            args.rank,
            args.lr,
            args.head_lr,
            args.alpha,
            args.max_grad_norm,
        )
        <= 0
    ):
        parser.error(
            "Steps, batch sizes, rank, alpha, learning rates and max_grad_norm must be positive"
        )
    if args.save_total_limit < 0:
        parser.error("save_total_limit must be >= 0 (0 keeps all checkpoints)")
    if min(args.workers, args.weight_decay) < 0 or not (
        0 <= args.warmup_ratio < 1 and 0 <= args.dropout < 1
    ):
        parser.error(
            "workers and weight_decay must be nonnegative; warmup_ratio and dropout must be in [0, 1)"
        )
    if args.scheduler not in ("linear", "cosine", "constant_with_warmup"):
        parser.error("scheduler must be linear, cosine or constant_with_warmup")
    dataset = cfg["dataset"]
    if dataset.get("episodes") is not None:
        parser.error("HEX LoRA uses the full dataset; dataset.episodes must be null")
    if dataset.get("normalize_mode", "meanstd") != "meanstd":
        parser.error("HEX LoRA requires dataset.normalize_mode=meanstd")
    args.dataset_config = {"dataset": dataset, "policy": FIXED["policy"].copy()}
    return args


def effective_config(args):
    """Show the effective settings using the same sections as the input YAML."""
    result = {"data_cfg": str(args.data_cfg), **args.dataset_config}
    for section, fields in DEFAULTS.items():
        values = FIXED.get(section, {}).copy()
        for key in fields:
            value = getattr(args, "output" if key == "output_dir" else key)
            values[key] = str(value) if isinstance(value, Path) else value
        result[section] = values
    if args.resume:
        result["resume"] = str(args.resume)
    return result


def training_settings(args, frames):
    """Record effective values rather than overridden YAML defaults."""
    settings = {
        k: str(v.resolve()) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k
        not in (
            "resume",
            "output",
            "workers",
            "save_steps",
            "save_total_limit",
            "print_config",
        )
    }
    return {**settings, "frames": frames}


def resume_settings(previous):
    """Fill in values that were hardcoded in older checkpoint versions."""
    for key in ("weight_decay", "warmup_ratio", "max_grad_norm", "scheduler"):
        previous.setdefault(key, DEFAULTS["training"][key])
    data = previous["dataset_config"]
    previous["dataset_config"] = {
        "dataset": data["dataset"],
        "policy": {**FIXED["policy"], **data["policy"]},
    }
    return previous


def load_data(path: Path, cfg=None):
    """Load the single HEX dataset directly: never silently retry broken video samples."""
    from data_utils.get_dataset import make_dataset

    if cfg is None:
        cfg = yaml.safe_load(path.read_text())
    ds = cfg["dataset"]
    roots = ds["root"]
    if not isinstance(roots, list) or len(roots) != 1 or "hex_towel" not in roots[0]:
        raise ValueError("Use one dataset.root list entry containing hex_towel")
    if cfg["policy"]["chunk_size"] != 50 or ds["normalize_mode"] != "meanstd":
        raise ValueError("Expected chunk_size=50 and normalize_mode=meanstd")
    stats = Path(ds["global_stats_json"]).read_bytes()
    parsed = json.loads(stats)
    for key in ("observation.state", "action"):
        for field in ("mean", "std"):
            x = torch.tensor(parsed[key][field])
            if (
                x.shape != (14,)
                or not x.isfinite().all()
                or (field == "std" and (x < 0).any())
            ):
                raise ValueError(f"Invalid {key}.{field}")
    dataset = make_dataset(cfg)._datasets[0]
    if not len(dataset) or dataset.fps != 20:
        raise ValueError("Expected a nonempty 20 Hz dataset")
    return dataset, stats, cfg


def sample_indices(size: int, seed: int, start: int, stop: int):
    """Shuffle whole epochs with reproducible random access for resume."""
    while start < stop:
        epoch, offset = divmod(start, size)
        order = torch.randperm(
            size, generator=torch.Generator().manual_seed(seed + epoch)
        )
        count = min(stop - start, size - offset)
        yield from order[offset : offset + count].tolist()
        start += count


def prepare_batch(batch, cameras, device):
    """Keep uint8 RGB on CPU for the processor, like the server's PIL inputs."""
    from PIL import Image

    inputs = {"task": batch["task"]}
    for key in cameras:
        frames = batch[key]
        if frames.dtype != torch.uint8 or frames.shape[1:] != (3, 224, 224):
            raise ValueError(
                f"Expected uint8 CHW RGB for {key}, got {frames.dtype} {frames.shape}"
            )
        inputs[key] = [Image.fromarray(img.permute(1, 2, 0).numpy()) for img in frames]
    for key, shape in [
        ("observation.state", (32,)),
        ("action", (50, 32)),
        ("action_is_pad", (50,)),
    ]:
        if batch[key].shape[1:] != shape:
            raise ValueError(f"Unexpected {key} shape: {batch[key].shape}")
        inputs[key] = batch[key].to(device, dtype=torch.bfloat16)
    return inputs


def make_optimizer(policy, lr, head_lr, weight_decay=0.01):
    groups = {"lora": [], "heads": []}
    for name, parameter in policy.named_parameters():
        if not parameter.requires_grad:
            continue
        if ".qwen_expert.layers." in name and name.endswith((".lora_A", ".lora_B")):
            group = "lora"
        elif name.startswith(tuple(f"model.{h}." for h in HEADS)):
            group = "heads"
        else:
            raise RuntimeError(f"Unexpected trainable parameter: {name}")
        groups[group].append(parameter)
    for group, params in groups.items():
        if not params:
            raise RuntimeError(f"No trainable parameters in {group}")
        print(f"{group}: {sum(p.numel() for p in params):,} trainable parameters")
    return torch.optim.AdamW(
        [
            {"params": groups["lora"], "lr": lr},
            {"params": groups["heads"], "lr": head_lr},
        ],
        weight_decay=weight_decay,
    )


def check_gradients(policy):
    """B starts at zero, so A can legitimately have zero gradient on step one."""
    checks = {}
    for name, p in policy.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            raise RuntimeError(f"Disconnected trainable parameter: {name}")
        if name.endswith((".lora_B", ".weight")):
            checks[name] = p.grad.abs().amax()
    maxima = torch.stack(list(checks.values())).tolist()
    inactive = [k for k, v in zip(checks, maxima) if not v]
    if inactive:
        raise RuntimeError(f"Zero gradient on first update: {inactive}")


def run(args):
    if args.print_config:
        print(yaml.safe_dump(effective_config(args), sort_keys=False), end="")
        return
    from transformers import AutoProcessor, get_scheduler

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("HEX LoRA training needs one BF16-capable CUDA GPU")
    torch.manual_seed(args.seed)
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError("Use a fresh --output or resume an existing checkpoint")
    dataset, stats, cfg = load_data(args.data_cfg, args.dataset_config)
    settings = {"rank": args.rank, "alpha": args.alpha, "dropout": args.dropout}
    training = training_settings(args, len(dataset))
    if args.resume:
        previous = json.loads((args.resume / "training_config.json").read_text())
        if (
            resume_settings(previous) != training
            or settings != read_settings(args.resume)
            or stats != (args.resume / STATS).read_bytes()
        ):
            raise ValueError(
                "Resume requires the original training settings, schedule and stats"
            )
    print(
        f"Loaded {len(dataset)} frames; meanstd stats: {cfg['dataset']['global_stats_json']}"
    )
    policy = load_base(args.base.resolve(), args.qwen.resolve()).cuda()
    policy.processor = AutoProcessor.from_pretrained(str(args.qwen))
    prepare_expert(policy, settings)
    policy.train()
    optimizer = make_optimizer(policy, args.lr, args.head_lr, args.weight_decay)
    scheduler = get_scheduler(
        args.scheduler,
        optimizer,
        num_warmup_steps=int(args.steps * args.warmup_ratio),
        num_training_steps=args.steps,
    )
    start = 0
    if args.resume:
        restore_weights(args.resume, policy)
        state = torch.load(
            args.resume / "trainer_state.pt", map_location="cpu", weights_only=True
        )
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        start = state["step"]
        del state
        if start >= args.steps:
            raise ValueError("This training schedule is already complete")
    effective = args.batch_size * args.accumulation
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sample_indices(
            len(dataset), args.seed, start * effective, args.steps * effective
        ),
        num_workers=args.workers,
        generator=torch.Generator().manual_seed(args.seed),
        multiprocessing_context="spawn" if args.workers else None,
    )
    batches = iter(loader)
    trainable = [p for p in policy.parameters() if p.requires_grad]
    torch.cuda.reset_peak_memory_stats()
    for step in range(start + 1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(args.accumulation):
            batch = prepare_batch(next(batches), policy.config.image_features, "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = policy(batch)["loss"]["loss"].float() / args.accumulation
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite action loss at step {step}")
            loss.backward()
            total += loss.item()
        if step == start + 1:
            check_gradients(policy)
        norm = torch.nn.utils.clip_grad_norm_(
            trainable, args.max_grad_norm, error_if_nonfinite=True
        )
        optimizer.step()
        scheduler.step()
        if step <= 10 or step % 10 == 0 or step == args.steps:
            print(
                f"step={step}/{args.steps} loss={total:.6f} grad_norm={norm.item():.5g} "
                f"peak_allocated={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB "
                f"peak_reserved={torch.cuda.max_memory_reserved() / 2**30:.2f} GiB",
                flush=True,
            )
        if step % args.save_steps == 0 or step == args.steps:
            path = args.output / f"checkpoint-{step}"
            save_checkpoint(
                path,
                policy,
                settings,
                training,
                stats,
                {
                    "step": step,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(),
                },
                save_total_limit=args.save_total_limit,
            )
            print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    run(parse_args())
