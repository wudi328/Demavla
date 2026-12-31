"""Export a native HEX adapter as a standalone BF16 DeMaVLA checkpoint."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from training_DeMaVLA.expert_checkpoint import (
    STATS,
    load_base,
    prepare_expert,
    read_settings,
    restore_weights,
)
from training_DeMaVLA.lora_utils import merge_expert_lora


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--qwen", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    cfg = json.loads((args.checkpoint / "training_config.json").read_text())
    policy = load_base(
        (args.base or Path(cfg["base"])).resolve(),
        (args.qwen or Path(cfg["qwen"])).resolve(),
    )
    prepare_expert(policy, read_settings(args.checkpoint))
    restore_weights(args.checkpoint, policy)
    policy.eval()
    count = merge_expert_lora(policy)
    policy.to(dtype=torch.bfloat16)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staging = Path(tmp) / "merged"
        policy.save_pretrained(staging, safe_serialization=True, max_shard_size="5GB")
        shutil.copyfile(args.checkpoint / STATS, staging / STATS)
        staging.rename(args.output)
    print(f"Merged {count} projections and five action heads into {args.output}")


if __name__ == "__main__":
    main()
