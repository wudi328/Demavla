import os
import torch
import torch.nn as nn
from transformers import AutoModel

from data_utils.constants import RESET, RED

local_rank = int(os.environ.get("LOCAL_RANK", 0))

def rank0_print(*args):
    if local_rank == 0:
        print(*args)

def return_config_class_by_name(name):
    if name != 'DeMaVLA':
        raise ValueError(f'Unknown model class {name}')
    import models.DeMaVLA.modeling_DeMaVLA  
    from models.DeMaVLA.configuration_DeMaVLA import DeMaVLAConfig
    return DeMaVLAConfig

def load_vla_model(model_init_kwargs, device='cpu', data_stats=None):
    vla_model_name = model_init_kwargs.get('vla_model_name', 'DeMaVLA')
    
    cfg_class = return_config_class_by_name(vla_model_name)
    cfg = cfg_class(**model_init_kwargs)
    
    policy = AutoModel.from_config(cfg)
    
    policy.set_normalize(data_stats)

    pretrained_path = getattr(cfg, 'pretrained_path', None)
    
    pretrained_vla_path = getattr(cfg, 'pretrain_vla_path', None)
    if pretrained_vla_path is not None:
        pretrained_path = pretrained_vla_path
    
    if pretrained_path is not None and os.path.isdir(pretrained_path):

        if "Qwen" not in pretrained_path:
            rank0_print(f"Current model: {RED}{vla_model_name}{RESET}. Loading finetuned weights from {RED}{pretrained_path}{RESET}")
            from safetensors.torch import load_file
            
            files = [f for f in os.listdir(pretrained_path) if f.endswith("safetensors")]
            if files:
                all_weights = {}
                for file in files:
                    _weights = load_file(os.path.join(pretrained_path, file))
                    all_weights.update(_weights)
                    
                policy.load_state_dict(all_weights, strict=False)
            else:
                bin_files = [f for f in os.listdir(pretrained_path) if f.endswith(".bin") or f.endswith(".pth")]
                if bin_files:
                    state_dict = torch.load(os.path.join(pretrained_path, bin_files[0]), map_location='cpu')
                    policy.load_state_dict(state_dict, strict=False)
        rank0_print(
            f"Load from {pretrained_path}"

        )
    else:
        rank0_print(
            "Initializing Expert Model parameters from the Base Qwen2.5-VL Model."
            "Action projection layers are initialized randomly."
        )

    policy.to(device)
    assert isinstance(policy, nn.Module)
    
    return policy
