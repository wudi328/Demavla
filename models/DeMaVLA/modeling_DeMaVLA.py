import math
from collections import deque
from typing import Any, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from transformers import PreTrainedModel, AutoModel
from models.utils.constants import *
from models.DeMaVLA.configuration_DeMaVLA import DeMaVLAConfig
from models.DeMaVLA.qwen3_vl_with_expert import (
    Qwen3_VLWithExpertConfig,
    Qwen3_VLWithExpertModel,
)

from models.utils.utils import get_safe_dtype
from models.utils.normalize import NormalizeMeanStd, NormalizeMinMax


def print_model_parameters(model: torch.nn.Module):

    def format_params(num: int) -> str:
        if num >= 1e9:
            return f"{num / 1e9:.3f} B"
        elif num >= 1e6:
            return f"{num / 1e6:.3f} M"
        else:
            return f"{num / 1e3:.2f} K"

    print("=" * 65)
    print(f"{'Module Name':<35} | {'Total Params':<12} | {'Trainable Params'}")
    print("-" * 65)


    modules_to_check = [
        ("Vision Encoder", model.qwen_vl.model.visual),
        ("Base Language Model", model.qwen_vl.model.language_model),
        ("Base Qwen3-VL (Full)", model.qwen_vl),
        ("Action Expert LM (Odd layers)", model.qwen_expert),
    ]

    for name, module in modules_to_check:
        if hasattr(module, "parameters"):

            total_p = sum(p.numel() for p in set(module.parameters()))
            train_p = sum(p.numel() for p in set(module.parameters()) if p.requires_grad)
            print(f"{name:<35} | {format_params(total_p):<12} | {format_params(train_p)}")

    print("-" * 65)
    
    total_params = sum(p.numel() for p in set(model.parameters()))
    trainable_params = sum(p.numel() for p in set(model.parameters()) if p.requires_grad)
    trainable_ratio = (trainable_params / total_params) * 100 if total_params > 0 else 0

    print(f"{'Total Model':<35} | {format_params(total_params):<12} | {format_params(trainable_params)} ({trainable_ratio:.2f}%)")
    print("=" * 65)


def create_sinusoidal_pos_embedding(
    time: torch.tensor, dimension: int, min_period: float, max_period: float, device="cpu"
) -> Tensor:
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")
    dtype = get_safe_dtype(torch.float64, device.type)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    pos_emb = torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)
    return pos_emb

def sample_beta(alpha, beta, bsize, device):
    gamma1 = torch.empty((bsize,), device=device).uniform_(0, 1).pow(1 / alpha)
    gamma2 = torch.empty((bsize,), device=device).uniform_(0, 1).pow(1 / beta)
    return gamma1 / (gamma1 + gamma2)

def make_att_2d_masks(pad_masks, att_masks):
    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    att_2d_masks = att_2d_masks & pad_2d_masks
    return att_2d_masks

def pad_vector(vector, new_dim):
    if vector.shape[-1] == new_dim:
        return vector
    shape = list(vector.shape)
    current_dim = shape[-1]
    shape[-1] = new_dim
    new_vector = torch.zeros(*shape, dtype=vector.dtype, device=vector.device)
    new_vector[..., :current_dim] = vector
    return new_vector

def normalize(x, min_val, max_val): return (x - min_val) / (max_val - min_val)
def unnormalize(x, min_val, max_val): return x * (max_val - min_val) + min_val
def safe_arcsin(value): return torch.arcsin(torch.clamp(value, -1.0, 1.0))

class DummyNormalizer:
    def __call__(self, x): return x
    def unnormalize(self, x): return x

class DeMaVLAPolicy(PreTrainedModel):
    config_class = DeMaVLAConfig
    name = "DeMaVLA"

    def __init__(self, config: DeMaVLAConfig):
        super().__init__(config)
        self.config = config
        self.model = DeMaVLAFlowMatching(config)
        self.set_normalize(None)
        self.processor = None 
        self.reset()

    def set_normalize(self, dataset_stats=None):
        if dataset_stats is None:
            self.normalize_inputs = DummyNormalizer()
            self.normalize_targets = DummyNormalizer()
            return
            
        if self.config.norm_mode == "mean_std":
            self.normalize_inputs = NormalizeMeanStd(dataset_stats, k=OBS_ROBOT)
            self.normalize_targets = NormalizeMeanStd(dataset_stats, k=ACTION)
        elif self.config.norm_mode == "min_max":
            self.normalize_inputs = NormalizeMinMax(dataset_stats, use_quantiles=True, k=OBS_ROBOT)
            self.normalize_targets = NormalizeMinMax(dataset_stats, use_quantiles=True, k=ACTION)

    def reset(self):
        self._action_queue = deque([], maxlen=self.config.n_action_steps)

    def get_optim_params(self) -> dict:
        return self.parameters()

    @torch.no_grad
    def select_action(self, batch: dict[str, Tensor], noise: Tensor | None = None) -> tuple[Tensor, Any]:
        self.eval()
        outputs_text = None
        if len(self._action_queue) == 0:
            batch = self.normalize_inputs(batch)
            state = self.prepare_state(batch)
            inputs = self.prepare_vision_language(batch)

            actions, outputs_text = self.model.sample_actions(
                inputs=inputs, state=state, noise=noise,
            )

            original_action_dim = self.config.action_dim
            actions = actions[:, :, :original_action_dim]
            actions = self.normalize_targets.unnormalize(actions)
            self._action_queue.extend(actions.transpose(0, 1))
            
        return self._action_queue.popleft(), outputs_text

    def realtime_action(
        self,
        batch: dict[str, Tensor],
        A_pre: Tensor,
        d: int,
        s: int,
        beta: float,
        noise: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Any]:
        self.eval()
        batch = self.normalize_inputs(batch)
        state = self.prepare_state(batch)
        inputs = self.prepare_vision_language(batch)

        actions_raw, outputs_text = self.model.realtime_flowmatch(
            inputs=inputs,
            state=state,
            d=d,
            s=s,
            beta=beta,
            A_prev=A_pre,
            noise=noise,
        )

        actions_unpad = self.normalize_targets.unnormalize(actions_raw)
        actions_to_execute = actions_unpad[:, :, : self.config.action_dim].transpose(0, 1)
        return actions_to_execute, actions_raw, outputs_text

    def forward(self, batch: dict[str, Tensor], noise=None, time=None) -> dict[str, Tensor]:
        state = self.prepare_state(batch)
        actions = self.prepare_action(batch)
        inputs = self.prepare_vision_language(batch)
        
        actions_is_pad = batch.get("action_is_pad")
        
        losses, loss_lm = self.model.forward(inputs=inputs, state=state, actions=actions, noise=noise, time=time)

        if actions_is_pad is not None:
            in_episode_bound = 1 - actions_is_pad
            losses = losses * in_episode_bound.unsqueeze(-1)

        losses = losses[:, :, : self.config.action_dim]
        loss = losses.mean()
        
        ret_loss = {
            'loss': loss,
            'llm_loss': (torch.ones(1) * (-100)).to(torch.bfloat16).squeeze(0),
            'action_loss': loss
        }
        return {'loss': ret_loss}

    def prepare_vision_language(self, batch):
        if self.processor is None:
            raise ValueError("Processor is not initialized.")
            
        device = batch[OBS_ROBOT].device
        tasks = batch["task"]
        present_img_keys = [key for key in getattr(self.config, "image_features", []) if key in batch]
        
        target_size = getattr(self.config, "resize_imgs_with_padding", None)
        
        texts = []
        images_list = []
        
        from PIL import Image
        import torchvision.transforms.functional as TVF

        for i in range(len(tasks)):
            content = []
            for key in present_img_keys:
                img_obj = batch[key][i]
                
                if target_size is not None:
                    if isinstance(img_obj, Image.Image):
                        img_obj = img_obj.resize((target_size[1], target_size[0]))
                    elif isinstance(img_obj, torch.Tensor):
                        img_obj = F.interpolate(
                            img_obj.unsqueeze(0), 
                            size=target_size, 
                            mode='bilinear', 
                            align_corners=False
                        ).squeeze(0)
                
                content.append({"type": "image", "image": img_obj})
                images_list.append(img_obj)
            
            content.append({"type": "text", "text": tasks[i]})
            messages = [{"role": "user", "content": content}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            texts.append(text)
            
        inputs = self.processor(
            text=texts,
            images=images_list if len(images_list) > 0 else None,
            padding=True,
            return_tensors="pt"
        )
        return inputs.to(device)

    def prepare_state(self, batch):
        return pad_vector(batch[OBS_ROBOT], self.config.max_state_dim)

    def prepare_action(self, batch):
        return pad_vector(batch[ACTION], self.config.max_action_dim)


class DeMaVLAFlowMatching(PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.config = config


        if isinstance(config.qwen_with_expert_config, dict):
            cfg = Qwen3_VLWithExpertConfig(**config.qwen_with_expert_config)
            self.qwen_with_expert = Qwen3_VLWithExpertModel(cfg)
        else:
            self.qwen_with_expert = Qwen3_VLWithExpertModel(config.qwen_with_expert_config)

        ######## Print parameters
        print_model_parameters(self.qwen_with_expert)
        ########

        self.model_dtype = torch.bfloat16
        self.hidden_size = self.qwen_with_expert.qwen_vl.config.text_config.hidden_size

        self.state_proj = nn.Linear(self.config.max_state_dim, self.hidden_size)
        self.action_in_proj = nn.Linear(self.config.max_action_dim, self.hidden_size)
        self.action_out_proj = nn.Linear(self.hidden_size, self.config.max_action_dim)

        self.action_time_mlp_in = nn.Linear(self.hidden_size * 2, self.hidden_size)
        self.action_time_mlp_out = nn.Linear(self.hidden_size, self.hidden_size)

        self.set_requires_grad()

    def set_requires_grad(self):
        for params in self.state_proj.parameters():
            params.requires_grad = self.config.train_state_proj

    def sample_noise(self, shape, device):
        return torch.normal(mean=0.0, std=1.0, size=shape, dtype=self.model_dtype, device=device)

    def sample_time(self, bsize, device):
        time_beta = sample_beta(1.5, 1.0, bsize, device)
        time = time_beta * 0.999 + 0.001
        return time.to(dtype=self.model_dtype, device=device)

    def embed_prefix(self, inputs):
        input_ids = inputs.input_ids
        pixel_values = inputs.pixel_values.to(self.model_dtype) if "pixel_values" in inputs else None
        image_grid_thw = inputs.image_grid_thw if "image_grid_thw" in inputs else None
        
        prefix_embs = self.qwen_with_expert.embed_language_tokens(input_ids)
        
        visual_pos_masks = None
        deepstack_visual_embeds = None
        
        if pixel_values is not None:

            image_embeds, deepstack_image_embeds = self.qwen_with_expert.embed_image(pixel_values, image_grid_thw)
            image_embeds = image_embeds.to(input_ids.device, self.model_dtype)
            

            image_mask, _ = self.qwen_with_expert.qwen_vl.model.get_placeholder_mask(
                input_ids, inputs_embeds=prefix_embs, image_features=image_embeds
            )
            prefix_embs = prefix_embs.masked_scatter(image_mask, image_embeds)
            

            visual_pos_masks = image_mask[..., 0] 
            deepstack_visual_embeds = deepstack_image_embeds
            

        prefix_position_ids, _ = self.qwen_with_expert.qwen_vl.model.get_rope_index(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            attention_mask=inputs.attention_mask
        )
        
        prefix_pad_masks = inputs.attention_mask.bool()
        prefix_att_masks = torch.zeros_like(prefix_pad_masks)

        return prefix_embs, prefix_position_ids, prefix_pad_masks, prefix_att_masks, visual_pos_masks, deepstack_visual_embeds

    def embed_suffix(self, state, noisy_actions, timestep, prefix_position_ids):
        bsize = state.shape[0]
        device = state.device
        
        state_emb = self.state_proj(state.to(self.model_dtype))
        state_emb = state_emb.to(dtype=self.model_dtype)[:, None, :]
        
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.hidden_size, min_period=4e-3, max_period=4.0, device=device
        ).to(self.model_dtype)
        
        action_emb = self.action_in_proj(noisy_actions.to(self.model_dtype))
        time_emb = time_emb[:, None, :].expand_as(action_emb)
        
        action_time_emb = torch.cat([action_emb, time_emb], dim=2)
        action_time_emb = self.action_time_mlp_in(action_time_emb)
        action_time_emb = F.silu(action_time_emb)
        action_time_emb = self.action_time_mlp_out(action_time_emb)
        
        suffix_embs = torch.cat([state_emb, action_time_emb], dim=1)
        suffix_len = suffix_embs.shape[1]
        
        max_pos = prefix_position_ids.max(dim=-1, keepdim=True)[0]
        
        suffix_pos_seq = torch.arange(1, suffix_len + 1, device=device).view(1, 1, -1)
        suffix_pos_seq = suffix_pos_seq.expand(3, bsize, -1)
        
        suffix_position_ids = max_pos + suffix_pos_seq
        
        suffix_pad_masks = torch.ones(bsize, suffix_len, dtype=torch.bool, device=device)

        suffix_att_mask_1d = torch.tensor(
            [1, 1] + [0] * (self.config.n_action_steps - 1),
            dtype=torch.bool,
            device=device,
        )
        suffix_att_masks = suffix_att_mask_1d.unsqueeze(0).expand(bsize, -1)
        
        return suffix_embs, suffix_position_ids, suffix_pad_masks, suffix_att_masks

    def forward(self, inputs, state, actions, noise=None, time=None) -> Tensor:
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions


        prefix_embs, prefix_pos_ids, prefix_pad, prefix_att, vis_mask, ds_embeds = self.embed_prefix(inputs)
        suffix_embs, suffix_pos_ids, suffix_pad, suffix_att = self.embed_suffix(state, x_t, time, prefix_pos_ids)

        full_embs = [prefix_embs, suffix_embs]
        full_pos_ids = torch.cat([prefix_pos_ids, suffix_pos_ids], dim=-1)
        pad_masks = torch.cat([prefix_pad, suffix_pad], dim=1)
        att_masks = torch.cat([prefix_att, suffix_att], dim=1)
        
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)


        (_, suffix_out), _ = self.qwen_with_expert(
            attention_mask=att_2d_masks,
            position_ids=full_pos_ids,
            inputs_embeds=full_embs,
            visual_pos_masks=vis_mask,         
            deepstack_visual_embeds=ds_embeds  
        )

        suffix_out = suffix_out[:, -self.config.n_action_steps :]
        v_t = self.action_out_proj(suffix_out.to(self.model_dtype))

        losses = F.mse_loss(u_t, v_t, reduction="none")
        return losses.to(dtype=self.model_dtype), None

    def sample_actions(self, inputs, state, noise=None) -> Tensor:
        bsize = state.shape[0]
        device = state.device

        if noise is None:
            actions_shape = (bsize, self.config.n_action_steps, self.config.max_action_dim)
            noise = self.sample_noise(actions_shape, device)

        prefix_embs, prefix_pos_ids, prefix_pad, prefix_att, vis_mask, ds_embeds = self.embed_prefix(inputs)
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad, prefix_att)

        (_, _), past_key_values = self.qwen_with_expert(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_pos_ids,
            inputs_embeds=[prefix_embs, None],
            visual_pos_masks=vis_mask,
            deepstack_visual_embeds=ds_embeds,
            use_cache=True,
            fill_kv_cache=True,
        )

        dt = -1.0 / self.config.num_steps
        dt = torch.tensor(dt, dtype=self.model_dtype, device=device)

        x_t = noise
        time = torch.tensor(1.0, dtype=self.model_dtype, device=device)
        
        while time >= -dt / 2:
            expanded_time = time.expand(bsize)
            v_t = self.denoise_step(
                state, x_t, expanded_time, 
                prefix_pos_ids, prefix_pad, prefix_att,
                vis_mask, ds_embeds, past_key_values,
            )
            x_t += dt * v_t
            time += dt

        return x_t, None

    def denoise_step(
        self,
        state,
        x_t,
        timestep,
        prefix_pos_ids,
        prefix_pad,
        prefix_att,
        vis_mask,
        ds_embeds,
        past_key_values,
    ):
        suffix_embs, suffix_pos_ids, suffix_pad, suffix_att = self.embed_suffix(state, x_t, timestep, prefix_pos_ids)

        pad_masks = torch.cat([prefix_pad, suffix_pad], dim=1)
        att_masks = torch.cat([prefix_att, suffix_att], dim=1)
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        suffix_len = suffix_embs.shape[1]
        att_2d_masks = att_2d_masks[:, -suffix_len:, :]

        (_, suffix_out), _ = self.qwen_with_expert(
            attention_mask=att_2d_masks,
            position_ids=suffix_pos_ids,
            inputs_embeds=[None, suffix_embs],
            visual_pos_masks=vis_mask,         
            deepstack_visual_embeds=ds_embeds,  
            use_cache=True,
            fill_kv_cache=False,
            past_key_values=past_key_values,
        )
        
        suffix_out = suffix_out[:, -self.config.n_action_steps :]
        v_t = self.action_out_proj(suffix_out.to(self.model_dtype))
        return v_t

    def pad_action_chunk(self, A_prev, device):
        A_prev_device = A_prev.to(device=device, dtype=self.model_dtype)
        if A_prev_device.shape[1] < self.config.n_action_steps:
            padding = torch.zeros(
                A_prev_device.shape[0],
                self.config.n_action_steps - A_prev_device.shape[1],
                A_prev_device.shape[2],
                device=device,
                dtype=self.model_dtype,
            )
            return torch.cat([A_prev_device, padding], dim=1)
        return A_prev_device

    def compute_soft_mask(self, d, s, device):
        assert d <= s, f"{d=}, {s=}"
        W = torch.zeros(self.config.n_action_steps, device=device, dtype=self.model_dtype)

        for i in range(self.config.n_action_steps):
            if i < d:
                W[i] = 1.0
            elif i < self.config.n_action_steps - s:
                c_i = (self.config.n_action_steps - s - i) / max(self.config.n_action_steps - s - d + 1, 1)
                exp_term = torch.exp(torch.tensor(c_i, device=device, dtype=self.model_dtype)) - 1
                W[i] = c_i * exp_term / (torch.exp(torch.tensor(1.0, device=device, dtype=self.model_dtype)) - 1)
            else:
                W[i] = 0.0
        return W.unsqueeze(1)

    def realtime_flowmatch(self, inputs, state, d, s, beta, A_prev, noise=None) -> tuple[Tensor, Any]:
        assert d > 0, f"{d=}"
        bsize = state.shape[0]
        device = state.device

        W = self.compute_soft_mask(d, s, device)
        A_prev_padded = self.pad_action_chunk(A_prev, device)

        if noise is None:
            actions_shape = (bsize, self.config.n_action_steps, self.config.max_action_dim)
            noise = self.sample_noise(actions_shape, device)

        prefix_embs, prefix_pos_ids, prefix_pad, prefix_att, vis_mask, ds_embeds = self.embed_prefix(inputs)
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad, prefix_att)
        (_, _), past_key_values = self.qwen_with_expert(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_pos_ids,
            inputs_embeds=[prefix_embs, None],
            visual_pos_masks=vis_mask,
            deepstack_visual_embeds=ds_embeds,
            use_cache=True,
            fill_kv_cache=True,
        )

        dt = -1.0 / self.config.num_steps
        dt = torch.tensor(dt, dtype=self.model_dtype, device=device)

        x_t = noise.clone()
        time = torch.tensor(1.0, dtype=self.model_dtype, device=device)

        while time >= -dt / 2:
            x_t = x_t.requires_grad_(True)
            expanded_time = time.expand(bsize)

            v_t = self.denoise_step(
                state,
                x_t,
                expanded_time,
                prefix_pos_ids,
                prefix_pad,
                prefix_att,
                vis_mask,
                ds_embeds,
                past_key_values,
            )
            assert v_t.requires_grad, "denoise_step lost the gradient graph."

            A_hat = x_t - time * v_t
            error = (A_prev_padded - A_hat) * W

            gradients = torch.autograd.grad(
                outputs=A_hat,
                inputs=x_t,
                grad_outputs=torch.ones_like(A_hat),
                create_graph=False,
                retain_graph=False,
                allow_unused=True,
            )[0]

            gradients_err = gradients * error
            r_tau_sq = time**2 / (time**2 + (1 - time) ** 2 + 1e-8)
            clip_beta = torch.tensor(beta, device=device, dtype=self.model_dtype)
            weight = torch.min(clip_beta, time / ((1 - time) * r_tau_sq + 1e-8))

            with torch.no_grad():
                x_t = x_t + dt * (v_t - weight * gradients_err)

            time += dt
            x_t = x_t.detach()

        return x_t, None

AutoModel.register(DeMaVLAConfig, DeMaVLAPolicy)
