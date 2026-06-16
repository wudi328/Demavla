import copy
import torch
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel

# 导入 Qwen3-VL 的主模型
from transformers import Qwen3VLForConditionalGeneration


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:

    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)



class Qwen3_VLWithExpertConfig(PretrainedConfig):
    model_type = "Qwen3_VLWithExpertModel"

    def __init__(
        self,
        qwen_model_path: str = "/data/public/models/base/Qwen/Qwen3-VL-4B-Instruct",
        freeze_vision_encoder: bool = True,
        train_expert_only: bool = True,
        attention_implementation: str = "eager",
        stop_gradient: bool = False,
        **kwargs,
    ):
        self.qwen_model_path = qwen_model_path
        self.freeze_vision_encoder = freeze_vision_encoder
        self.train_expert_only = train_expert_only
        self.attention_implementation = attention_implementation
        self.stop_gradient = stop_gradient
        super().__init__(**kwargs)


class Qwen3_VLWithExpertModel(PreTrainedModel):
    config_class = Qwen3_VLWithExpertConfig

    def __init__(self, config: Qwen3_VLWithExpertConfig):
        super().__init__(config=config)
        self.config = config
        self.stop_gradient = config.stop_gradient
        
        self.qwen_vl = Qwen3VLForConditionalGeneration.from_pretrained(
            config.qwen_model_path, 
            torch_dtype=torch.bfloat16,
            attn_implementation=config.attention_implementation
        )

        self.qwen_expert = copy.deepcopy(self.qwen_vl.model.language_model)
        self.qwen_expert.layers = self.qwen_expert.layers[::2]
        self.qwen_expert.config.num_hidden_layers = len(self.qwen_expert.layers)
        
        print(f"VLM主干层数: {len(self.qwen_vl.model.language_model.layers)} (完整保留)")
        print(f"Action Expert层数: {len(self.qwen_expert.layers)} (仅奇数层)")
        
        self.set_requires_grad()

    def set_requires_grad(self):
        if self.config.freeze_vision_encoder:
            self.qwen_vl.model.visual.eval()
            for params in self.qwen_vl.model.visual.parameters():
                params.requires_grad = False

        if self.config.train_expert_only:
            self.qwen_vl.eval()
            for params in self.qwen_vl.parameters():
                params.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.config.freeze_vision_encoder:
            self.qwen_vl.model.visual.eval()
        if self.config.train_expert_only:
            self.qwen_vl.eval()

    def embed_image(self, pixel_values, image_grid_thw):
        image_embeds, deepstack_image_embeds = self.qwen_vl.get_image_features(pixel_values, image_grid_thw)
        return torch.cat(image_embeds, dim=0), deepstack_image_embeds

    def embed_language_tokens(self, tokens: torch.Tensor):
        return self.qwen_vl.get_input_embeddings()(tokens)

    def forward(
        self,
        attention_mask: torch.Tensor,
        position_ids: torch.LongTensor,
        inputs_embeds: list[torch.FloatTensor],
        visual_pos_masks: torch.Tensor = None,               
        deepstack_visual_embeds: list[torch.Tensor] = None,  
        past_key_values: dict = None,
        use_cache: bool = False,
        fill_kv_cache: bool = False,
        **kwargs,
    ):
        prefix_embs, suffix_embs = inputs_embeds
        batch_size = prefix_embs.shape[0] if prefix_embs is not None else suffix_embs.shape[0]

        curr_embs = [emb for emb in inputs_embeds if emb is not None]
        hidden_states = torch.cat(curr_embs, dim=1)
        
        rotary_emb = self.qwen_vl.model.language_model.rotary_emb
        position_embeddings = rotary_emb(hidden_states, position_ids)

        num_layers = self.qwen_vl.config.text_config.num_hidden_layers
        head_dim = getattr(self.qwen_vl.config.text_config, "head_dim", 
                           self.qwen_vl.config.text_config.hidden_size // self.qwen_vl.config.text_config.num_attention_heads)

        base_layers = self.qwen_vl.model.language_model.layers
        expert_layers = self.qwen_expert.layers

        if use_cache and past_key_values is None:
            past_key_values = {}

        for layer_idx in range(num_layers):
            base_layer = base_layers[layer_idx]
            is_expert_layer = (layer_idx % 2 != 0)

            if prefix_embs is None and not is_expert_layer:
                continue

            q_states_list, k_states_list, v_states_list = [], [], []
            prefix_len = 0

            if prefix_embs is not None:
                prefix_len = prefix_embs.shape[1]
                p_norm = base_layer.input_layernorm(prefix_embs)

                q_p_proj = base_layer.self_attn.q_proj(p_norm).view(batch_size, prefix_len, -1, head_dim)
                k_p_proj = base_layer.self_attn.k_proj(p_norm).view(batch_size, prefix_len, -1, head_dim)
                v_p_proj = base_layer.self_attn.v_proj(p_norm).view(batch_size, prefix_len, -1, head_dim)

                q_p = base_layer.self_attn.q_norm(q_p_proj)
                k_p = base_layer.self_attn.k_norm(k_p_proj)
                v_p = v_p_proj

                if self.stop_gradient and suffix_embs is not None:
                    k_p, v_p = k_p.detach(), v_p.detach()

                q_states_list.append(q_p)
                k_states_list.append(k_p)
                v_states_list.append(v_p)

            if suffix_embs is not None:
                s_len = suffix_embs.shape[1]
                if is_expert_layer:
                    expert_layer = expert_layers[layer_idx // 2]
                    s_norm = expert_layer.input_layernorm(suffix_embs)

                    q_s_proj = expert_layer.self_attn.q_proj(s_norm).view(batch_size, s_len, -1, head_dim)
                    k_s_proj = expert_layer.self_attn.k_proj(s_norm).view(batch_size, s_len, -1, head_dim)
                    v_s_proj = expert_layer.self_attn.v_proj(s_norm).view(batch_size, s_len, -1, head_dim)

                    q_s = expert_layer.self_attn.q_norm(q_s_proj)
                    k_s = expert_layer.self_attn.k_norm(k_s_proj)
                    v_s = v_s_proj

                    q_states_list.append(q_s)
                    k_states_list.append(k_s)
                    v_states_list.append(v_s)
                else:
                    num_q_heads = base_layer.self_attn.q_proj.out_features // head_dim
                    num_kv_heads = base_layer.self_attn.k_proj.out_features // head_dim
                    device, dtype = q_states_list[0].device, q_states_list[0].dtype

                    q_s = torch.zeros(batch_size, s_len, num_q_heads, head_dim, device=device, dtype=dtype)
                    k_s = torch.zeros(batch_size, s_len, num_kv_heads, head_dim, device=device, dtype=dtype)
                    v_s = torch.zeros(batch_size, s_len, num_kv_heads, head_dim, device=device, dtype=dtype)

                    q_states_list.append(q_s)
                    k_states_list.append(k_s)
                    v_states_list.append(v_s)

            q_states = torch.cat(q_states_list, dim=1).transpose(1, 2)
            k_states = torch.cat(k_states_list, dim=1).transpose(1, 2)
            v_states = torch.cat(v_states_list, dim=1).transpose(1, 2)

            cos, sin = position_embeddings
            q_states, k_states = apply_rotary_pos_emb(q_states, k_states, cos, sin)

            if use_cache:
                if fill_kv_cache:
                    past_key_values[layer_idx] = {
                        "key_states": k_states,
                        "value_states": v_states,
                    }
                else:
                    cached_k = past_key_values[layer_idx]["key_states"]
                    cached_v = past_key_values[layer_idx]["value_states"]
                    k_states = torch.cat([cached_k, k_states], dim=2)
                    v_states = torch.cat([cached_v, v_states], dim=2)

            attn_output = self.eager_attention_forward(
                attention_mask, batch_size, head_dim, q_states, k_states, v_states, base_layer
            )

            start = 0
            if prefix_embs is not None:
                end = prefix_len
                attn_p = attn_output[:, start:end, :]
                out_p = base_layer.self_attn.o_proj(attn_p)
                out_p += prefix_embs
                p_res = out_p.clone()
                out_p = base_layer.mlp(base_layer.post_attention_layernorm(out_p))
                prefix_embs = p_res + out_p

                if deepstack_visual_embeds is not None and layer_idx < len(deepstack_visual_embeds):
                    prefix_embs = self.qwen_vl.model.language_model._deepstack_process(
                        prefix_embs, 
                        visual_pos_masks, 
                        deepstack_visual_embeds[layer_idx]
                    )
                start = end

            if is_expert_layer and suffix_embs is not None:
                attn_s = attn_output[:, start:, :]
                out_s = expert_layer.self_attn.o_proj(attn_s)
                out_s += suffix_embs
                s_res = out_s.clone()
                out_s = expert_layer.mlp(expert_layer.post_attention_layernorm(out_s))
                suffix_embs = s_res + out_s

        if prefix_embs is not None:
            prefix_embs = self.qwen_vl.model.language_model.norm(prefix_embs)
        if suffix_embs is not None:
            suffix_embs = self.qwen_expert.norm(suffix_embs)

        return (prefix_embs, suffix_embs), past_key_values

    def eager_attention_forward(self, attention_mask, batch_size, head_dim, query_states, key_states, value_states, layer):
        num_key_value_groups = getattr(layer.self_attn, "num_key_value_groups", layer.self_attn.config.num_attention_heads // layer.self_attn.config.num_key_value_heads)
        scaling = layer.self_attn.scaling

        key_states = repeat_kv(key_states, num_key_value_groups)
        value_states = repeat_kv(value_states, num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * scaling

        if attention_mask is not None:
            mask_value = torch.tensor(torch.finfo(attn_weights.dtype).min, dtype=attn_weights.dtype, device=attn_weights.device)
            attn_weights = torch.where(attention_mask.unsqueeze(1), attn_weights, mask_value)

        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, value_states)

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(batch_size, -1, layer.self_attn.config.num_attention_heads * head_dim)
        
        return attn_output
