from transformers import PretrainedConfig, AutoConfig
from models.DeMaVLA.qwen3_vl_with_expert import Qwen3_VLWithExpertConfig

class DeMaVLAConfig(PretrainedConfig):
    model_type = "DeMaVLA"
    def __init__(
            self,
            n_obs_steps: int = 1,
            chunk_size: int = 50,
            n_action_steps: int = 50,
            is_composition: bool = False,
            state_dim: int = 14,
            action_dim: int = 14,
            max_state_dim: int = 32,  
            max_action_dim: int = 32,
            empty_cameras: int = 0,  
            adapt_to_pi_aloha: bool = False,  
            use_delta_joint_actions_aloha: bool = False,  
            num_steps: int = 10,  # Decoding
            use_cache: bool = True,  
            attention_implementation: str = "eager",  
            # Finetuning settings
            freeze_vision_encoder: bool = False,
            train_expert_only: bool = False,
            train_state_proj: bool = True,
            stop_gradient: bool = False,
            norm_mode: str = "mean_std",
            qwen_model_path: str = "/data/public/models/base/Qwen/Qwen3-VL-4B-Instruct", 
            **kwargs
    ):
        self.n_obs_steps = n_obs_steps
        self.chunk_size = chunk_size
        self.n_action_steps = n_action_steps
        self.is_composition = is_composition
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_state_dim = max_state_dim
        self.max_action_dim = max_action_dim
        self.empty_cameras = empty_cameras
        self.adapt_to_pi_aloha = adapt_to_pi_aloha
        self.use_delta_joint_actions_aloha = use_delta_joint_actions_aloha

        self.num_steps = num_steps
        self.use_cache = use_cache
        self.attention_implementation = attention_implementation
        self.freeze_vision_encoder = freeze_vision_encoder
        self.train_expert_only = train_expert_only
        self.train_state_proj = train_state_proj
        self.norm_mode = norm_mode
        self.stop_gradient = stop_gradient
        self.qwen_model_path = qwen_model_path


        self.qwen_with_expert_config = Qwen3_VLWithExpertConfig(
            qwen_model_path=self.qwen_model_path,
            freeze_vision_encoder=freeze_vision_encoder,
            train_expert_only=train_expert_only,
            attention_implementation=attention_implementation,
            stop_gradient=stop_gradient
        )

        try:
            temp_config = AutoConfig.from_pretrained(qwen_model_path)
            self.hidden_size = temp_config.text_config.hidden_size
        except:
            self.hidden_size = 4096 

        super().__init__(**kwargs)

AutoConfig.register("DeMaVLA", DeMaVLAConfig)