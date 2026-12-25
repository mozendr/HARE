from pathlib import Path

import torch
from transformers import AutoModel, ModernBertConfig, PreTrainedModel
from transformers.modeling_outputs import BaseModelOutput

from .configuration_hare import HareConfig
from .hare_v2 import HareV2Model


def _resolve_dtype(dtype_arg, config):
    if dtype_arg is None:
        return None
    if dtype_arg == "auto":
        cfg_dt = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
        if isinstance(cfg_dt, torch.dtype):
            return cfg_dt
        if isinstance(cfg_dt, str) and hasattr(torch, cfg_dt):
            return getattr(torch, cfg_dt)
        return torch.bfloat16
    if isinstance(dtype_arg, str) and hasattr(torch, dtype_arg):
        return getattr(torch, dtype_arg)
    return dtype_arg


class HareModel(PreTrainedModel):
    config_class = HareConfig

    def __init__(self, config):
        super().__init__(config)
        base_kwargs = dict(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_hidden_layers=config.num_hidden_layers,
            intermediate_size=config.intermediate_size,
            vocab_size=config.vocab_size,
            max_position_embeddings=config.max_position_embeddings,
            pad_token_id=config.pad_token_id,
            bos_token_id=config.bos_token_id,
            eos_token_id=config.eos_token_id,
            cls_token_id=getattr(config, "cls_token_id", config.bos_token_id),
            sep_token_id=getattr(config, "sep_token_id", config.eos_token_id),
            global_attn_every_n_layers=getattr(config, "global_attn_every_n_layers", 3),
            local_attention=getattr(config, "local_attention", 128),
            norm_bias=getattr(config, "norm_bias", False),
            norm_eps=getattr(config, "norm_eps", 1e-5),
            attention_bias=getattr(config, "attention_bias", False),
            mlp_bias=getattr(config, "mlp_bias", False),
        )
        if getattr(config, "layer_types", None) is not None:
            base_kwargs["layer_types"] = config.layer_types
        if getattr(config, "rope_parameters", None) is not None:
            base_kwargs["rope_parameters"] = config.rope_parameters
        else:
            base_kwargs["global_rope_theta"] = 160000.0
            base_kwargs["local_rope_theta"] = 10000.0
        base_config = ModernBertConfig(**base_kwargs)
        base_model = AutoModel.from_config(base_config, attn_implementation="sdpa")
        wrap_indices = getattr(config, "wrapped_layers", None)
        self.hare = HareV2Model(
            base_model=base_model,
            num_delta_heads=getattr(config, "num_delta_heads", 8),
            delta_head_size=getattr(config, "delta_head_size", 64),
            colbert_dim=getattr(config, "colbert_dim", 128),
            min_half_life=getattr(config, "min_half_life", 16.0),
            max_half_life=getattr(config, "max_half_life", 8192.0),
            wrap_indices=wrap_indices,
            allow_neg_eigval=getattr(config, "allow_neg_eigval", True),
            has_salience_pooler=getattr(config, "has_salience_pooler", False),
            salience_bottleneck=getattr(config, "salience_bottleneck", 128),
            salience_value_res=getattr(config, "salience_value_res", False),
        )
        self.inner_model = self.hare.inner_model

    @property
    def num_state_layers(self):
        return self.hare.num_state_layers

    @property
    def delta_layers(self):
        return self.hare.delta_layers

    def zero_state(self, batch_size=1, device=None):
        return self.hare.zero_state(batch_size=batch_size, device=device)

    def project_colbert(self, hidden_states):
        return self.hare.project_colbert(hidden_states)

    @staticmethod
    def mean_pool(hidden_states, attention_mask):
        return HareV2Model.mean_pool(hidden_states, attention_mask)

    def salience_pool(self, hidden_states, attention_mask=None):
        return self.hare.salience_pool(hidden_states, attention_mask=attention_mask)

    def extract_key_subspace(self, input_ids, attention_mask=None, rank=16, block_size=256):
        return self.hare.extract_key_subspace(input_ids, attention_mask=attention_mask, rank=rank, block_size=block_size)

    def save_cartridge(self, state, path=None, bf16=True, meta=None):
        return self.hare.save_cartridge(state, path=path, bf16=bf16, meta=meta)

    def load_cartridge(self, source, device=None):
        return self.hare.load_cartridge(source, device=device)

    @staticmethod
    def fork_state(state, num_branches):
        return HareV2Model.fork_state(state, num_branches)

    @staticmethod
    def merge_cartridges(state_a, state_b, energy_keep=0.98, max_gain=1.25):
        return HareV2Model.merge_cartridges(state_a, state_b, energy_keep=energy_keep, max_gain=max_gain)

    @staticmethod
    def suppress_subspace(state, forget_bases, protect_bases=None):
        return HareV2Model.suppress_subspace(state, forget_bases, protect_bases=protect_bases)

    @staticmethod
    def restore_subspace(suppressed_state, sidecars):
        return HareV2Model.restore_subspace(suppressed_state, sidecars)

    def state_bytes_per_stream(self, bf16_state=False):
        return self.hare.state_bytes_per_stream(bf16_state=bf16_state)

    def encode_block(
        self,
        input_ids,
        attention_mask=None,
        past_state=None,
        return_state=True,
        position_ids=None,
        use_ref=False,
    ):
        return self.hare.encode_block(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_state=past_state,
            return_state=return_state,
            position_ids=position_ids,
            use_ref=use_ref,
        )

    def encode_stream_blocks(
        self,
        input_ids,
        attention_mask,
        block_size=256,
        past_state=None,
        detach_state_between_blocks=False,
        gradient_checkpointing=False,
        use_ref=False,
    ):
        return self.hare.encode_stream_blocks(
            input_ids=input_ids,
            attention_mask=attention_mask,
            block_size=block_size,
            past_state=past_state,
            detach_state_between_blocks=detach_state_between_blocks,
            gradient_checkpointing=gradient_checkpointing,
            use_ref=use_ref,
        )

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_state=None,
        return_state=False,
        use_ref=False,
        **kwargs,
    ):
        hidden, next_state = self.hare.encode_block(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_state=past_state,
            return_state=return_state,
            position_ids=position_ids,
            use_ref=use_ref,
        )
        if return_state:
            return BaseModelOutput(last_hidden_state=hidden), next_state
        return BaseModelOutput(last_hidden_state=hidden)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        config = kwargs.pop("config", None)
        revision = kwargs.get("revision", None)
        cache_dir = kwargs.get("cache_dir", None)
        token = kwargs.get("token", kwargs.get("use_auth_token", None))
        local_files_only = kwargs.get("local_files_only", False)
        device_map = kwargs.get("device_map", None)
        dtype_raw = kwargs.get("dtype", kwargs.get("torch_dtype", None))

        if config is None:
            config = cls.config_class.from_pretrained(
                pretrained_model_name_or_path,
                revision=revision,
                cache_dir=cache_dir,
                token=token,
                local_files_only=local_files_only,
                trust_remote_code=True,
            )

        model_dir = Path(str(pretrained_model_name_or_path))
        weights_path = model_dir / "model.pt"
        if not weights_path.exists():
            from huggingface_hub import hf_hub_download
            weights_path = Path(
                hf_hub_download(
                    repo_id=str(pretrained_model_name_or_path),
                    filename="model.pt",
                    revision=revision,
                    cache_dir=cache_dir,
                    token=token,
                    local_files_only=local_files_only,
                )
            )

        raw = torch.load(weights_path, map_location="cpu", weights_only=True)
        state_dict = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
        if "salience_pooler.w1.weight" in state_dict:
            config.has_salience_pooler = True
            config.salience_value_res = "salience_pooler.w2.weight" in state_dict
        model = cls(config)
        model.hare.load_state_dict(state_dict, strict=True)

        resolved_dtype = _resolve_dtype(dtype_raw, config)
        if resolved_dtype is not None:
            model = model.to(dtype=resolved_dtype)
        if isinstance(device_map, (str, torch.device)) and str(device_map) not in ("auto", "balanced", "sequential"):
            model = model.to(device=device_map)
        elif str(device_map) == "auto" and torch.cuda.is_available():
            model = model.to(device="cuda")
        return model.eval()
