from transformers import PretrainedConfig


class HareConfig(PretrainedConfig):
    model_type = "hare"

    def __init__(
        self,
        hidden_size=768,
        num_attention_heads=12,
        num_hidden_layers=22,
        intermediate_size=1152,
        hidden_activation="gelu",
        max_position_embeddings=8192,
        vocab_size=50368,
        pad_token_id=50283,
        bos_token_id=50281,
        eos_token_id=50282,
        cls_token_id=50281,
        sep_token_id=50282,
        global_attn_every_n_layers=3,
        local_attention=128,
        layer_types=None,
        norm_bias=False,
        norm_eps=1e-5,
        attention_bias=False,
        mlp_bias=False,
        rope_parameters=None,
        recurrence_mode="pure_history",
        allow_neg_eigval=True,
        wrapped_layers=None,
        num_delta_heads=8,
        delta_head_size=64,
        colbert_dim=128,
        min_half_life=16.0,
        max_half_life=8192.0,
        has_salience_pooler=False,
        salience_bottleneck=128,
        salience_value_res=False,
        **kwargs,
    ):
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.intermediate_size = intermediate_size
        self.hidden_activation = hidden_activation
        self.max_position_embeddings = max_position_embeddings
        self.vocab_size = vocab_size
        self.cls_token_id = cls_token_id
        self.sep_token_id = sep_token_id
        self.global_attn_every_n_layers = global_attn_every_n_layers
        self.local_attention = local_attention
        self.layer_types = layer_types
        self.norm_bias = norm_bias
        self.norm_eps = norm_eps
        self.attention_bias = attention_bias
        self.mlp_bias = mlp_bias
        self.rope_parameters = rope_parameters
        self.recurrence_mode = recurrence_mode
        self.allow_neg_eigval = allow_neg_eigval
        self.wrapped_layers = wrapped_layers
        self.num_delta_heads = num_delta_heads
        self.delta_head_size = delta_head_size
        self.colbert_dim = colbert_dim
        self.min_half_life = min_half_life
        self.max_half_life = max_half_life
        self.has_salience_pooler = has_salience_pooler
        self.salience_bottleneck = salience_bottleneck
        self.salience_value_res = salience_value_res
