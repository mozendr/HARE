from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from hare_v2 import (
        LayerState,
        SemanticDVRGate,
        SoftRMSNorm,
        _ForwardStateContext,
        _STATE_CTX,
        _init_multiscale_decay_bias,
        _run_gdr,
        fork_state,
        load_cartridge,
        merge_cartridges,
        restore_subspace,
        save_cartridge,
        suppress_subspace,
    )
except ImportError:
    from .hare_v2 import (
        LayerState,
        SemanticDVRGate,
        SoftRMSNorm,
        _ForwardStateContext,
        _STATE_CTX,
        _init_multiscale_decay_bias,
        _run_gdr,
        fork_state,
        load_cartridge,
        merge_cartridges,
        restore_subspace,
        save_cartridge,
        suppress_subspace,
    )

class OmniPureHistoryDeltaAttn(nn.Module):

    def __init__(
        self,
        native_attn: nn.Module,
        hidden_size: int,
        layer_slot: int,
        is_global: bool = False,
        num_heads: int = 8,
        min_half_life: float = 256.0,
        max_half_life: float = 65536.0,
        allow_neg_eigval: bool = True,
        init_res_gate: float = 0.08,
    ):
        super().__init__()
        assert hidden_size % num_heads == 0
        self.native_attn = native_attn
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_size = hidden_size // num_heads
        self.layer_slot = layer_slot
        self.is_global = is_global
        self.allow_neg_eigval = allow_neg_eigval

        self.delta_res_gate = nn.Parameter(torch.full((hidden_size,), init_res_gate))

        self.mu_q = nn.Parameter(torch.full((hidden_size,), -2.0))
        self.mu_k = nn.Parameter(torch.full((hidden_size,), -2.0))
        self.mu_v = nn.Parameter(torch.full((hidden_size,), -2.0))
        self.mu_d = nn.Parameter(torch.full((hidden_size,), -2.0))

        self.W_q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_k = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_v = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_o = nn.Linear(hidden_size, hidden_size, bias=False)

        self.W_decay = nn.Linear(hidden_size, num_heads, bias=True)
        self.W_beta = nn.Linear(hidden_size, num_heads, bias=True)
        self.W_gate = nn.Linear(hidden_size, hidden_size, bias=True)
        self.o_norm = SoftRMSNorm(self.head_size, init_scale=0.5)

        self._init_params(min_half_life, max_half_life)

    def _init_params(self, min_half_life: float, max_half_life: float) -> None:
        C = self.hidden_size
        q_w = k_w = v_w = o_w = None
        if hasattr(self.native_attn, "q_proj") and self.native_attn.q_proj.weight.shape[1] >= C and self.native_attn.q_proj.weight.shape[0] >= C:
            q_w = self.native_attn.q_proj.weight.data[:C, :C]
        if hasattr(self.native_attn, "k_proj") and self.native_attn.k_proj.weight.shape[1] >= C and self.native_attn.k_proj.weight.shape[0] >= C:
            k_w = self.native_attn.k_proj.weight.data[:C, :C]
        if hasattr(self.native_attn, "v_proj") and self.native_attn.v_proj.weight.shape[1] >= C and self.native_attn.v_proj.weight.shape[0] >= C:
            v_w = self.native_attn.v_proj.weight.data[:C, :C]
        if hasattr(self.native_attn, "o_proj") and self.native_attn.o_proj.weight.shape[0] >= C and self.native_attn.o_proj.weight.shape[1] >= C:
            o_w = self.native_attn.o_proj.weight.data[:C, :C]

        for lin, src in ((self.W_q, q_w), (self.W_k, k_w), (self.W_v, v_w), (self.W_o, o_w)):
            if src is not None:
                lin.weight.data.copy_(src)
            else:
                nn.init.orthogonal_(lin.weight, gain=0.4)
        nn.init.normal_(self.W_decay.weight, std=0.01)
        with torch.no_grad():
            hl_min = min_half_life * (2.0 if self.is_global else 1.0)
            hl_max = max_half_life * (2.0 if self.is_global else 1.0)
            self.W_decay.bias.copy_(_init_multiscale_decay_bias(self.num_heads, hl_min, hl_max))
        nn.init.normal_(self.W_beta.weight, std=0.01)
        if self.allow_neg_eigval and self.num_heads == 8:
            with torch.no_grad():
                self.W_beta.bias.copy_(self.W_beta.bias.new_tensor([-2.5, -3.2, -3.9, -4.6, -5.2, -5.8, -6.4, -7.0]))
                self.W_beta.weight[4:].zero_()
                self.W_decay.weight[4:].zero_()
        else:
            nn.init.constant_(self.W_beta.bias, -1.0)
            if self.allow_neg_eigval and self.num_heads >= 2:
                with torch.no_grad():
                    self.W_beta.bias[-2:].copy_(self.W_beta.bias.new_tensor([-3.9, -5.2]))
                    self.W_beta.weight[-2:].zero_()
                    self.W_decay.weight[-2:].zero_()
        nn.init.normal_(self.W_gate.weight, std=0.02)
        nn.init.constant_(self.W_gate.bias, 0.5)

    def _forward_shift(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
        prev_last_x: Optional[torch.Tensor],
    ) -> torch.Tensor:
        B, T, C = x.shape
        x_pad = x.new_zeros(B, 1, C) if prev_last_x is None else prev_last_x.to(device=x.device, dtype=x.dtype)
        if valid_mask is None:
            return torch.cat([x_pad, x[:, :-1, :]], dim=1)

        src = torch.cat([x_pad, x], dim=1)
        pos = torch.arange(1, T + 1, device=x.device, dtype=torch.long).unsqueeze(0).expand(B, T)
        valid_pos = torch.where(valid_mask, pos, torch.zeros_like(pos))
        prior_pos = torch.cat([torch.zeros(B, 1, device=x.device, dtype=torch.long), valid_pos[:, :-1]], dim=1)
        gather_idx = torch.cummax(prior_pos, dim=1).values
        return src.gather(1, gather_idx.unsqueeze(-1).expand(-1, -1, C))

    def _last_valid_x(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
        prev_last_x: Optional[torch.Tensor],
    ) -> torch.Tensor:
        B, T, C = x.shape
        if valid_mask is None:
            return x[:, -1:, :]
        pos = torch.arange(T, device=x.device, dtype=torch.long).unsqueeze(0).expand(B, T)
        has_valid = valid_mask.any(dim=1)
        last_idx = torch.where(valid_mask, pos, torch.zeros_like(pos)).max(dim=1).values
        picked = x.gather(1, last_idx.view(B, 1, 1).expand(-1, 1, C))
        fallback = x.new_zeros(B, 1, C) if prev_last_x is None else prev_last_x.to(device=x.device, dtype=x.dtype)
        return torch.where(has_valid.view(B, 1, 1), picked, fallback)

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        native_out_all = self.native_attn(hidden_states, *args, **kwargs)
        if isinstance(native_out_all, tuple):
            native_out = native_out_all[0]
            native_rest = native_out_all[1:]
        else:
            native_out = native_out_all
            native_rest = None

        ctx = _STATE_CTX.get()
        if ctx is None:
            return native_out_all

        B, T, C = hidden_states.shape
        H, D = self.num_heads, self.head_size

        past_layer = (
            ctx.past_states[self.layer_slot]
            if (ctx.past_states is not None and self.layer_slot < len(ctx.past_states))
            else None
        )
        init_wkv = past_layer.wkv_state if past_layer is not None else None
        prev_last_x = past_layer.last_x if past_layer is not None else None
        capture = ctx.capture_state
        use_ref = ctx.use_ref

        if init_wkv is None and not capture:
            return native_out_all

        valid_mask: Optional[torch.Tensor] = None
        if ctx.token_mask is not None:
            vm = ctx.token_mask.to(device=hidden_states.device, dtype=torch.bool)
            if vm.shape == (B, T):
                valid_mask = vm

        x_in = hidden_states
        x_clean = torch.where(valid_mask.unsqueeze(-1), x_in, torch.zeros_like(x_in)) if valid_mask is not None else x_in
        x_prev = self._forward_shift(x_clean, valid_mask, prev_last_x)
        mix_f = lambda mu: x_clean + (x_prev - x_clean) * torch.sigmoid(mu).to(x_clean.dtype)

        v = self.W_v(mix_f(self.mu_v)).view(B, T, H, D)
        q = F.normalize(self.W_q(mix_f(self.mu_q)).view(B, T, H, D).float(), p=2, dim=-1, eps=1e-6).to(v.dtype)
        k = F.normalize(self.W_k(mix_f(self.mu_k)).view(B, T, H, D).float(), p=2, dim=-1, eps=1e-6).to(v.dtype)

        xd = mix_f(self.mu_d)
        g = -F.softplus(self.W_decay(xd).float())
        beta = torch.sigmoid(self.W_beta(xd).float()).to(v.dtype)

        if valid_mask is not None:
            m3 = valid_mask.unsqueeze(-1)
            g = torch.where(m3, g, torch.zeros_like(g))
            beta = torch.where(m3, beta, torch.zeros_like(beta))

        if capture:
            _, final_wkv = _run_gdr(
                q, k, v, g, beta,
                initial_state=init_wkv,
                output_final_state=True,
                scale=1.0,
                use_ref=use_ref,
                allow_neg_eigval=self.allow_neg_eigval,
            )
            assert final_wkv is not None
            ctx.next_states[self.layer_slot] = LayerState(
                wkv_state=final_wkv,
                last_x=self._last_valid_x(x_clean, valid_mask, prev_last_x),
            )

        if init_wkv is not None:
            o_hist, _ = _run_gdr(
                q, k, v * 0.0, g, beta,
                initial_state=init_wkv,
                output_final_state=False,
                scale=1.0,
                use_ref=use_ref,
                allow_neg_eigval=self.allow_neg_eigval,
            )
            out_d = self.o_norm(o_hist).reshape(B, T, C)
            out_d = self.W_o(out_d * torch.sigmoid(self.W_gate(x_clean)).to(out_d.dtype))
            if valid_mask is not None:
                out_d = torch.where(valid_mask.unsqueeze(-1), out_d, torch.zeros_like(out_d))
            combined = native_out + (self.delta_res_gate.to(out_d.dtype) * out_d).to(native_out.dtype)
        else:
            combined = native_out

        if native_rest is not None:
            return (combined, *native_rest)
        return combined

OmniParallelGatedDeltaAttn = OmniPureHistoryDeltaAttn

class OmniTemporalQueryPooler(nn.Module):

    def __init__(
        self,
        embed_dim: int = 768,
        lex_dim: int = 512,
        inner_dim: int = 192,
        num_heads: int = 4,
        rank_dim: int = 64,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.lex_dim = lex_dim
        self.inner_dim = inner_dim
        self.lex_norm = nn.LayerNorm(lex_dim)
        self.lex_proj = nn.Linear(lex_dim, inner_dim)
        self.in_norm = nn.LayerNorm(embed_dim)
        self.in_proj = nn.Linear(embed_dim, inner_dim)
        self.drop = nn.Dropout(0.15)
        self.bigru = nn.GRU(
            input_size=inner_dim,
            hidden_size=inner_dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.1,
        )
        self.attn_norm = nn.LayerNorm(inner_dim)
        self.self_attn = nn.MultiheadAttention(inner_dim, num_heads, batch_first=True)
        self.out_norm = nn.LayerNorm(inner_dim)
        self.role_logits = nn.Linear(inner_dim, 2)
        self.chron_head = nn.Linear(inner_dim, 1)
        self.role_v = nn.Linear(embed_dim, rank_dim, bias=False)
        self.role_u = nn.Linear(rank_dim, embed_dim, bias=False)
        self.role_scale = nn.Parameter(torch.tensor(0.0))
        self.native_order_scale = nn.Parameter(torch.tensor(0.0))
        nn.init.normal_(self.role_logits.weight, std=0.02)
        nn.init.zeros_(self.role_logits.bias)
        nn.init.normal_(self.chron_head.weight, std=0.02)
        nn.init.constant_(self.chron_head.bias, -2.0)
        nn.init.orthogonal_(self.role_v.weight, gain=math.sqrt(embed_dim / max(rank_dim, 1)))
        nn.init.orthogonal_(self.role_u.weight, gain=1.0)

    def compute_role_weights_and_gate(
        self,
        last_hidden_state: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_embeds: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=last_hidden_state.device.type, enabled=False):
            w_dt = self.lex_proj.weight.dtype
            B, L, _ = last_hidden_state.shape
            if attention_mask is not None:
                valid = (attention_mask > 0).to(device=last_hidden_state.device)
            else:
                valid = torch.ones((B, L), device=last_hidden_state.device, dtype=torch.bool)
            mf = valid.to(dtype=w_dt).unsqueeze(-1)

            if token_embeds is not None and token_embeds.shape[-1] == self.lex_dim:
                x = F.gelu(self.lex_proj(self.lex_norm(token_embeds.to(w_dt))))
            else:
                x = F.gelu(self.in_proj(self.in_norm(last_hidden_state.to(w_dt))))
            x = self.drop(x) * mf
            g_out, _ = self.bigru(x)
            z = (x + self.drop(g_out)) * mf

            kpm = ~valid
            all_masked = kpm.all(dim=1)
            if all_masked.any():
                kpm = kpm.clone()
                kpm[all_masked, 0] = False
            zn = self.attn_norm(z)
            a_out, _ = self.self_attn(zn, zn, zn, key_padding_mask=kpm, need_weights=False)
            z = self.out_norm(z + self.drop(a_out)) * mf

            logits = self.role_logits(z).float() / math.sqrt(self.inner_dim)
            logits = logits.masked_fill((~valid).unsqueeze(-1), -1e9)
            mf_f = valid.float().unsqueeze(-1)
            weights = torch.softmax(logits, dim=1) * mf_f
            weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-9)

            z_mean = (z.float() * mf_f).sum(dim=1) / mf_f.sum(dim=1).clamp(min=1e-9)
            g_chron = torch.sigmoid(self.chron_head(z_mean.to(w_dt)).float())
            return weights, g_chron

    def extract_roles_and_diff(
        self,
        last_hidden_state: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_embeds: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hf = last_hidden_state.float()
        if attention_mask is not None:
            valid = (attention_mask > 0).to(device=hf.device)
            mf = valid.float().unsqueeze(-1)
            q_base = (hf * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1e-9)
        else:
            q_base = hf.mean(dim=1)
        weights, g_chron = self.compute_role_weights_and_gate(hf, attention_mask, token_embeds=token_embeds)
        roles_h = torch.einsum("blr,bld->brd", weights, hf)
        q_base_n = F.normalize(q_base, p=2, dim=-1)
        q_roles_sym = F.normalize(0.5 * (roles_h[:, 0] + roles_h[:, 1]), p=2, dim=-1)
        q_sym = F.normalize((1.0 - 0.55 * g_chron) * q_base_n + (0.55 * g_chron) * q_roles_sym, p=2, dim=-1)
        u_diff = F.normalize(roles_h[:, 0] - roles_h[:, 1], p=2, dim=-1, eps=1e-6)
        return q_sym, u_diff, g_chron

    def apply_operator(
        self,
        q_base_n: torch.Tensor,
        u_diff: torch.Tensor,
        g_chron: torch.Tensor,
        truncate_dim: Optional[int] = None,
    ) -> torch.Tensor:
        rv_dt = self.role_v.weight.dtype
        op_term = self.role_u(self.role_v(u_diff.to(rv_dt))).float()
        delta = g_chron * (
            0.38 * torch.tanh(self.native_order_scale.float()) * (-u_diff)
            + 0.25 * torch.tanh(self.role_scale.float()) * op_term
        )
        q_full = q_base_n + delta
        if truncate_dim is not None:
            q_full = q_full[:, :truncate_dim]
        return F.normalize(q_full, p=2, dim=-1)

    def forward_with_roles(
        self,
        last_hidden_state: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        truncate_dim: Optional[int] = None,
        token_embeds: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hf = last_hidden_state.float()
        weights, g_chron = self.compute_role_weights_and_gate(hf, attention_mask, token_embeds=token_embeds)
        if attention_mask is not None:
            mf = (attention_mask > 0).to(device=hf.device, dtype=torch.float32).unsqueeze(-1)
            q_base = (hf * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1e-9)
        else:
            q_base = hf.mean(dim=1)
        roles_h = torch.einsum("blr,bld->brd", weights, hf)
        r_early = F.normalize(roles_h[:, 0], p=2, dim=-1)
        r_late = F.normalize(roles_h[:, 1], p=2, dim=-1)
        q_base_n = F.normalize(q_base, p=2, dim=-1)
        q_roles_sym = F.normalize(0.5 * (roles_h[:, 0] + roles_h[:, 1]), p=2, dim=-1)
        q_sym = F.normalize((1.0 - 0.55 * g_chron) * q_base_n + (0.55 * g_chron) * q_roles_sym, p=2, dim=-1)
        u_diff = F.normalize(roles_h[:, 0] - roles_h[:, 1], p=2, dim=-1, eps=1e-6)
        q_out = self.apply_operator(q_sym, u_diff, g_chron, truncate_dim=truncate_dim)
        return q_out, r_early, r_late

    def forward(
        self,
        last_hidden_state: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        truncate_dim: Optional[int] = None,
        token_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_out, _, _ = self.forward_with_roles(
            last_hidden_state,
            attention_mask,
            truncate_dim=truncate_dim,
            token_embeds=token_embeds,
        )
        return q_out

class HareOmniModel(nn.Module):

    def __init__(
        self,
        backbone: nn.Module,
        wrapped_layer_indices: List[int],
        adapters: nn.ModuleList,
        hidden_size: int,
        num_delta_heads: int = 8,
        allow_neg_eigval: bool = True,
        out_embed_dim: int = 768,
    ):
        super().__init__()
        self.backbone = backbone
        self.wrapped_layer_indices = wrapped_layer_indices
        self.sliding_layer_indices = wrapped_layer_indices
        self.adapters = adapters
        self.hidden_size = hidden_size
        self.num_delta_heads = num_delta_heads
        self.allow_neg_eigval = allow_neg_eigval
        p0 = next(backbone.parameters())
        emb_mod = backbone.get_input_embeddings()
        lex_dim = int(emb_mod.weight.shape[-1]) if emb_mod is not None else hidden_size
        self.query_pooler = OmniTemporalQueryPooler(embed_dim=out_embed_dim, lex_dim=lex_dim).to(device=p0.device, dtype=torch.float32)

    @property
    def num_state_layers(self) -> int:
        return len(self.adapters)

    def zero_state(self, batch_size: int = 1, device: Optional[torch.device | str] = None) -> List[LayerState]:
        p = next(self.backbone.parameters())
        dev = p.device if device is None else torch.device(device)
        head_size = self.hidden_size // self.num_delta_heads
        return [
            LayerState(
                wkv_state=torch.zeros((batch_size, self.num_delta_heads, head_size, head_size), dtype=torch.float32, device=dev),
                last_x=torch.zeros((batch_size, 1, self.hidden_size), dtype=p.dtype, device=dev),
            )
            for _ in range(self.num_state_layers)
        ]

    @staticmethod
    def _find_text_layers(backbone: nn.Module) -> Tuple[nn.ModuleList, List[str], int]:
        cfg = backbone.config
        tcfg = getattr(cfg, "text_config", cfg)
        layer_types = list(getattr(tcfg, "layer_types", []))
        hidden_size = int(getattr(tcfg, "hidden_size", 512))

        for path in ("language_model.layers", "language_model.model.layers", "text_model.layers", "layers"):
            obj = backbone
            ok = True
            for attr in path.split("."):
                if hasattr(obj, attr):
                    obj = getattr(obj, attr)
                else:
                    ok = False
                    break
            if ok and isinstance(obj, nn.ModuleList):
                return obj, layer_types, hidden_size
        raise RuntimeError("Could not locate EmbeddingGemma2 language_model.layers!")

    @classmethod
    def from_embeddinggemma2(
        cls,
        model_name_or_path: str = "google/embeddinggemma-2",
        dtype: torch.dtype = torch.bfloat16,
        attn_implementation: Optional[str] = "eager",
        num_delta_heads: int = 8,
        allow_neg_eigval: bool = True,
        min_half_life: float = 256.0,
        max_half_life: float = 65536.0,
        freeze_backbone: bool = True,
        wrap_all_layers: bool = True,
        init_res_gate: float = 0.08,
        config_kwargs: Optional[Dict[str, Any]] = None,
    ) -> "HareOmniModel":
        from transformers import AutoConfig, AutoModel

        cfg = AutoConfig.from_pretrained(model_name_or_path)
        if config_kwargs:
            for k, v in config_kwargs.items():
                setattr(cfg, k, v)

        load_kw: Dict[str, Any] = {"config": cfg, "dtype": dtype}
        if attn_implementation is not None:
            load_kw["attn_implementation"] = attn_implementation
        backbone = AutoModel.from_pretrained(model_name_or_path, **load_kw)
        if freeze_backbone:
            for p in backbone.parameters():
                p.requires_grad = False

        layers, layer_types, hidden_size = cls._find_text_layers(backbone)
        if not layer_types:
            layer_types = ["sliding_attention" if (i % 6 != 5) else "full_attention" for i in range(len(layers))]

        wrapped_indices: List[int] = []
        adapters = nn.ModuleList()
        for i, ltype in enumerate(layer_types):
            if wrap_all_layers or ltype == "sliding_attention":
                slot = len(adapters)
                native_attn = layers[i].self_attn
                p0 = next(native_attn.parameters())
                wrapper = OmniPureHistoryDeltaAttn(
                    native_attn=native_attn,
                    hidden_size=hidden_size,
                    layer_slot=slot,
                    is_global=(ltype == "full_attention"),
                    num_heads=num_delta_heads,
                    min_half_life=min_half_life,
                    max_half_life=max_half_life,
                    allow_neg_eigval=allow_neg_eigval,
                    init_res_gate=init_res_gate,
                ).to(device=p0.device, dtype=p0.dtype)
                layers[i].self_attn = wrapper
                adapters.append(wrapper)
                wrapped_indices.append(i)

        return cls(
            backbone=backbone,
            wrapped_layer_indices=wrapped_indices,
            adapters=adapters,
            hidden_size=hidden_size,
            num_delta_heads=num_delta_heads,
            allow_neg_eigval=allow_neg_eigval,
        )

    @classmethod
    def from_pretrained_adapters(
        cls,
        backbone: nn.Module,
        adapter_ckpt_path: str | Path,
    ) -> "HareOmniModel":
        payload = torch.load(adapter_ckpt_path, map_location="cpu", weights_only=True)
        indices = payload.get("wrapped_layer_indices", payload.get("sliding_layer_indices"))
        num_heads = payload.get("num_delta_heads", 8)
        allow_neg = payload.get("allow_neg_eigval", True)

        for p in backbone.parameters():
            p.requires_grad = False
        layers, layer_types, hidden_size = cls._find_text_layers(backbone)
        if not layer_types:
            layer_types = ["sliding_attention" if (i % 6 != 5) else "full_attention" for i in range(len(layers))]

        adapters = nn.ModuleList()
        for slot, idx in enumerate(indices):
            native_attn = layers[idx].self_attn
            p0 = next(native_attn.parameters())
            wrapper = OmniPureHistoryDeltaAttn(
                native_attn=native_attn,
                hidden_size=hidden_size,
                layer_slot=slot,
                is_global=(layer_types[idx] == "full_attention"),
                num_heads=num_heads,
                allow_neg_eigval=allow_neg,
            ).to(device=p0.device, dtype=p0.dtype)
            layers[idx].self_attn = wrapper
            adapters.append(wrapper)

        omni = cls(
            backbone=backbone,
            wrapped_layer_indices=list(indices),
            adapters=adapters,
            hidden_size=hidden_size,
            num_delta_heads=num_heads,
            allow_neg_eigval=allow_neg,
        )
        omni.load_adapters(adapter_ckpt_path)
        return omni

    def adapter_parameters(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        delta_params, gate_params = [], []
        for ad in self.adapters:
            native_ids = {id(p) for p in ad.native_attn.parameters()}
            for name, p in ad.named_parameters():
                if id(p) in native_ids:
                    continue
                if name == "delta_res_gate":
                    gate_params.append(p)
                else:
                    delta_params.append(p)
        return delta_params, gate_params

    def save_adapters(self, path: str | Path, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        sd = {}
        for slot, ad in enumerate(self.adapters):
            native_ids = {id(p) for p in ad.native_attn.parameters()}
            for name, p in ad.named_parameters():
                if id(p) not in native_ids:
                    sd[f"adapter.{slot}.{name}"] = p.detach().to(torch.bfloat16).cpu()
        for name, p in self.query_pooler.named_parameters():
            sd[f"query_pooler.{name}"] = p.detach().to(torch.bfloat16).cpu()
        payload = {
            "arch": "hare_omni_pure_history",
            "wrapped_layer_indices": self.wrapped_layer_indices,
            "sliding_layer_indices": self.wrapped_layer_indices,
            "hidden_size": self.hidden_size,
            "num_delta_heads": self.num_delta_heads,
            "allow_neg_eigval": self.allow_neg_eigval,
            "state_dict": sd,
            "meta": extra_meta or {},
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    def load_adapters(self, path: str | Path, map_location: str = "cpu") -> Dict[str, Any]:
        payload = torch.load(path, map_location=map_location, weights_only=True)
        sd = payload["state_dict"]
        loaded = 0
        for slot, ad in enumerate(self.adapters):
            native_ids = {id(p) for p in ad.native_attn.parameters()}
            for name, p in ad.named_parameters():
                if id(p) in native_ids:
                    continue
                key = f"adapter.{slot}.{name}"
                assert key in sd, f"Missing adapter key: {key}"
                with torch.no_grad():
                    p.copy_(sd[key].to(device=p.device, dtype=p.dtype))
                loaded += 1
        has_qp = any(k.startswith("query_pooler.") for k in sd)
        if has_qp:
            for name, p in self.query_pooler.named_parameters():
                key = f"query_pooler.{name}"
                assert key in sd, f"Missing query_pooler key: {key}"
                with torch.no_grad():
                    p.copy_(sd[key].to(device=p.device, dtype=p.dtype))
                loaded += 1
        assert loaded == len(sd), f"Loaded {loaded} != saved {len(sd)} adapter tensors!"
        return payload.get("meta", {})

    def encode_query(
        self,
        model_inputs: Dict[str, torch.Tensor],
        truncate_dim: Optional[int] = None,
    ) -> torch.Tensor:
        attn_mask = model_inputs.get("attention_mask", None)
        input_ids = model_inputs.get("input_ids", None)
        with torch.no_grad():
            emb_mod = self.backbone.get_input_embeddings()
            e0 = emb_mod(input_ids).detach() if (emb_mod is not None and input_ids is not None) else None
            out = self.backbone(**model_inputs)
            h = out.last_hidden_state.detach()
        return self.query_pooler(h, attn_mask, truncate_dim=truncate_dim, token_embeds=e0)

    @staticmethod
    def pool_output(last_hidden_state: torch.Tensor, attention_mask: Optional[torch.Tensor], truncate_dim: Optional[int] = None) -> torch.Tensor:
        h = last_hidden_state.float()
        if attention_mask is not None:
            m = attention_mask.to(device=h.device, dtype=torch.float32).unsqueeze(-1)
            emb = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
        else:
            emb = h.mean(dim=1)
        if truncate_dim is not None:
            emb = emb[:, :truncate_dim]
        return F.normalize(emb, p=2, dim=-1)

    def encode_chunk(
        self,
        model_inputs: Dict[str, torch.Tensor],
        past_state: Optional[List[LayerState]] = None,
        return_state: bool = True,
        use_ref: bool = False,
        truncate_dim: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[List[LayerState]]]:
        if past_state is not None and len(past_state) != self.num_state_layers:
            raise ValueError(f"past_state length {len(past_state)} != {self.num_state_layers}")
        attn_mask = model_inputs.get("attention_mask", None)
        ctx = _ForwardStateContext(
            token_mask=attn_mask,
            past_states=past_state,
            next_states=[None] * self.num_state_layers,
            capture_state=return_state,
            use_ref=use_ref,
        )
        tok = _STATE_CTX.set(ctx)
        try:
            out = self.backbone(**model_inputs)
            h = out.last_hidden_state
            emb = self.pool_output(h, attn_mask, truncate_dim=truncate_dim)
            if return_state and any(s is None for s in ctx.next_states):
                missing = [i for i, s in enumerate(ctx.next_states) if s is None]
                raise RuntimeError(f"Omni state capture failed at slots {missing}")
            next_state = ctx.next_states if return_state else None
            return emb, h, next_state                              
        finally:
            _STATE_CTX.reset(tok)

    def encode_stream_chunks(
        self,
        chunks: Sequence[Dict[str, torch.Tensor]],
        past_state: Optional[List[LayerState]] = None,
        detach_state_between_chunks: bool = False,
        use_ref: bool = False,
        truncate_dim: Optional[int] = None,
    ) -> Tuple[List[torch.Tensor], List[LayerState]]:
        if not chunks:
            return [], (list(past_state) if past_state is not None else self.zero_state(1))
        state = past_state
        embs: List[torch.Tensor] = []
        for ch in chunks:
            emb, _, next_state = self.encode_chunk(
                ch,
                past_state=state,
                return_state=True,
                use_ref=use_ref,
                truncate_dim=truncate_dim,
            )
            assert next_state is not None
            embs.append(emb)
            state = [s.detach() for s in next_state] if detach_state_between_chunks else next_state
        assert state is not None
        return embs, state

    def state_bytes_per_stream(self, bf16_state: bool = False) -> int:
        elem = 2 if bf16_state else 4
        lx_elem = 2 if bf16_state else next(self.backbone.parameters()).element_size()
        per_layer = (self.num_delta_heads * (self.hidden_size // self.num_delta_heads) ** 2 * elem) + (self.hidden_size * lx_elem)
        return self.num_state_layers * per_layer

    @staticmethod
    def save_cartridge(
        state: Sequence[LayerState],
        path: Optional[str | Path] = None,
        bf16: bool = True,
        meta: Optional[Dict[str, object]] = None,
    ) -> Optional[bytes]:
        return save_cartridge(state, path=path, bf16=bf16, meta=meta)

    def load_cartridge(
        self,
        source: str | Path | bytes,
        device: Optional[torch.device | str] = None,
    ) -> List[LayerState]:
        p = next(self.backbone.parameters())
        dev = p.device if device is None else device
        return load_cartridge(source, device=dev, last_x_dtype=p.dtype)

    @staticmethod
    def fork_state(state: Sequence[LayerState], num_branches: int) -> List[LayerState]:
        return fork_state(state, num_branches)

    @staticmethod
    def merge_cartridges(
        state_a: Sequence[LayerState],
        state_b: Sequence[LayerState],
        energy_keep: float = 0.98,
        max_gain: float = 1.25,
    ) -> List[LayerState]:
        return merge_cartridges(state_a, state_b, energy_keep=energy_keep, max_gain=max_gain)

    @staticmethod
    def suppress_subspace(
        state: Sequence[LayerState],
        forget_bases: Sequence[torch.Tensor],
        protect_bases: Optional[Sequence[torch.Tensor]] = None,
    ) -> Tuple[List[LayerState], List[torch.Tensor]]:
        return suppress_subspace(state, forget_bases, protect_bases=protect_bases)

    @staticmethod
    def restore_subspace(
        suppressed_state: Sequence[LayerState],
        sidecars: Sequence[torch.Tensor],
    ) -> List[LayerState]:
        return restore_subspace(suppressed_state, sidecars)

    def diagnostics(self) -> Dict[str, Any]:
        glob_g = [ad.delta_res_gate.detach().float().abs().mean().item() for ad in self.adapters if ad.is_global]
        loc_g = [ad.delta_res_gate.detach().float().abs().mean().item() for ad in self.adapters if not ad.is_global]
        hls_max = [
            (math.log(2.0) / F.softplus(ad.W_decay.bias.detach().float()).clamp(min=1e-7)).max().item()
            for ad in self.adapters
        ]
        return {
            "num_adapters": len(self.adapters),
            "num_global_adapters": len(glob_g),
            "num_sliding_adapters": len(loc_g),
            "state_mb_fp32": round(self.state_bytes_per_stream(False) / 1e6, 3),
            "state_mb_bf16": round(self.state_bytes_per_stream(True) / 1e6, 3),
            "gate_global_mean": round(sum(glob_g) / max(len(glob_g), 1), 4),
            "gate_sliding_mean": round(sum(loc_g) / max(len(loc_g), 1), 4),
            "hl_max_median": round(sorted(hls_max)[len(hls_max) // 2], 1) if hls_max else 0.0,
        }
