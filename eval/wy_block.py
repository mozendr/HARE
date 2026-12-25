from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

_MASK_CACHE: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, int]] = {}


def _get_masks(block_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, int]:
    key = (block_len, str(device))
    if key not in _MASK_CACHE:
        tril_strict = torch.tril(torch.ones(block_len, block_len, device=device, dtype=torch.bool), diagonal=-1)
        tril_incl = torch.tril(torch.ones(block_len, block_len, device=device, dtype=torch.bool), diagonal=0)
        pow2 = 1 << (block_len - 1).bit_length()
        _MASK_CACHE[key] = (tril_strict, tril_incl, pow2)
    return _MASK_CACHE[key]


def inv_unit_lower_tri(mat: torch.Tensor, pow2: int) -> torch.Tensor:
    c_len = mat.shape[-1]
    if c_len < pow2:
        mat = F.pad(mat, (0, pow2 - c_len, 0, pow2 - c_len))
    *prefix, n_len, _ = mat.shape
    nb = n_len
    inv_blocks = torch.ones(*prefix, nb, 1, 1, device=mat.device, dtype=mat.dtype)
    b = 1
    while b < n_len:
        nb2 = nb // 2
        m_4d = mat.view(*prefix, nb2, 2 * b, nb2, 2 * b)
        diag_2b = torch.diagonal(m_4d, dim1=-4, dim2=-2).movedim(-1, -3)
        c_blk = diag_2b[..., b:, :b]
        a_inv = inv_blocks[..., 0::2, :, :]
        d_inv = inv_blocks[..., 1::2, :, :]
        off_inv = -torch.matmul(torch.matmul(d_inv, c_blk), a_inv)
        top = torch.cat([a_inv, torch.zeros_like(a_inv)], dim=-1)
        bot = torch.cat([off_inv, d_inv], dim=-1)
        inv_blocks = torch.cat([top, bot], dim=-2)
        nb = nb2
        b *= 2
    inv = inv_blocks.squeeze(-3)
    return inv[..., :c_len, :c_len] if c_len < pow2 else inv


def gdr_sgpr_shared_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    capture: bool = True,
    compute_hist: bool = True,
    allow_neg_eigval: bool = True,
    chunk_size: int = 64,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    bsz, seq_len, n_heads, head_dim = q.shape
    orig_dtype = v.dtype
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        qf, kf, vf, gf = q.float(), k.float(), v.float(), g.float()
        bf = (beta.float() * 2.0) if allow_neg_eigval else beta.float()
        s_upd = (
            initial_state.to(device=q.device, dtype=torch.float32)
            if initial_state is not None
            else torch.zeros(bsz, n_heads, head_dim, head_dim, device=q.device, dtype=torch.float32)
        )
        s_hom = s_upd if compute_hist else None
        outs = []
        for s in range(0, seq_len, chunk_size):
            e = min(s + chunk_size, seq_len)
            c_len = e - s
            tril_s, tril_i, pow2 = _get_masks(c_len, q.device)
            qc = qf[:, s:e].transpose(1, 2)
            kc = kf[:, s:e].transpose(1, 2)
            vc = vf[:, s:e].transpose(1, 2)
            gc = gf[:, s:e].transpose(1, 2)
            bc = bf[:, s:e].transpose(1, 2)
            g_cum = torch.cumsum(gc, dim=-1)
            exp_g = torch.exp(g_cum).unsqueeze(-1)
            diff = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(max=0.0)
            m_mat = bc.unsqueeze(-1) * (torch.exp(diff) * tril_s) * torch.matmul(kc, kc.transpose(-1, -2))
            l_inv = inv_unit_lower_tri(m_mat, pow2)
            g_end = g_cum[:, :, -1:]
            exp_gend = torch.exp(g_end).unsqueeze(-1)
            k_scaled = kc * torch.exp((g_end - g_cum).clamp(max=0.0)).unsqueeze(-1)
            if compute_hist:
                u_hom = torch.matmul(l_inv, -bc.unsqueeze(-1) * (exp_g * torch.matmul(kc, s_hom)))
                qk = torch.matmul(qc, kc.transpose(-1, -2)) * (torch.exp(diff) * tril_i)
                outs.append((exp_g * torch.matmul(qc, s_hom) + torch.matmul(qk, u_hom)).transpose(1, 2))
                if e < seq_len:
                    s_hom = exp_gend * s_hom + torch.matmul(k_scaled.transpose(-1, -2), u_hom)
            if capture:
                u_full = torch.matmul(l_inv, bc.unsqueeze(-1) * (vc - exp_g * torch.matmul(kc, s_upd)))
                s_upd = exp_gend * s_upd + torch.matmul(k_scaled.transpose(-1, -2), u_full)
        hist_out = torch.cat(outs, dim=1).to(orig_dtype) if compute_hist else None
        return hist_out, (s_upd if capture else None)


def patch_hare_shared_wy(hare_model, chunk_size: int = 64) -> None:
    import types
    from model.hare_v2 import LayerState, _STATE_CTX

    def _fast_forward(self, hidden_states, attention_mask=None, **kwargs):
        native_res = self.native_attn(hidden_states, attention_mask=attention_mask, **kwargs)
        native_out, native_rest = (native_res[0], native_res[1:]) if isinstance(native_res, tuple) else (native_res, None)
        ctx = _STATE_CTX.get()
        if ctx is None:
            return native_res
        past_layer = ctx.past_states[self.layer_slot] if (ctx.past_states is not None and self.layer_slot < len(ctx.past_states)) else None
        init_wkv = past_layer.wkv_state if past_layer is not None else None
        prev_last_x = past_layer.last_x if past_layer is not None else None
        capture = ctx.capture_state
        if init_wkv is None and not capture:
            return native_res
        bsz, seq_len, _ = hidden_states.shape
        n_heads, head_dim = self.num_heads, self.head_size
        valid_mask = self._extract_valid_mask(bsz, seq_len, hidden_states.device, attention_mask, ctx)
        x_clean = torch.where(valid_mask.unsqueeze(-1), hidden_states, torch.zeros_like(hidden_states)) if valid_mask is not None else hidden_states
        x_prev = self._forward_shift(x_clean, valid_mask, prev_last_x)
        dx = x_prev - x_clean
        xq = x_clean + dx * torch.sigmoid(self.mu_q).to(x_clean.dtype)
        xk = x_clean + dx * torch.sigmoid(self.mu_k).to(x_clean.dtype)
        xv = x_clean + dx * torch.sigmoid(self.mu_v).to(x_clean.dtype)
        xd = x_clean + dx * torch.sigmoid(self.mu_d).to(x_clean.dtype)
        v = self.W_v(xv).view(bsz, seq_len, n_heads, head_dim)
        q = F.normalize(self.W_q(xq).view(bsz, seq_len, n_heads, head_dim).float(), p=2, dim=-1, eps=1e-6).to(v.dtype)
        k = F.normalize(self.W_k(xk).view(bsz, seq_len, n_heads, head_dim).float(), p=2, dim=-1, eps=1e-6).to(v.dtype)
        g = -F.softplus(self.W_decay(xd).float())
        beta = torch.sigmoid(self.W_beta(xd).float()).to(v.dtype)
        if valid_mask is not None:
            vm = valid_mask.unsqueeze(-1)
            g = torch.where(vm, g, torch.zeros_like(g))
            beta = torch.where(vm, beta, torch.zeros_like(beta))
        has_hist = init_wkv is not None
        hist_o, new_wkv = gdr_sgpr_shared_wy(
            q,
            k,
            v,
            g,
            beta,
            initial_state=init_wkv,
            capture=capture,
            compute_hist=has_hist,
            allow_neg_eigval=self.allow_neg_eigval,
            chunk_size=chunk_size,
        )
        if capture:
            ctx.next_states[self.layer_slot] = LayerState(
                wkv_state=new_wkv,
                last_x=self._last_valid_x(x_clean, valid_mask, prev_last_x),
            )
        if not has_hist:
            return native_res
        hist_normed = self.o_norm(hist_o).reshape(bsz, seq_len, self.inner_dim)
        gate = torch.sigmoid(self.W_gate(x_clean)).to(hist_normed.dtype)
        hist_proj = self.W_o(hist_normed * gate)
        if valid_mask is not None:
            hist_proj = torch.where(valid_mask.unsqueeze(-1), hist_proj, torch.zeros_like(hist_proj))
        combined = native_out + (self.delta_res_gate.to(hist_proj.dtype) * hist_proj).to(native_out.dtype)
        return (combined, *native_rest) if native_rest is not None else combined

    for dl in hare_model.delta_layers:
        dl.forward = types.MethodType(_fast_forward, dl)
