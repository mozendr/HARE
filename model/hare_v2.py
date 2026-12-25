from __future__ import annotations

import contextvars
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_checkpoint
from transformers import AutoModel

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdr
    _FLA_GDR_AVAILABLE = True
except Exception:
    _fla_chunk_gdr = None
    _FLA_GDR_AVAILABLE = False

try:
    import triton
    import triton.language as tl
    _TRITON_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

if _TRITON_AVAILABLE:
    @triton.jit
    def _gdr_fwd_kernel(
        Q, K, V, G, BETA, O,
        STATE_OUT, STATE_IN,
        scale, T,
        stride_b, stride_t, stride_h,
        g_stride_b, g_stride_t,
        H: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
        RETURN_STATE: tl.constexpr, HAS_INIT_STATE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b_idx = pid // H
        h_idx = pid % H
        base = b_idx * stride_b + h_idx * stride_h
        g_base = b_idx * g_stride_b + h_idx

        di = tl.arange(0, BLOCK_D)
        dj = tl.arange(0, BLOCK_D)
        mask_i = di < D
        mask_j = dj < D
        state_mask = mask_i[:, None] & mask_j[None, :]

        if HAS_INIT_STATE:
            s_off = (b_idx * H + h_idx) * (D * D)
            state = tl.load(STATE_IN + s_off + di[:, None] * D + dj[None, :], mask=state_mask, other=0.0).to(tl.float32)
        else:
            state = tl.zeros((BLOCK_D, BLOCK_D), dtype=tl.float32)

        for t in range(T):
            t_off = base + t * stride_t
            g_off = g_base + t * g_stride_t
            qt = tl.load(Q + t_off + di, mask=mask_i, other=0.0).to(tl.float32) * scale
            kt = tl.load(K + t_off + di, mask=mask_i, other=0.0).to(tl.float32)
            vt = tl.load(V + t_off + dj, mask=mask_j, other=0.0).to(tl.float32)
            gt = tl.exp(tl.load(G + g_off).to(tl.float32))
            bt = tl.load(BETA + g_off).to(tl.float32)

            state = state * gt
            v_hat = tl.sum(state * kt[:, None], axis=0)
            delta = (vt - v_hat) * bt
            state = state + kt[:, None] * delta[None, :]
            out_t = tl.sum(state * qt[:, None], axis=0)
            tl.store(O + t_off + dj, out_t, mask=mask_j)

        if RETURN_STATE:
            s_off = (b_idx * H + h_idx) * (D * D)
            tl.store(STATE_OUT + s_off + di[:, None] * D + dj[None, :], state, mask=state_mask)

    @triton.jit
    def _gdr_fwd_ckpt_kernel(
        Q, K, V, G, BETA, O,
        STATE_OUT, STATE_IN, S_CKPT,
        scale, T, num_chunks,
        stride_b, stride_t, stride_h,
        g_stride_b, g_stride_t,
        H: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr, CHUNK: tl.constexpr,
        RETURN_STATE: tl.constexpr, HAS_INIT_STATE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b_idx = pid // H
        h_idx = pid % H
        base = b_idx * stride_b + h_idx * stride_h
        g_base = b_idx * g_stride_b + h_idx
        bh = b_idx * H + h_idx

        di = tl.arange(0, BLOCK_D)
        dj = tl.arange(0, BLOCK_D)
        mask_i = di < D
        mask_j = dj < D
        state_mask = mask_i[:, None] & mask_j[None, :]
        mat_idx = di[:, None] * D + dj[None, :]

        if HAS_INIT_STATE:
            state = tl.load(STATE_IN + bh * (D * D) + mat_idx, mask=state_mask, other=0.0).to(tl.float32)
        else:
            state = tl.zeros((BLOCK_D, BLOCK_D), dtype=tl.float32)

        for c in range(num_chunks):
            tl.store(S_CKPT + (bh * num_chunks + c) * (D * D) + mat_idx, state, mask=state_mask)
            t_start = c * CHUNK
            t_end = tl.minimum(t_start + CHUNK, T)
            for t in range(t_start, t_end):
                t_off = base + t * stride_t
                g_off = g_base + t * g_stride_t
                qt = tl.load(Q + t_off + di, mask=mask_i, other=0.0).to(tl.float32) * scale
                kt = tl.load(K + t_off + di, mask=mask_i, other=0.0).to(tl.float32)
                vt = tl.load(V + t_off + dj, mask=mask_j, other=0.0).to(tl.float32)
                gt = tl.exp(tl.load(G + g_off).to(tl.float32))
                bt = tl.load(BETA + g_off).to(tl.float32)

                state = state * gt
                v_hat = tl.sum(state * kt[:, None], axis=0)
                delta = (vt - v_hat) * bt
                state = state + kt[:, None] * delta[None, :]
                out_t = tl.sum(state * qt[:, None], axis=0)
                tl.store(O + t_off + dj, out_t, mask=mask_j)

        if RETURN_STATE:
            tl.store(STATE_OUT + bh * (D * D) + mat_idx, state, mask=state_mask)

    @triton.jit
    def _gdr_bwd_ckpt_kernel(
        Q, K, V, G, BETA, S_CKPT,
        DO, DSTATE_OUT,
        DQ, DK, DV, DG, DBETA, DSTATE_IN,
        scale, T, num_chunks,
        stride_b, stride_t, stride_h,
        g_stride_b, g_stride_t,
        H: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr, CHUNK: tl.constexpr,
        HAS_DO: tl.constexpr, HAS_DSTATE_OUT: tl.constexpr, NEED_DSTATE_IN: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b_idx = pid // H
        h_idx = pid % H
        base = b_idx * stride_b + h_idx * stride_h
        g_base = b_idx * g_stride_b + h_idx
        bh = b_idx * H + h_idx

        di = tl.arange(0, BLOCK_D)
        dj = tl.arange(0, BLOCK_D)
        mask_i = di < D
        mask_j = dj < D
        state_mask = mask_i[:, None] & mask_j[None, :]
        mat_idx = di[:, None] * D + dj[None, :]

        if HAS_DSTATE_OUT:
            dstate = tl.load(DSTATE_OUT + bh * (D * D) + mat_idx, mask=state_mask, other=0.0).to(tl.float32)
        else:
            dstate = tl.zeros((BLOCK_D, BLOCK_D), dtype=tl.float32)

        for rc in range(num_chunks):
            c = num_chunks - 1 - rc
            t_start = c * CHUNK
            t_end = tl.minimum(t_start + CHUNK, T)
            c_len = t_end - t_start
            ckpt_ptr = S_CKPT + (bh * num_chunks + c) * (D * D) + mat_idx

            for roff in range(c_len):
                t = t_end - 1 - roff
                s_cur = tl.load(ckpt_ptr, mask=state_mask, other=0.0).to(tl.float32)
                for ts in range(t_start, t):
                    ts_off = base + ts * stride_t
                    gs_off = g_base + ts * g_stride_t
                    kts = tl.load(K + ts_off + di, mask=mask_i, other=0.0).to(tl.float32)
                    vts = tl.load(V + ts_off + dj, mask=mask_j, other=0.0).to(tl.float32)
                    gts = tl.exp(tl.load(G + gs_off).to(tl.float32))
                    bts = tl.load(BETA + gs_off).to(tl.float32)
                    s_cur = s_cur * gts
                    vh_s = tl.sum(s_cur * kts[:, None], axis=0)
                    s_cur = s_cur + kts[:, None] * ((vts - vh_s) * bts)[None, :]

                t_off = base + t * stride_t
                g_off = g_base + t * g_stride_t
                qt_raw = tl.load(Q + t_off + di, mask=mask_i, other=0.0).to(tl.float32)
                qt = qt_raw * scale
                kt = tl.load(K + t_off + di, mask=mask_i, other=0.0).to(tl.float32)
                vt = tl.load(V + t_off + dj, mask=mask_j, other=0.0).to(tl.float32)
                gt = tl.exp(tl.load(G + g_off).to(tl.float32))
                bt = tl.load(BETA + g_off).to(tl.float32)

                s1 = s_cur * gt
                v_hat = tl.sum(s1 * kt[:, None], axis=0)
                diff_v = vt - v_hat
                delta = diff_v * bt
                st = s1 + kt[:, None] * delta[None, :]

                if HAS_DO:
                    do_t = tl.load(DO + t_off + dj, mask=mask_j, other=0.0).to(tl.float32)
                    dq_t = tl.sum(st * do_t[None, :], axis=1) * scale
                    ds_tilde = dstate + qt[:, None] * do_t[None, :]
                else:
                    dq_t = tl.zeros((BLOCK_D,), dtype=tl.float32)
                    ds_tilde = dstate

                ddelta = tl.sum(ds_tilde * kt[:, None], axis=0)
                dk_a = tl.sum(ds_tilde * delta[None, :], axis=1)
                dv_t = ddelta * bt
                dbeta_t = tl.sum(diff_v * ddelta)
                dv_hat = -bt * ddelta
                dk_t = dk_a + tl.sum(s1 * dv_hat[None, :], axis=1)
                ds1_tot = ds_tilde + kt[:, None] * dv_hat[None, :]
                dg_t = tl.sum(s1 * ds1_tot)
                dstate = ds1_tot * gt

                tl.store(DQ + t_off + di, dq_t, mask=mask_i)
                tl.store(DK + t_off + di, dk_t, mask=mask_i)
                tl.store(DV + t_off + dj, dv_t, mask=mask_j)
                tl.store(DG + g_off, dg_t)
                tl.store(DBETA + g_off, dbeta_t)

        if NEED_DSTATE_IN:
            tl.store(DSTATE_IN + bh * (D * D) + mat_idx, dstate, mask=state_mask)

class _GDRTritonFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta_eff, initial_state, output_final_state: bool, scale: float):
        ctx.set_materialize_grads(False)
        B, T, H, D = q.shape
        CHUNK = 16
        num_chunks = (T + CHUNK - 1) // CHUNK
        qc = q.contiguous()
        kc = k.contiguous()
        vc = v.contiguous()
        gc = g.float().contiguous()
        bc = beta_eff.float().contiguous()
        o = torch.empty_like(vc)
        s_ckpt = torch.empty((B * H, num_chunks, D, D), dtype=torch.float32, device=q.device)
        state_out = torch.empty((B, H, D, D), dtype=torch.float32, device=q.device) if output_final_state else vc.new_empty((0,))
        has_init = initial_state is not None
        state_in = initial_state.float().contiguous() if has_init else vc
        BLOCK_D = triton.next_power_of_2(D)
        _gdr_fwd_ckpt_kernel[(B * H,)](
            qc, kc, vc, gc, bc, o,
            state_out if output_final_state else vc, state_in, s_ckpt,
            float(scale), T, num_chunks,
            T * H * D, H * D, D,
            T * H, H,
            H=H, D=D, BLOCK_D=BLOCK_D, CHUNK=CHUNK,
            RETURN_STATE=output_final_state,
            HAS_INIT_STATE=has_init,
        )
        ctx.save_for_backward(qc, kc, vc, gc, bc, s_ckpt)
        ctx.scale = float(scale)
        ctx.num_chunks = num_chunks
        ctx.chunk = CHUNK
        ctx.has_init = has_init
        ctx.init_requires_grad = bool(has_init and initial_state.requires_grad)
        ctx.q_dtype = q.dtype
        ctx.k_dtype = k.dtype
        ctx.v_dtype = v.dtype
        ctx.g_dtype = g.dtype
        ctx.b_dtype = beta_eff.dtype
        return o, (state_out if output_final_state else None)

    @staticmethod
    def backward(ctx, do, dstate_out):
        qc, kc, vc, gc, bc, s_ckpt = ctx.saved_tensors
        B, T, H, D = qc.shape
        has_do = do is not None
        has_ds = dstate_out is not None
        if not has_do and not has_ds:
            return None, None, None, None, None, None, None, None

        doc = do.contiguous() if has_do else qc
        dsc = dstate_out.float().contiguous() if has_ds else qc
        dq = torch.empty((B, T, H, D), dtype=torch.float32, device=qc.device)
        dk = torch.empty((B, T, H, D), dtype=torch.float32, device=qc.device)
        dv = torch.empty((B, T, H, D), dtype=torch.float32, device=qc.device)
        dg = torch.empty((B, T, H), dtype=torch.float32, device=qc.device)
        db = torch.empty((B, T, H), dtype=torch.float32, device=qc.device)
        need_ds_in = ctx.init_requires_grad
        ds_in = torch.empty((B, H, D, D), dtype=torch.float32, device=qc.device) if need_ds_in else qc
        BLOCK_D = triton.next_power_of_2(D)

        _gdr_bwd_ckpt_kernel[(B * H,)](
            qc, kc, vc, gc, bc, s_ckpt,
            doc, dsc,
            dq, dk, dv, dg, db, ds_in,
            ctx.scale, T, ctx.num_chunks,
            T * H * D, H * D, D,
            T * H, H,
            H=H, D=D, BLOCK_D=BLOCK_D, CHUNK=ctx.chunk,
            HAS_DO=has_do,
            HAS_DSTATE_OUT=has_ds,
            NEED_DSTATE_IN=need_ds_in,
        )
        return (
            dq.to(ctx.q_dtype),
            dk.to(ctx.k_dtype),
            dv.to(ctx.v_dtype),
            dg.to(ctx.g_dtype),
            db.to(ctx.b_dtype),
            (ds_in if need_ds_in else None),
            None,
            None,
        )

def _gdr_scan_triton_infer(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta_eff: torch.Tensor,
    initial_state: Optional[torch.Tensor],
    output_final_state: bool,
    scale: float = 1.0,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    B, T, H, D = q.shape
    qc = q.contiguous()
    kc = k.contiguous()
    vc = v.contiguous()
    gc = g.float().contiguous()
    bc = beta_eff.float().contiguous()
    o = torch.empty_like(vc)
    state_out = torch.empty((B, H, D, D), dtype=torch.float32, device=q.device) if output_final_state else vc
    has_init = initial_state is not None
    state_in = initial_state.float().contiguous() if has_init else vc
    BLOCK_D = triton.next_power_of_2(D)
    _gdr_fwd_kernel[(B * H,)](
        qc, kc, vc, gc, bc, o,
        state_out, state_in,
        float(scale), T,
        T * H * D, H * D, D,
        T * H, H,
        H=H, D=D, BLOCK_D=BLOCK_D,
        RETURN_STATE=output_final_state,
        HAS_INIT_STATE=has_init,
    )
    return o, (state_out if output_final_state else None)

@dataclass
class LayerState:
    wkv_state: torch.Tensor
    last_x: torch.Tensor

    def detach(self) -> "LayerState":
        return LayerState(
            wkv_state=self.wkv_state.detach(),
            last_x=self.last_x.detach(),
        )

    def clone(self) -> "LayerState":
        return LayerState(
            wkv_state=self.wkv_state.clone(),
            last_x=self.last_x.clone(),
        )

    def to(self, device: torch.device | str) -> "LayerState":
        return LayerState(
            wkv_state=self.wkv_state.to(device),
            last_x=self.last_x.to(device),
        )

    def nbytes(self) -> int:
        return self.wkv_state.numel() * self.wkv_state.element_size() + self.last_x.numel() * self.last_x.element_size()

@dataclass
class _ForwardStateContext:
    token_mask: Optional[torch.Tensor]
    past_states: Optional[List[Optional[LayerState]]]
    next_states: List[Optional[LayerState]]
    capture_state: bool
    use_ref: bool

_STATE_CTX: contextvars.ContextVar[Optional[_ForwardStateContext]] = contextvars.ContextVar(
    "hare_state_ctx", default=None
)

class SoftRMSNorm(nn.Module):
    def __init__(self, head_size: int, init_scale: float = 0.5):
        super().__init__()
        clamped = min(max(init_scale, -0.95), 0.95)
        init_raw = 0.5 * math.log((1.0 + clamped) / (1.0 - clamped))
        self.weight = nn.Parameter(torch.full((head_size,), init_raw))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        scale = torch.rsqrt(1.0 + xf.pow(2).mean(dim=-1, keepdim=True))
        w = torch.tanh(self.weight.float()).to(orig_dtype)
        return (xf * scale).to(orig_dtype) * w


class SaliencePooler(nn.Module):
    def __init__(
        self,
        hidden_size: int = 768,
        bottleneck: int = 128,
        use_value_res: bool = False,
        init_mix_logit: float = -3.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.bottleneck = bottleneck
        self.use_value_res = use_value_res
        self.norm = nn.LayerNorm(hidden_size)
        self.w1 = nn.Linear(hidden_size, bottleneck)
        self.u = nn.Linear(bottleneck, 1, bias=False)
        self.mix_logit = nn.Parameter(torch.tensor(float(init_mix_logit)))
        nn.init.zeros_(self.u.weight)
        if use_value_res:
            self.w2 = nn.Linear(bottleneck, hidden_size, bias=False)
            self.res_scale = nn.Parameter(torch.tensor(0.35))
            nn.init.zeros_(self.w2.weight)
        else:
            self.w2 = None
            self.res_scale = None

    def forward_with_stats(
        self,
        hidden_states: torch.Tensor,
        content_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = hidden_states.float()
        w_dt = self.w1.weight.dtype
        B, T, _ = h.shape
        if content_mask is None:
            m = torch.ones((B, T), device=h.device, dtype=torch.float32)
        else:
            m = (content_mask > 0).to(device=h.device, dtype=torch.float32)
        denom = m.sum(dim=1, keepdim=True).clamp(min=1.0)
        u_unif = m / denom

        z = F.gelu(self.w1(self.norm(h.to(w_dt))))
        logits = (self.u(z).float().squeeze(-1)) / math.sqrt(self.bottleneck)
        logits = logits.masked_fill(m <= 0, -1e9)
        alpha = torch.softmax(logits, dim=-1) * m
        alpha = alpha / alpha.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        has_any = m.sum(dim=1, keepdim=True) > 0
        alpha = torch.where(has_any, alpha, u_unif)

        if self.use_value_res and self.w2 is not None and self.res_scale is not None:
            vals = h + torch.tanh(self.res_scale.float()) * self.w2(z).float()
        else:
            vals = h

        h_bar = (vals * m.unsqueeze(-1)).sum(dim=1) / denom
        rho = torch.sigmoid(self.mix_logit.float())
        delta = ((alpha - u_unif).unsqueeze(-1) * vals).sum(dim=1)
        out = F.normalize(h_bar + rho * delta, p=2, dim=-1)
        neff = 1.0 / (alpha.pow(2).sum(dim=-1).clamp(min=1e-9))
        return out, neff

    def forward(
        self,
        hidden_states: torch.Tensor,
        content_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out, _ = self.forward_with_stats(hidden_states, content_mask)
        return out


def save_cartridge(
    state: Sequence[LayerState],
    path: Optional[str | Path] = None,
    bf16: bool = True,
    meta: Optional[Dict[str, object]] = None,
) -> Optional[bytes]:
    dt = torch.bfloat16 if bf16 else torch.float32
    layers = [
        {
            "wkv": s.wkv_state.detach().to(dtype=dt, device="cpu"),
            "lx": s.last_x.detach().to(dtype=dt, device="cpu"),
        }
        for s in state
    ]
    payload = {"format": "hare_cartridge_v1", "layers": layers, "meta": dict(meta or {})}
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, p)
        return None
    buf = io.BytesIO()
    torch.save(payload, buf)
    return buf.getvalue()


def load_cartridge(
    source: str | Path | bytes,
    device: torch.device | str = "cpu",
    last_x_dtype: torch.dtype = torch.bfloat16,
) -> List[LayerState]:
    if isinstance(source, (bytes, bytearray)):
        raw = torch.load(io.BytesIO(source), map_location="cpu", weights_only=True)
    else:
        raw = torch.load(Path(source), map_location="cpu", weights_only=True)
    layers = raw["layers"] if isinstance(raw, dict) and "layers" in raw else raw
    return [
        LayerState(
            wkv_state=item["wkv"].to(device=device, dtype=torch.float32),
            last_x=item["lx"].to(device=device, dtype=last_x_dtype),
        )
        for item in layers
    ]


def fork_state(state: Sequence[LayerState], num_branches: int) -> List[LayerState]:
    if num_branches <= 0:
        raise ValueError(f"num_branches must be positive, got {num_branches}")
    out: List[LayerState] = []
    for s in state:
        if s.wkv_state.shape[0] != 1:
            raise ValueError(f"fork_state expects batch_size=1 state, got {s.wkv_state.shape[0]}")
        out.append(
            LayerState(
                wkv_state=s.wkv_state.expand(num_branches, -1, -1, -1).contiguous(),
                last_x=s.last_x.expand(num_branches, -1, -1).contiguous(),
            )
        )
    return out


def merge_cartridges(
    state_a: Sequence[LayerState],
    state_b: Sequence[LayerState],
    energy_keep: float = 0.98,
    max_gain: float = 1.25,
    eps: float = 1e-6,
) -> List[LayerState]:
    if len(state_a) != len(state_b):
        raise ValueError(f"State length mismatch: {len(state_a)} != {len(state_b)}")
    merged: List[LayerState] = []
    for sa, sb in zip(state_a, state_b):
        A = sa.wkv_state.float()
        B_m = sb.wkv_state.float()
        B_sz, H, D, _ = A.shape
        out_wkv = torch.empty_like(A)
        eye = torch.eye(D, device=A.device, dtype=torch.float32)
        for b in range(B_sz):
            for h in range(H):
                Ma = A[b, h]
                Mb = B_m[b, h]
                U, S_vals, _ = torch.linalg.svd(Ma, full_matrices=False)
                tot_e = S_vals.pow(2).sum().clamp(min=eps)
                cum_e = torch.cumsum(S_vals.pow(2), dim=0) / tot_e
                r = min(max(int((cum_e < energy_keep).sum().item()) + 1, 1), D)
                Ua = U[:, :r]
                P_a = Ua @ Ua.T
                shared = 0.5 * (Ma + P_a @ Mb) * math.sqrt(2.0)
                orth_b = (eye - P_a) @ Mb
                M_comb = shared + orth_b
                tgt_norm = torch.maximum(Ma.norm(), Mb.norm()).clamp(min=eps)
                cur_norm = M_comb.norm().clamp(min=eps)
                if cur_norm > max_gain * tgt_norm:
                    M_comb = M_comb * (max_gain * tgt_norm / cur_norm)
                out_wkv[b, h] = M_comb
        lx_m = 0.5 * (sa.last_x.float() + sb.last_x.float())
        merged.append(LayerState(wkv_state=out_wkv, last_x=lx_m.to(sa.last_x.dtype)))
    return merged


def suppress_subspace(
    state: Sequence[LayerState],
    forget_bases: Sequence[torch.Tensor],
    protect_bases: Optional[Sequence[torch.Tensor]] = None,
) -> Tuple[List[LayerState], List[torch.Tensor]]:
    suppressed: List[LayerState] = []
    sidecars: List[torch.Tensor] = []
    for slot, st in enumerate(state):
        S = st.wkv_state.float()
        B_sz, H, D, _ = S.shape
        U_tgt = forget_bases[slot].to(device=S.device, dtype=torch.float32)
        S_new = torch.empty_like(S)
        C_new = torch.empty_like(S)
        for h in range(H):
            Ut = U_tgt[h]
            if protect_bases is not None:
                Up = protect_bases[slot][h].to(device=S.device, dtype=torch.float32)
                Qp, Rp = torch.linalg.qr(Up, mode="reduced")
                kp = Rp.diagonal().abs() > 1e-4
                Up_orth = Qp[:, kp] if kp.any() else Qp[:, :0]
                Ut = Ut - Up_orth @ (Up_orth.T @ Ut)
            Q, R_m = torch.linalg.qr(Ut, mode="reduced")
            keep = R_m.diagonal().abs() > 1e-4
            U_eff = Q[:, keep] if keep.any() else Q[:, :0]
            P_u = U_eff @ U_eff.T
            for b in range(B_sz):
                removed = P_u @ S[b, h]
                S_new[b, h] = S[b, h] - removed
                C_new[b, h] = removed
        suppressed.append(LayerState(wkv_state=S_new, last_x=st.last_x.clone()))
        sidecars.append(C_new)
    return suppressed, sidecars


def restore_subspace(
    suppressed_state: Sequence[LayerState],
    sidecars: Sequence[torch.Tensor],
) -> List[LayerState]:
    return [
        LayerState(
            wkv_state=st.wkv_state.float() + sc.to(device=st.wkv_state.device, dtype=torch.float32),
            last_x=st.last_x.clone(),
        )
        for st, sc in zip(suppressed_state, sidecars)
    ]


class SemanticDVRGate:
    def __init__(self, threshold: float = 0.12):
        self.threshold = float(threshold)
        self.prev_emb: Optional[torch.Tensor] = None

    def reset(self) -> None:
        self.prev_emb = None

    def step(self, embedding: torch.Tensor) -> Tuple[bool, float]:
        vec = F.normalize(embedding.detach().float().reshape(-1), p=2, dim=0)
        if self.prev_emb is None:
            self.prev_emb = vec
            return True, 1.0
        surprise = float(1.0 - torch.dot(vec, self.prev_emb.to(vec.device)).item())
        should_wake = surprise >= self.threshold
        self.prev_emb = vec
        return should_wake, surprise

def gdr_scan_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    scale: float = 1.0,
    allow_neg_eigval: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T, H, D = q.shape
    orig_dtype = v.dtype
    qf = q.float() * scale
    kf = k.float()
    vf = v.float()
    gf = g.float()
    bf = beta.float() * (2.0 if allow_neg_eigval else 1.0)

    if initial_state is not None:
        S = initial_state.to(device=q.device, dtype=torch.float32)
    else:
        S = torch.zeros(B, H, D, D, device=q.device, dtype=torch.float32)

    if T == 0:
        return torch.empty_like(v), S

    outs = []
    for t in range(T):
        qt = qf[:, t]
        kt = kf[:, t]
        vt = vf[:, t]
        gt = torch.exp(gf[:, t]).unsqueeze(-1).unsqueeze(-1)
        bt = bf[:, t].unsqueeze(-1)

        S = S * gt
        v_hat = torch.einsum("bhkv,bhk->bhv", S, kt)
        delta = (vt - v_hat) * bt
        S = S + torch.einsum("bhk,bhv->bhkv", kt, delta)
        outs.append(torch.einsum("bhkv,bhk->bhv", S, qt))

    out = torch.stack(outs, dim=1).to(orig_dtype)
    return out, S

def _run_gdr(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor],
    output_final_state: bool,
    scale: float = 1.0,
    use_ref: bool = False,
    allow_neg_eigval: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    B, T, H, D = q.shape
    if initial_state is not None:
        initial_state = initial_state.to(device=q.device, dtype=torch.float32)
    if T == 0:
        s_out = (initial_state.clone() if initial_state is not None else torch.zeros(B, H, D, D, device=q.device, dtype=torch.float32))
        return torch.empty_like(v), (s_out if output_final_state else None)

    target_dtype = v.dtype
    q = q.to(target_dtype)
    k = k.to(target_dtype)
    beta_eff = (beta * 2.0 if allow_neg_eigval else beta).to(target_dtype)

    if not use_ref and _FLA_GDR_AVAILABLE and q.is_cuda:
        h0 = initial_state.float().contiguous() if initial_state is not None else None
        o, ht = _fla_chunk_gdr(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            g=g.float().contiguous(),
            beta=beta_eff.contiguous(),
            scale=scale,
            initial_state=h0,
            output_final_state=output_final_state,
            allow_neg_eigval=False,
        )
        return o, ht

    needs_grad = torch.is_grad_enabled() and (
        q.requires_grad
        or k.requires_grad
        or v.requires_grad
        or g.requires_grad
        or beta.requires_grad
        or (initial_state is not None and initial_state.requires_grad)
    )
    if not use_ref and _TRITON_AVAILABLE and q.is_cuda:
        if needs_grad:
            return _GDRTritonFunction.apply(q, k, v, g, beta_eff, initial_state, output_final_state, scale)
        return _gdr_scan_triton_infer(
            q, k, v, g, beta_eff,
            initial_state=initial_state,
            output_final_state=output_final_state,
            scale=scale,
        )

    o, ht = gdr_scan_ref(
        q, k, v, g, beta_eff, initial_state=initial_state, scale=scale, allow_neg_eigval=False
    )
    return o, (ht if output_final_state else None)

def _init_multiscale_decay_bias(
    num_heads: int,
    min_half_life: float = 8.0,
    max_half_life: float = 4096.0,
) -> torch.Tensor:
    if num_heads == 1:
        half_lives = torch.tensor([math.sqrt(min_half_life * max_half_life)])
    else:
        log_min = math.log(min_half_life)
        log_max = math.log(max_half_life)
        half_lives = torch.exp(torch.linspace(log_min, log_max, num_heads))
    rates = math.log(2.0) / half_lives
    return torch.log(torch.expm1(rates))

def _find_modernbert_layers(model: nn.Module) -> nn.ModuleList:
    for attr in ("layers", "encoder", "model"):
        if hasattr(model, attr):
            obj = getattr(model, attr)
            if isinstance(obj, nn.ModuleList):
                return obj
            if hasattr(obj, "layers") and isinstance(obj.layers, nn.ModuleList):
                return obj.layers
    raise RuntimeError(f"Cannot locate encoder layers in {type(model).__name__}")

def _is_global_layer(config, layer_idx: int) -> bool:
    layer_types = getattr(config, "layer_types", None)
    if layer_types is not None and layer_idx < len(layer_types):
        return layer_types[layer_idx] == "full_attention"
    every_n = getattr(config, "global_attn_every_n_layers", 3)
    return (layer_idx % every_n) == 0

class PureHistoryDeltaLayer(nn.Module):
    def __init__(
        self,
        native_attn: nn.Module,
        hidden_size: int,
        layer_slot: int,
        is_global: bool,
        num_heads: int = 8,
        head_size: int = 64,
        min_half_life: float = 16.0,
        max_half_life: float = 8192.0,
        allow_neg_eigval: bool = True,
        init_res_gate: float = 0.08,
    ):
        super().__init__()
        self.native_attn = native_attn
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_size = head_size
        self.inner_dim = num_heads * head_size
        self.layer_slot = layer_slot
        self.is_global = is_global
        self.allow_neg_eigval = allow_neg_eigval

        self.delta_res_gate = nn.Parameter(torch.full((hidden_size,), init_res_gate))

        self.mu_q = nn.Parameter(torch.full((hidden_size,), -2.0))
        self.mu_k = nn.Parameter(torch.full((hidden_size,), -2.0))
        self.mu_v = nn.Parameter(torch.full((hidden_size,), -2.0))
        self.mu_d = nn.Parameter(torch.full((hidden_size,), -2.0))

        self.W_q = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.W_k = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.W_v = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.W_o = nn.Linear(self.inner_dim, hidden_size, bias=False)

        self.W_decay = nn.Linear(hidden_size, num_heads, bias=True)
        self.W_beta = nn.Linear(hidden_size, num_heads, bias=True)
        self.W_gate = nn.Linear(hidden_size, self.inner_dim, bias=True)

        self.o_norm = SoftRMSNorm(head_size, init_scale=0.5)
        self._init_params(min_half_life, max_half_life)

    def _init_params(self, min_half_life: float, max_half_life: float) -> None:
        q_w = k_w = v_w = o_w = None
        if hasattr(self.native_attn, "Wqkv"):
            fused = self.native_attn.Wqkv.weight.data
            C = fused.shape[1]
            if fused.shape[0] == 3 * C and C >= self.inner_dim:
                q_w = fused[: self.inner_dim, :C]
                k_w = fused[C : C + self.inner_dim, :C]
                v_w = fused[2 * C : 2 * C + self.inner_dim, :C]
        if hasattr(self.native_attn, "Wo"):
            wo = self.native_attn.Wo.weight.data
            if wo.shape[0] == self.hidden_size and wo.shape[1] >= self.inner_dim:
                o_w = wo[:, : self.inner_dim]

        for lin, src in [(self.W_q, q_w), (self.W_k, k_w), (self.W_v, v_w), (self.W_o, o_w)]:
            if src is not None:
                lin.weight.data.copy_(src)
            else:
                nn.init.orthogonal_(lin.weight, gain=0.5)

        nn.init.normal_(self.W_decay.weight, std=0.01)
        with torch.no_grad():
            hl_min = min_half_life * (2.0 if self.is_global else 1.0)
            hl_max = max_half_life * (2.0 if self.is_global else 1.0)
            self.W_decay.bias.copy_(_init_multiscale_decay_bias(self.num_heads, hl_min, hl_max))

        nn.init.normal_(self.W_beta.weight, std=0.01)
        nn.init.constant_(self.W_beta.bias, -1.0)
        if self.allow_neg_eigval and self.num_heads >= 2:
            with torch.no_grad():
                self.W_beta.bias[-2:].copy_(self.W_beta.bias.new_tensor([-3.9, -5.2]))
                self.W_beta.weight[-2:].zero_()
                self.W_decay.weight[-2:].zero_()

        nn.init.normal_(self.W_gate.weight, std=0.02)
        nn.init.constant_(self.W_gate.bias, 0.5)

    def _extract_valid_mask(
        self,
        B: int,
        T: int,
        device: torch.device,
        attention_mask: Optional[torch.Tensor],
        ctx: Optional[_ForwardStateContext],
    ) -> Optional[torch.Tensor]:
        if ctx is not None and ctx.token_mask is not None:
            vm = ctx.token_mask.to(device=device, dtype=torch.bool)
            if vm.shape == (B, T):
                return vm
        if attention_mask is None:
            return None
        if attention_mask.ndim == 2 and attention_mask.shape == (B, T):
            return attention_mask.to(device=device) > 0
        if attention_mask.ndim == 4 and attention_mask.shape[-2:] == (T, T):
            diag = torch.diagonal(attention_mask[:, 0], dim1=-2, dim2=-1)
            return diag if diag.dtype == torch.bool else (diag > -1.0)
        return None

    def _forward_shift(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
        prev_last_x: Optional[torch.Tensor],
    ) -> torch.Tensor:
        B, T, C = x.shape
        prefix = (
            prev_last_x.to(device=x.device, dtype=x.dtype)
            if prev_last_x is not None
            else x.new_zeros(B, 1, C)
        )
        if valid_mask is None:
            return torch.cat([prefix, x[:, :-1]], dim=1)

        src = torch.cat([prefix, x], dim=1)
        pos = torch.arange(1, T + 1, device=x.device).unsqueeze(0).expand(B, T)
        valid_idx = torch.where(valid_mask, pos, torch.zeros_like(pos))
        latest_le = torch.cummax(valid_idx, dim=1).values
        pred_idx = F.pad(latest_le[:, :-1], (1, 0), value=0)
        return src.gather(1, pred_idx.unsqueeze(-1).expand(B, T, C))

    def _last_valid_x(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
        prev_last_x: Optional[torch.Tensor],
    ) -> torch.Tensor:
        B, T, C = x.shape
        if valid_mask is None:
            return x[:, -1:]
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        masked_pos = torch.where(valid_mask, pos, torch.full_like(pos, -1))
        max_pos = masked_pos.max(dim=1).values
        has_any = (max_pos >= 0).view(B, 1, 1)
        safe_idx = max_pos.clamp(min=0)
        gathered = x[torch.arange(B, device=x.device), safe_idx].unsqueeze(1)
        fallback = (
            prev_last_x.to(device=x.device, dtype=x.dtype)
            if prev_last_x is not None
            else torch.zeros_like(gathered)
        )
        return torch.where(has_any, gathered, fallback)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        native_res = self.native_attn(hidden_states, attention_mask=attention_mask, **kwargs)
        if isinstance(native_res, tuple):
            native_out = native_res[0]
            native_rest = native_res[1:]
        else:
            native_out = native_res
            native_rest = None

        ctx = _STATE_CTX.get()
        if ctx is None:
            return native_res

        past_layer_state: Optional[LayerState] = None
        if ctx.past_states is not None and self.layer_slot < len(ctx.past_states):
            past_layer_state = ctx.past_states[self.layer_slot]

        init_wkv = past_layer_state.wkv_state if past_layer_state is not None else None
        prev_last_x = past_layer_state.last_x if past_layer_state is not None else None
        capture = ctx.capture_state
        use_ref = ctx.use_ref

        if init_wkv is None and not capture:
            return native_res

        B, T, C = hidden_states.shape
        H, D = self.num_heads, self.head_size
        valid_mask = self._extract_valid_mask(B, T, hidden_states.device, attention_mask, ctx)

        x_clean = (
            torch.where(valid_mask.unsqueeze(-1), hidden_states, torch.zeros_like(hidden_states))
            if valid_mask is not None
            else hidden_states
        )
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
            hist_normed = self.o_norm(o_hist).reshape(B, T, self.inner_dim)
            gate = torch.sigmoid(self.W_gate(x_clean)).to(hist_normed.dtype)
            hist_proj = self.W_o(hist_normed * gate)
            if valid_mask is not None:
                hist_proj = torch.where(valid_mask.unsqueeze(-1), hist_proj, torch.zeros_like(hist_proj))
            combined = native_out + (self.delta_res_gate.to(hist_proj.dtype) * hist_proj).to(native_out.dtype)
        else:
            combined = native_out

        if native_rest is not None:
            return (combined, *native_rest)
        return combined

class HareV2Model(nn.Module):
    def __init__(
        self,
        base_model: nn.Module,
        num_delta_heads: int = 8,
        delta_head_size: int = 64,
        colbert_dim: int = 128,
        min_half_life: float = 16.0,
        max_half_life: float = 8192.0,
        wrap_indices: Optional[Sequence[int]] = None,
        allow_neg_eigval: bool = True,
        init_res_gate: float = 0.08,
        has_salience_pooler: bool = False,
        salience_bottleneck: int = 128,
        salience_value_res: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.inner_model = base_model
        self.config = base_model.config
        self.num_delta_heads = num_delta_heads
        self.delta_head_size = delta_head_size
        self.colbert_dim = colbert_dim
        self.allow_neg_eigval = allow_neg_eigval

        layers = _find_modernbert_layers(self.inner_model)
        hidden_size = self.config.hidden_size

        if wrap_indices is None:
            wrap_indices = list(range(len(layers)))
        self.wrapped_layer_indices: List[int] = sorted(int(i) for i in wrap_indices)
        self.delta_layers: List[PureHistoryDeltaLayer] = []

        for slot, layer_idx in enumerate(self.wrapped_layer_indices):
            layer = layers[layer_idx]
            attn_name = None
            for cand in ("attn", "attention", "self_attn"):
                if hasattr(layer, cand):
                    attn_name = cand
                    break
            if attn_name is None:
                raise RuntimeError(f"Layer {layer_idx} has no attention attribute")
            old_attn = getattr(layer, attn_name)
            is_glob = _is_global_layer(self.config, layer_idx)
            p0 = next(old_attn.parameters())
            wrapped = PureHistoryDeltaLayer(
                native_attn=old_attn,
                hidden_size=hidden_size,
                layer_slot=slot,
                is_global=is_glob,
                num_heads=num_delta_heads,
                head_size=delta_head_size,
                min_half_life=min_half_life,
                max_half_life=max_half_life,
                allow_neg_eigval=allow_neg_eigval,
                init_res_gate=init_res_gate,
            ).to(device=p0.device, dtype=p0.dtype)
            setattr(layer, attn_name, wrapped)
            self.delta_layers.append(wrapped)

        p_base = next(self.inner_model.parameters())
        self.colbert_proj = nn.Linear(hidden_size, colbert_dim, bias=False).to(
            device=p_base.device, dtype=p_base.dtype
        )
        with torch.no_grad():
            self.colbert_proj.weight.zero_()
            eye = torch.eye(colbert_dim, device=p_base.device, dtype=p_base.dtype)
            self.colbert_proj.weight[:, :colbert_dim].copy_(eye)
        if has_salience_pooler:
            self.salience_pooler: Optional[SaliencePooler] = SaliencePooler(
                hidden_size=hidden_size,
                bottleneck=salience_bottleneck,
                use_value_res=salience_value_res,
            ).to(device=p_base.device, dtype=torch.float32)
        else:
            self.salience_pooler = None

    @property
    def num_state_layers(self) -> int:
        return len(self.delta_layers)

    def zero_state(self, batch_size: int = 1, device: Optional[torch.device | str] = None) -> List[LayerState]:
        p = next(self.inner_model.parameters())
        dev = p.device if device is None else torch.device(device)
        C = self.config.hidden_size
        return [
            LayerState(
                wkv_state=torch.zeros(
                    (batch_size, self.num_delta_heads, self.delta_head_size, self.delta_head_size),
                    dtype=torch.float32,
                    device=dev,
                ),
                last_x=torch.zeros((batch_size, 1, C), dtype=p.dtype, device=dev),
            )
            for _ in range(self.num_state_layers)
        ]

    def _validate_past_state(self, past_state: Optional[List[Optional[LayerState]]], batch_size: int) -> None:
        if past_state is None:
            return
        if len(past_state) != self.num_state_layers:
            raise ValueError(f"past_state length {len(past_state)} != {self.num_state_layers}")
        exp_wkv = (batch_size, self.num_delta_heads, self.delta_head_size, self.delta_head_size)
        exp_lx = (batch_size, 1, self.config.hidden_size)
        for idx, st in enumerate(past_state):
            if st is None:
                continue
            if tuple(st.wkv_state.shape) != exp_wkv:
                raise ValueError(f"past_state[{idx}].wkv_state shape {tuple(st.wkv_state.shape)} != {exp_wkv}")
            if tuple(st.last_x.shape) != exp_lx:
                raise ValueError(f"past_state[{idx}].last_x shape {tuple(st.last_x.shape)} != {exp_lx}")

    @classmethod
    def from_modernbert(
        cls,
        base_model_name: str = "Alibaba-NLP/gte-modernbert-base",
        num_delta_heads: int = 8,
        delta_head_size: int = 64,
        colbert_dim: int = 128,
        dtype: Optional[torch.dtype] = None,
        attn_implementation: str = "sdpa",
        allow_neg_eigval: bool = True,
        init_res_gate: float = 0.08,
    ) -> "HareV2Model":
        kwargs = {"trust_remote_code": True, "attn_implementation": attn_implementation}
        if dtype is not None:
            kwargs["dtype"] = dtype
        base = AutoModel.from_pretrained(base_model_name, **kwargs)
        return cls(
            base_model=base,
            num_delta_heads=num_delta_heads,
            delta_head_size=delta_head_size,
            colbert_dim=colbert_dim,
            allow_neg_eigval=allow_neg_eigval,
            init_res_gate=init_res_gate,
        )

    def encode_block(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_state: Optional[List[Optional[LayerState]]] = None,
        return_state: bool = True,
        position_ids: Optional[torch.Tensor] = None,
        use_ref: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[LayerState]]]:
        B, T = input_ids.shape
        self._validate_past_state(past_state, B)
        if T == 0:
            p = next(self.inner_model.parameters())
            empty_h = torch.empty((B, 0, self.config.hidden_size), device=input_ids.device, dtype=p.dtype)
            if not return_state:
                return empty_h, None
            if past_state is not None and all(s is not None for s in past_state):
                return empty_h, [s.to(input_ids.device) for s in past_state if s is not None]
            return empty_h, self.zero_state(B, device=input_ids.device)

        if attention_mask is None:
            attention_mask = torch.ones((B, T), device=input_ids.device, dtype=torch.long)

        ctx = _ForwardStateContext(
            token_mask=attention_mask,
            past_states=past_state,
            next_states=[None] * self.num_state_layers,
            capture_state=return_state,
            use_ref=use_ref,
        )
        tok = _STATE_CTX.set(ctx)
        try:
            kw = {"input_ids": input_ids, "attention_mask": attention_mask}
            if position_ids is not None:
                kw["position_ids"] = position_ids
            hidden = self.inner_model(**kw).last_hidden_state
        finally:
            _STATE_CTX.reset(tok)

        if return_state:
            if any(s is None for s in ctx.next_states):
                missing = [i for i, s in enumerate(ctx.next_states) if s is None]
                raise RuntimeError(f"State capture failed at slots {missing}")
            return hidden, ctx.next_states
        return hidden, None

    def _encode_block_flat_ckpt(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        use_ref_flag: bool,
        *flat_past: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        past_state: Optional[List[Optional[LayerState]]] = None
        if flat_past:
            n = self.num_state_layers
            assert len(flat_past) == 2 * n
            past_state = [
                LayerState(wkv_state=flat_past[2 * i], last_x=flat_past[2 * i + 1])
                for i in range(n)
            ]
        hidden, next_state = self.encode_block(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_state=past_state,
            return_state=True,
            use_ref=use_ref_flag,
        )
        assert next_state is not None
        out: List[torch.Tensor] = [hidden]
        for s in next_state:
            out.append(s.wkv_state)
            out.append(s.last_x)
        return tuple(out)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        use_ref: bool = False,
    ) -> torch.Tensor:
        hidden, _ = self.encode_block(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_state=None,
            return_state=False,
            position_ids=position_ids,
            use_ref=use_ref,
        )
        return hidden

    def encode_stream_blocks(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        block_size: int = 256,
        past_state: Optional[List[Optional[LayerState]]] = None,
        detach_state_between_blocks: bool = False,
        gradient_checkpointing: bool = False,
        use_ref: bool = False,
    ) -> Tuple[torch.Tensor, List[LayerState]]:
        if int(block_size) <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        block_size = int(block_size)
        B, T = input_ids.shape
        self._validate_past_state(past_state, B)
        if T == 0:
            h0, st0 = self.encode_block(input_ids, attention_mask, past_state=past_state, return_state=True, use_ref=use_ref)
            assert st0 is not None
            return h0, st0

        state: Optional[List[Optional[LayerState]]] = past_state
        h_blocks = []
        n = self.num_state_layers

        for start in range(0, T, block_size):
            end = min(start + block_size, T)
            b_ids = input_ids[:, start:end]
            b_mask = attention_mask[:, start:end]

            if gradient_checkpointing and torch.is_grad_enabled():
                flat_in: List[torch.Tensor] = []
                if state is not None:
                    for s in state:
                        assert s is not None
                        flat_in.append(s.wkv_state)
                        flat_in.append(s.last_x)
                res = _torch_checkpoint(
                    lambda ids, m, *st: self._encode_block_flat_ckpt(ids, m, use_ref, *st),
                    b_ids,
                    b_mask,
                    *flat_in,
                    use_reentrant=False,
                )
                h_b = res[0]
                next_state = [
                    LayerState(wkv_state=res[1 + 2 * i], last_x=res[2 + 2 * i])
                    for i in range(n)
                ]
            else:
                h_b, next_state = self.encode_block(
                    input_ids=b_ids,
                    attention_mask=b_mask,
                    past_state=state,
                    return_state=True,
                    use_ref=use_ref,
                )
                assert next_state is not None

            h_blocks.append(h_b)
            state = [s.detach() for s in next_state] if detach_state_between_blocks else next_state

        assert state is not None
        return torch.cat(h_blocks, dim=1), state

    def project_colbert(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_dev = hidden_states.device
        w = self.colbert_proj.weight
        x = hidden_states.to(device=w.device, dtype=w.dtype)
        return F.normalize(self.colbert_proj(x).float(), p=2, dim=-1).to(orig_dev)

    @staticmethod
    def mean_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hidden_states.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return F.normalize(pooled, p=2, dim=-1)

    def salience_pool(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.salience_pooler is not None:
            return self.salience_pooler(hidden_states, attention_mask)
        if attention_mask is None:
            attention_mask = torch.ones(hidden_states.shape[:2], device=hidden_states.device, dtype=torch.long)
        return self.mean_pool(hidden_states, attention_mask)

    @torch.no_grad()
    def extract_key_subspace(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        rank: int = 16,
        block_size: int = 256,
    ) -> List[torch.Tensor]:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        captured_k: Dict[int, List[torch.Tensor]] = {}
        handles = []
        for slot, layer in enumerate(self.delta_layers):
            def _make_hook(sl: int, lyr: PureHistoryDeltaLayer):
                def _hk(mod, args):
                    hs = args[0]
                    B, T, C = hs.shape
                    H, D = lyr.num_heads, lyr.head_size
                    x_prev = torch.cat([hs.new_zeros(B, 1, C), hs[:, :-1]], dim=1)
                    xk = hs + (x_prev - hs) * torch.sigmoid(lyr.mu_k).to(hs.dtype)
                    k = F.normalize(lyr.W_k(xk).view(B, T, H, D).float(), p=2, dim=-1, eps=1e-6)
                    captured_k.setdefault(sl, []).append(k.detach())
                return _hk
            handles.append(layer.register_forward_pre_hook(_make_hook(slot, layer)))
        try:
            self.encode_stream_blocks(input_ids, attention_mask, block_size=block_size, detach_state_between_blocks=True)
        finally:
            for h in handles:
                h.remove()
        valid = attention_mask[0].to(dtype=torch.bool)
        bases: List[torch.Tensor] = []
        for slot in range(self.num_state_layers):
            k_t = torch.cat(captured_k[slot], dim=1)[0]
            if valid.shape[0] == k_t.shape[0] and valid.any():
                k_t = k_t[valid]
            T_len, H, D = k_t.shape
            rk = min(max(int(rank), 1), T_len, D)
            u_heads = []
            for h in range(H):
                U, _, _ = torch.linalg.svd(k_t[:, h, :].T, full_matrices=False)
                u_heads.append(U[:, :rk])
            bases.append(torch.stack(u_heads, dim=0))
        return bases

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
        p = next(self.inner_model.parameters())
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

    def split_adapter_and_backbone_params(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        adapter_ids = {id(p) for p in self.colbert_proj.parameters()}
        for dl in self.delta_layers:
            native_ids = {id(p) for p in dl.native_attn.parameters()}
            for p in dl.parameters():
                if id(p) not in native_ids:
                    adapter_ids.add(id(p))
        adapter_params, backbone_params = [], []
        for p in self.parameters():
            if id(p) in adapter_ids:
                adapter_params.append(p)
            else:
                backbone_params.append(p)
        return adapter_params, backbone_params

    def state_bytes_per_stream(self, bf16_state: bool = False) -> int:
        elem = 2 if bf16_state else 4
        lx_elem = 2 if bf16_state else next(self.inner_model.parameters()).element_size()
        wkv = self.num_state_layers * self.num_delta_heads * self.delta_head_size * self.delta_head_size * elem
        lx = self.num_state_layers * self.config.hidden_size * lx_elem
        return wkv + lx

    def gate_diagnostics(self) -> Dict[str, object]:
        local_gates, global_gates = [], []
        for idx, dl in zip(self.wrapped_layer_indices, self.delta_layers):
            g_abs = dl.delta_res_gate.detach().float().abs().mean().item()
            if dl.is_global:
                global_gates.append((idx, round(g_abs, 4)))
            else:
                local_gates.append((idx, round(g_abs, 4)))
        return {"global_8": global_gates, "local_14": local_gates}
