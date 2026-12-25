from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModel, AutoTokenizer

from eval.metrics import (
    filter_verified_same_relation,
    paired_binary_report,
    paired_continuous_report,
    tie_averaged_ndcg10,
)
from eval.wy_block import patch_hare_shared_wy
from model.hare_v2 import HareV2Model


def split_sentences(text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if len(s.strip()) >= 25]


def norm_ans(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def build_timeqa_split(split_name: str, max_entities: int) -> List[dict]:
    ds = load_dataset("hugosousa/TimeQA", split=split_name)
    by_idx: Dict[str, list] = {}
    for row in ds:
        idx = str(row.get("idx", ""))
        parts = idx.split("#")
        if len(parts) < 3:
            continue
        ent_key = parts[0] + "#" + parts[1]
        prop = parts[1]
        q = str(row.get("question", "")).strip()
        tgs = [str(t).strip() for t in (row.get("targets") or []) if str(t).strip()]
        ctx = str(row.get("context", "")).strip()
        m = re.search(r"(?:from\s+|in\s+|between\s+)(\d{4})", q)
        if not m or not tgs:
            continue
        ans = tgs[0]
        if len(ans) < 3 or ans.lower() in {"none", "no", "yes", "unknown", "n/a"}:
            continue
        by_idx.setdefault(ent_key, []).append((int(m.group(1)), q, ans, ctx, prop))

    items: List[dict] = []
    seen_ent = set()
    for ent_key, recs in by_idx.items():
        if len(items) >= max_entities:
            break
        recs.sort(key=lambda x: x[0])
        chosen = None
        for i in range(len(recs)):
            for j in range(len(recs) - 1, i, -1):
                y1, q1, a1, ctx1, prop = recs[i]
                y2, q2, a2, _, _ = recs[j]
                if y2 <= y1 or norm_ans(a1) == norm_ans(a2):
                    continue
                if norm_ans(a1) in norm_ans(a2) or norm_ans(a2) in norm_ans(a1):
                    continue
                sents = split_sentences(ctx1)
                s_old = next((s for s in sents if a1.lower() in s.lower() and a2.lower() not in s.lower()), None)
                s_new = next((s for s in sents if a2.lower() in s.lower() and a1.lower() not in s.lower()), None)
                if s_old and s_new and s_old != s_new:
                    chosen = (y1, q1, a1, s_old, y2, q2, a2, s_new, prop)
                    break
            if chosen:
                break
        if not chosen:
            continue
        y1, q1, a1, s_old, y2, q2, a2, s_new, prop = chosen
        ent_name = ent_key.split("#")[0].replace("_", " ").strip()
        if ent_name.lower() in seen_ent:
            continue
        seen_ent.add(ent_name.lower())
        q_curr = re.sub(r"\s+(?:from|in|between|during|as of)\s+\d{4}(?:\s*(?:to|and|-)\s*\d{4})?", "", q2, flags=re.I).strip()
        if not q_curr.endswith("?"):
            q_curr = q_curr.rstrip(".") + "?"
        items.append({
            "entity": ent_name,
            "rel": prop,
            "ans_old": a1,
            "ans_new": a2,
            "sent_old": s_old[:320],
            "sent_new": s_new[:320],
            "query": f"Latest record for {ent_name}: {q_curr}",
            "cand_old": f"{ent_name}: {a1}",
            "cand_new": f"{ent_name}: {a2}",
        })
    return items


def load_timeqa_splits(timeqa_json: Optional[Path]) -> Tuple[List[dict], List[dict]]:
    if timeqa_json is not None and timeqa_json.exists():
        data = json.loads(timeqa_json.read_text(encoding="utf-8"))
        return data["train"], data["test"]
    return build_timeqa_split("train", 900), build_timeqa_split("test", 300)


def load_wiki_fillers(tok, n_train: int = 200, n_eval: int = 120) -> Tuple[List[str], List[str]]:
    ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    tr_chunks: List[str] = []
    ev_chunks: List[str] = []
    for row in ds:
        txt = str(row.get("text", "")).strip()
        if len(txt) < 3000:
            continue
        is_eval = (int(hashlib.md5(txt[:256].encode("utf-8")).hexdigest(), 16) % 10) == 0
        if is_eval and len(ev_chunks) >= n_eval:
            continue
        if (not is_eval) and len(tr_chunks) >= n_train:
            continue
        ids = tok.encode(txt, add_special_tokens=False, truncation=True, max_length=256)
        if len(ids) < 240:
            continue
        chunk = tok.decode(ids[:256], skip_special_tokens=True)
        if is_eval:
            ev_chunks.append(chunk)
        else:
            tr_chunks.append(chunk)
        if len(tr_chunks) >= n_train and len(ev_chunks) >= n_eval:
            break
    return tr_chunks, ev_chunks


def make_sym_train_episode(
    rng: random.Random,
    pool: List[dict],
    wiki_chunks: List[str],
    n_fill_pre: int,
    n_fill_post: int,
    no_update: bool = False,
) -> dict:
    e1, e2, d1, d2 = rng.sample(pool, 4)
    init_chunks = [f"{e1['entity']}: {e1['sent_old']}", f"{e2['entity']}: {e2['sent_old']}"]
    if rng.random() < 0.5:
        init_chunks.reverse()
    pre = [rng.choice(wiki_chunks) for _ in range(n_fill_pre)]
    post = [rng.choice(wiki_chunks) for _ in range(n_fill_post)]
    upd_first = rng.random() < 0.5
    if no_update:
        upd_chunk = rng.choice(wiki_chunks)
        cands_1 = [e1["cand_old"], e1["cand_new"], d1["cand_old"]]
        cands_2 = [e2["cand_old"], e2["cand_new"], d2["cand_old"]]
    elif upd_first:
        upd_chunk = f"Later update on {e1['entity']}: {e1['sent_new']}"
        cands_1 = [e1["cand_new"], e1["cand_old"], d1["cand_old"]]
        cands_2 = [e2["cand_old"], e2["cand_new"], d2["cand_old"]]
    else:
        upd_chunk = f"Later update on {e2['entity']}: {e2['sent_new']}"
        cands_1 = [e1["cand_old"], e1["cand_new"], d1["cand_old"]]
        cands_2 = [e2["cand_new"], e2["cand_old"], d2["cand_old"]]
    close_ents = [e1["entity"], e2["entity"]]
    if rng.random() < 0.5:
        close_ents.reverse()
    return {
        "prefix_chunks": init_chunks + pre + [upd_chunk] + post,
        "close": f"Latest archived profile summary covering {close_ents[0]} and {close_ents[1]}.",
        "cands_1": cands_1,
        "cands_2": cands_2,
    }


def build_sym_eval_pairs(
    tq_pool: List[dict],
    ev_wiki: List[str],
    n_fill: int,
    seed: int,
    n_episodes: int = 120,
    disjoint_entities: bool = False,
) -> List[dict]:
    rng = random.Random(seed)
    pairs: List[dict] = []
    if disjoint_entities:
        pool = list(tq_pool)
        rng.shuffle(pool)
        n_pairs = min(n_episodes, len(pool) // 2)
        for i in range(n_pairs):
            e1 = pool[2 * i]
            e2 = pool[2 * i + 1]
            d1 = pool[(2 * i + 2) % len(pool)]
            d2 = pool[(2 * i + 3) % len(pool)]
            init_chunks = [f"{e1['entity']}: {e1['sent_old']}", f"{e2['entity']}: {e2['sent_old']}"]
            if rng.random() < 0.5:
                init_chunks.reverse()
            pre = [rng.choice(ev_wiki) for _ in range(n_fill)]
            post = [rng.choice(ev_wiki) for _ in range(n_fill)]
            upd_a = f"Later update on {e1['entity']}: {e1['sent_new']}"
            upd_b = f"Later update on {e2['entity']}: {e2['sent_new']}"
            close_ents = [e1["entity"], e2["entity"]]
            if rng.random() < 0.5:
                close_ents.reverse()
            pairs.append({
                "e1": e1["entity"],
                "e2": e2["entity"],
                "pfx_a": init_chunks + pre + [upd_a] + post,
                "pfx_b": init_chunks + pre + [upd_b] + post,
                "close": f"Latest archived profile summary covering {close_ents[0]} and {close_ents[1]}.",
                "cands_e1": [e1["cand_new"], e1["cand_old"], d1["cand_old"]],
                "cands_e2": [e2["cand_old"], e2["cand_new"], d2["cand_old"]],
            })
    else:
        for _ in range(n_episodes):
            e1, e2, d1, d2 = rng.sample(tq_pool, 4)
            init_chunks = [f"{e1['entity']}: {e1['sent_old']}", f"{e2['entity']}: {e2['sent_old']}"]
            if rng.random() < 0.5:
                init_chunks.reverse()
            pre = [rng.choice(ev_wiki) for _ in range(n_fill)]
            post = [rng.choice(ev_wiki) for _ in range(n_fill)]
            upd_a = f"Later update on {e1['entity']}: {e1['sent_new']}"
            upd_b = f"Later update on {e2['entity']}: {e2['sent_new']}"
            close_ents = [e1["entity"], e2["entity"]]
            if rng.random() < 0.5:
                close_ents.reverse()
            pairs.append({
                "e1": e1["entity"],
                "e2": e2["entity"],
                "pfx_a": init_chunks + pre + [upd_a] + post,
                "pfx_b": init_chunks + pre + [upd_b] + post,
                "close": f"Latest archived profile summary covering {close_ents[0]} and {close_ents[1]}.",
                "cands_e1": [e1["cand_new"], e1["cand_old"], d1["cand_old"]],
                "cands_e2": [e2["cand_old"], e2["cand_new"], d2["cand_old"]],
            })
    return pairs


def _chunk_age_features(num_chunks: int, bsz: int, device: torch.device) -> torch.Tensor:
    feats = []
    for ci in range(num_chunks):
        pos_norm = float(ci) / float(max(num_chunks - 1, 1))
        age_norm = 1.0 - pos_norm
        is_init = 1.0 if ci <= 1 else 0.0
        log_age = math.log1p(num_chunks - 1 - ci) / 3.0
        feats.append([pos_norm, age_norm, is_init, log_age])
    return torch.tensor(feats, dtype=torch.float32, device=device).unsqueeze(0).expand(bsz, num_chunks, 4)


class ChunkCrossAttnCache1L(nn.Module):
    def __init__(self, dim: int = 768, n_heads: int = 8):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.age_mlp = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, dim))
        self.age_logit = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 1))
        self.sim_scale = nn.Parameter(torch.tensor(12.0))
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.q_proj.weight)
        nn.init.eye_(self.k_proj.weight)
        nn.init.eye_(self.v_proj.weight)
        self.attn_scale = nn.Parameter(torch.tensor(0.35))
        self.out_mlp = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        nn.init.zeros_(self.out_mlp[-1].weight)
        nn.init.zeros_(self.out_mlp[-1].bias)
        self.ctx_gate = nn.Parameter(torch.tensor(0.9))
        self.mlp_gate = nn.Parameter(torch.tensor(0.25))

    def forward(self, close_emb: torch.Tensor, chunk_embs: torch.Tensor) -> torch.Tensor:
        bsz, n_c, _ = chunk_embs.shape
        ages = _chunk_age_features(n_c, bsz, chunk_embs.device)
        age_vec = self.age_mlp(ages)
        age_b = self.age_logit(ages).squeeze(-1)
        base_sim = torch.einsum("bd,bmd->bm", close_emb, chunk_embs)
        q = self.q_proj(close_emb).view(bsz, self.n_heads, self.head_dim)
        k = self.k_proj(chunk_embs + 0.1 * age_vec).view(bsz, n_c, self.n_heads, self.head_dim)
        learned_sim = torch.einsum("bhd,bmhd->bmh", q, k).mean(dim=-1) / math.sqrt(self.head_dim)
        w = torch.softmax(self.sim_scale * base_sim + self.attn_scale * learned_sim + age_b, dim=-1)
        ctx = torch.einsum("bm,bmd->bd", w, self.v_proj(chunk_embs))
        delta = self.out_mlp(torch.cat([close_emb, ctx], dim=-1))
        return F.normalize(close_emb + self.ctx_gate * ctx + self.mlp_gate * delta, p=2, dim=-1)


class ChunkSelfAttnCache2L(nn.Module):
    def __init__(self, dim: int = 768, n_heads: int = 8, n_layers: int = 2):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.age_in = nn.Sequential(nn.Linear(4, 128), nn.GELU(), nn.Linear(128, dim))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=n_heads,
            dim_feedforward=dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cache_sa = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.sa_gate = nn.Parameter(torch.tensor(0.05))
        self.sim_scale = nn.Parameter(torch.tensor(12.0))
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.q_proj.weight)
        nn.init.eye_(self.k_proj.weight)
        nn.init.eye_(self.v_proj.weight)
        self.attn_scale = nn.Parameter(torch.tensor(0.35))
        self.age_logit = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 1))
        self.out_mlp = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        nn.init.zeros_(self.out_mlp[-1].weight)
        nn.init.zeros_(self.out_mlp[-1].bias)
        self.ctx_gate = nn.Parameter(torch.tensor(0.9))
        self.mlp_gate = nn.Parameter(torch.tensor(0.25))

    def forward(self, close_emb: torch.Tensor, chunk_embs: torch.Tensor) -> torch.Tensor:
        bsz, n_c, _ = chunk_embs.shape
        ages = _chunk_age_features(n_c, bsz, chunk_embs.device)
        sa_out = self.cache_sa(chunk_embs + 0.1 * self.age_in(ages))
        mem = chunk_embs + self.sa_gate * (sa_out - chunk_embs)
        age_b = self.age_logit(ages).squeeze(-1)
        base_sim = torch.einsum("bd,bmd->bm", close_emb, mem)
        q = self.q_proj(close_emb).view(bsz, self.n_heads, self.head_dim)
        k = self.k_proj(mem).view(bsz, n_c, self.n_heads, self.head_dim)
        learned_sim = torch.einsum("bhd,bmhd->bmh", q, k).mean(dim=-1) / math.sqrt(self.head_dim)
        w = torch.softmax(self.sim_scale * base_sim + self.attn_scale * learned_sim + age_b, dim=-1)
        ctx = torch.einsum("bm,bmd->bd", w, self.v_proj(mem))
        delta = self.out_mlp(torch.cat([close_emb, ctx], dim=-1))
        return F.normalize(close_emb + self.ctx_gate * ctx + self.mlp_gate * delta, p=2, dim=-1)


class FullHistoryTokenCache2L(nn.Module):
    def __init__(self, tok_dim: int = 128, out_dim: int = 768, n_heads: int = 8, init_proj_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.tok_dim = tok_dim
        self.out_dim = out_dim
        self.n_heads = n_heads
        self.head_dim = tok_dim // n_heads
        self.age_in = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, tok_dim))
        self.sa_norm1 = nn.LayerNorm(tok_dim)
        self.sa_qkv1 = nn.Linear(tok_dim, tok_dim * 3, bias=False)
        self.sa_o1 = nn.Linear(tok_dim, tok_dim, bias=False)
        self.sa_ff1 = nn.Sequential(nn.LayerNorm(tok_dim), nn.Linear(tok_dim, tok_dim * 4), nn.GELU(), nn.Linear(tok_dim * 4, tok_dim))
        self.sa_norm2 = nn.LayerNorm(tok_dim)
        self.sa_qkv2 = nn.Linear(tok_dim, tok_dim * 3, bias=False)
        self.sa_o2 = nn.Linear(tok_dim, tok_dim, bias=False)
        self.sa_ff2 = nn.Sequential(nn.LayerNorm(tok_dim), nn.Linear(tok_dim, tok_dim * 4), nn.GELU(), nn.Linear(tok_dim * 4, tok_dim))
        self.sa_gate = nn.Parameter(torch.tensor(0.05))
        self.sim_scale = nn.Parameter(torch.tensor(12.0))
        self.attn_scale = nn.Parameter(torch.tensor(0.35))
        self.q_down = nn.Linear(out_dim, tok_dim, bias=False)
        self.q_proj = nn.Linear(tok_dim, tok_dim, bias=False)
        self.k_proj = nn.Linear(tok_dim, tok_dim, bias=False)
        self.v_proj = nn.Linear(tok_dim, out_dim, bias=False)
        nn.init.eye_(self.q_proj.weight)
        nn.init.eye_(self.k_proj.weight)
        if init_proj_weight is not None:
            with torch.no_grad():
                w_p = init_proj_weight.detach().float()
                self.q_down.weight.copy_(w_p)
                self.v_proj.weight.copy_(torch.linalg.pinv(w_p))
        self.age_logit = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 1))
        self.out_mlp = nn.Sequential(
            nn.LayerNorm(out_dim * 2),
            nn.Linear(out_dim * 2, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        nn.init.zeros_(self.out_mlp[-1].weight)
        nn.init.zeros_(self.out_mlp[-1].bias)
        self.ctx_gate = nn.Parameter(torch.tensor(0.9))
        self.mlp_gate = nn.Parameter(torch.tensor(0.25))

    def _sdpa_block(self, x: torch.Tensor, mask: torch.Tensor, norm: nn.Module, qkv: nn.Module, out_p: nn.Module, ff: nn.Module) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = norm(x)
        qkv_t = qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q = qkv_t[:, :, 0].transpose(1, 2)
        k = qkv_t[:, :, 1].transpose(1, 2)
        v = qkv_t[:, :, 2].transpose(1, 2)
        attn_m = mask[:, None, None, :].expand(bsz, 1, seq_len, seq_len)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_m)
        x = x + out_p(o.transpose(1, 2).reshape(bsz, seq_len, dim))
        return x + ff(x)

    def forward(self, close_emb: torch.Tensor, tok_embs: torch.Tensor, tok_ages: torch.Tensor, tok_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = tok_embs.shape
        h_sa = tok_embs + 0.1 * self.age_in(tok_ages)
        h_sa = self._sdpa_block(h_sa, tok_mask, self.sa_norm1, self.sa_qkv1, self.sa_o1, self.sa_ff1)
        h_sa = self._sdpa_block(h_sa, tok_mask, self.sa_norm2, self.sa_qkv2, self.sa_o2, self.sa_ff2)
        mem = tok_embs + self.sa_gate * (h_sa - tok_embs)
        q128 = F.normalize(self.q_down(close_emb), p=2, dim=-1)
        base_sim = torch.einsum("bd,bld->bl", q128, mem)
        q = self.q_proj(q128).view(bsz, self.n_heads, self.head_dim)
        k = self.k_proj(mem).view(bsz, seq_len, self.n_heads, self.head_dim)
        learned_sim = torch.einsum("bhd,blhd->blh", q, k).mean(dim=-1) / math.sqrt(self.head_dim)
        logits = self.sim_scale * base_sim + self.attn_scale * learned_sim + self.age_logit(tok_ages).squeeze(-1)
        logits = logits.masked_fill(~tok_mask, -1e4)
        w = torch.softmax(logits, dim=-1)
        ctx = torch.einsum("bl,bld->bd", w, self.v_proj(mem))
        delta = self.out_mlp(torch.cat([close_emb, ctx], dim=-1))
        return F.normalize(close_emb + self.ctx_gate * ctx + self.mlp_gate * delta, p=2, dim=-1)


@torch.no_grad()
def encode_standalone(model: HareV2Model, tok, texts: List[str], max_len: int, device: str) -> torch.Tensor:
    enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    ids, msk = enc["input_ids"].to(device), enc["attention_mask"].to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h, _ = model.encode_block(ids, msk, past_state=None, return_state=False)
    return model.mean_pool(h.float(), msk).float()


@torch.no_grad()
def encode_chunk_and_128d(model: HareV2Model, tok, texts: List[str], max_len: int, device: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    ids, msk = enc["input_ids"].to(device), enc["attention_mask"].to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h, _ = model.encode_block(ids, msk, past_state=None, return_state=False)
        t128 = F.normalize(model.colbert_proj(h.float()), p=2, dim=-1)
    c768 = model.mean_pool(h.float(), msk)
    return c768.float(), t128.float(), msk.bool()


def pack_full_history_tokens(
    tok_chunks: List[torch.Tensor],
    msk_chunks: List[torch.Tensor],
    max_tokens: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    bsz = tok_chunks[0].size(0)
    n_c = len(tok_chunks)
    dim = tok_chunks[0].size(2)
    device = tok_chunks[0].device
    per_item_t: List[torch.Tensor] = []
    per_item_a: List[torch.Tensor] = []
    raw_counts: List[int] = []
    kept_counts: List[int] = []
    init_retained = 0
    upd_retained = 0
    upd_idx = 2 + (n_c - 3) // 2

    for bi in range(bsz):
        t_parts = []
        a_parts = []
        init_tok_n = 0
        upd_tok_n = 0
        for ci, (tc, mc) in enumerate(zip(tok_chunks, msk_chunks)):
            valid = mc[bi]
            n_v = int(valid.sum().item())
            if n_v == 0:
                continue
            pos_norm = float(ci) / float(max(n_c - 1, 1))
            age_norm = 1.0 - pos_norm
            is_init = 1.0 if ci <= 1 else 0.0
            log_age = math.log1p(n_c - 1 - ci) / 3.0
            t_parts.append(tc[bi, valid])
            a_parts.append(torch.tensor([pos_norm, age_norm, is_init, log_age], dtype=torch.float32, device=device).unsqueeze(0).expand(n_v, 4))
            if ci <= 1:
                init_tok_n += n_v
            if ci == upd_idx:
                upd_tok_n += n_v
        t_cat = torch.cat(t_parts, dim=0)
        a_cat = torch.cat(a_parts, dim=0)
        raw_n = t_cat.size(0)
        raw_counts.append(raw_n)
        if raw_n > max_tokens:
            t_cat = t_cat[-max_tokens:]
            a_cat = a_cat[-max_tokens:]
            kept_n = max_tokens
            upd_retained += 1
        else:
            kept_n = raw_n
            init_retained += 1
            upd_retained += 1
        kept_counts.append(kept_n)
        per_item_t.append(t_cat)
        per_item_a.append(a_cat)

    max_l = max(kept_counts)
    out_t = torch.zeros(bsz, max_l, dim, dtype=torch.float32, device=device)
    out_a = torch.zeros(bsz, max_l, 4, dtype=torch.float32, device=device)
    out_m = torch.zeros(bsz, max_l, dtype=torch.bool, device=device)
    for bi in range(bsz):
        l_i = kept_counts[bi]
        out_t[bi, :l_i] = per_item_t[bi]
        out_a[bi, :l_i] = per_item_a[bi]
        out_m[bi, :l_i] = True

    stats = {
        "raw_tokens": raw_counts,
        "kept_tokens": kept_counts,
        "init_retained": init_retained,
        "upd_retained": upd_retained,
        "truncated_items": sum(1 for r, k in zip(raw_counts, kept_counts) if k < r),
    }
    return out_t, out_a, out_m, stats


def train_symmetric_caches(
    base_model: HareV2Model,
    tok,
    tq_train: List[dict],
    tr_wiki: List[str],
    device: str,
    steps: int,
    seed: int,
) -> Tuple[ChunkCrossAttnCache1L, ChunkSelfAttnCache2L, FullHistoryTokenCache2L]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    c1_net = ChunkCrossAttnCache1L(dim=768, n_heads=8).to(device)
    c2_net = ChunkSelfAttnCache2L(dim=768, n_heads=8, n_layers=2).to(device)
    tk_net = FullHistoryTokenCache2L(tok_dim=128, out_dim=768, n_heads=8, init_proj_weight=base_model.colbert_proj.weight).to(device)

    opt_c1 = torch.optim.AdamW(c1_net.parameters(), lr=4.5e-4, weight_decay=0.01)
    opt_c2 = torch.optim.AdamW(c2_net.parameters(), lr=3.0e-4, weight_decay=0.01)
    opt_tk = torch.optim.AdamW(tk_net.parameters(), lr=4.5e-4, weight_decay=0.01)
    sch_c1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c1, T_max=steps, eta_min=5.0e-5)
    sch_c2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c2, T_max=steps, eta_min=3.0e-5)
    sch_tk = torch.optim.lr_scheduler.CosineAnnealingLR(opt_tk, T_max=steps, eta_min=5.0e-5)
    rng = random.Random(seed)
    base_model.eval()
    c1_net.train()
    c2_net.train()
    tk_net.train()
    t0 = time.time()

    for step in range(1, steps + 1):
        n_fill = rng.choice([1, 2, 4])
        bsz = 8 if n_fill <= 2 else 6
        eps = [make_sym_train_episode(rng, tq_train, tr_wiki, n_fill_pre=n_fill, n_fill_post=n_fill, no_update=(rng.random() < 0.20)) for _ in range(bsz)]
        n_c = len(eps[0]["prefix_chunks"])
        c_list, t_list, m_list = [], [], []
        for ci in range(n_c):
            ml = 128 if (ci <= 1 or ci == 2 + n_fill) else 256
            c768, t128, msk = encode_chunk_and_128d(base_model, tok, [e["prefix_chunks"][ci] for e in eps], ml, device)
            c_list.append(c768)
            t_list.append(t128)
            m_list.append(msk)
        c_mat = torch.stack(c_list, dim=1)
        all_t, all_a, all_m, _ = pack_full_history_tokens(t_list, m_list, max_tokens=4096)
        cl_emb = encode_standalone(base_model, tok, [e["close"] for e in eps], 96, device)
        cand1 = encode_standalone(base_model, tok, [c for e in eps for c in e["cands_1"]], 96, device).view(bsz, 3, -1)
        cand2 = encode_standalone(base_model, tok, [c for e in eps for c in e["cands_2"]], 96, device).view(bsz, 3, -1)
        tgt = torch.zeros(bsz, dtype=torch.long, device=device)

        for net, opt, sch, is_tok in (
            (c1_net, opt_c1, sch_c1, False),
            (c2_net, opt_c2, sch_c2, False),
            (tk_net, opt_tk, sch_tk, True),
        ):
            opt.zero_grad(set_to_none=True)
            out_e = net(cl_emb, all_t, all_a, all_m) if is_tok else net(cl_emb, c_mat)
            loss = 0.5 * (
                F.cross_entropy(torch.einsum("bd,bkd->bk", out_e, cand1) / 0.04, tgt)
                + F.cross_entropy(torch.einsum("bd,bkd->bk", out_e, cand2) / 0.04, tgt)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sch.step()
            if net is c1_net:
                l_c1 = loss.item()
            elif net is c2_net:
                l_c2 = loss.item()
            else:
                l_tk = loss.item()

        if step in (1, steps // 2, steps):
            print(f"  [Caches seed={seed} step {step:3d}/{steps} {time.time()-t0:5.1f}s] c1={l_c1:.4f} c2_sa={l_c2:.4f} tok2L={l_tk:.4f}", flush=True)

    c1_net.eval()
    c2_net.eval()
    tk_net.eval()
    return c1_net, c2_net, tk_net


def train_hare_symmetric(
    model: HareV2Model,
    init_sd: dict,
    tok,
    tq_train: List[dict],
    tr_wiki: List[str],
    device: str,
    steps: int,
    seed: int,
) -> float:
    model.load_state_dict({k: v for k, v in init_sd.items() if not k.startswith("salience_pooler.")}, strict=False)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    ap, bp = model.split_adapter_and_backbone_params()
    colbert_ids = {id(p) for n, p in model.named_parameters() if "colbert_proj" in n}
    for p in bp:
        p.requires_grad_(False)
    train_ap = []
    for p in ap:
        if id(p) in colbert_ids:
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)
            train_ap.append(p)
    init_cpu = [p.detach().cpu().clone() for p in train_ap]
    gate_ids = {id(dl.delta_res_gate) for dl in model.delta_layers}
    opt = torch.optim.AdamW([
        {"params": [p for p in train_ap if id(p) not in gate_ids], "lr": 9.0e-4, "weight_decay": 0.01},
        {"params": [p for p in train_ap if id(p) in gate_ids], "lr": 2.5e-3, "weight_decay": 0.0},
    ])

    def lr_fn(st_idx: int) -> float:
        if st_idx < 20:
            return float(st_idx + 1) / 20.0
        if st_idx < int(steps * 0.73):
            return 1.0
        prog = float(st_idx - int(steps * 0.73)) / float(max(1, steps - int(steps * 0.73)))
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    rng = random.Random(seed)
    model.train()
    t0 = time.time()

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        if step <= steps // 3:
            n_fill, fill_ml, bsz = 0, 64, 8
        elif step <= (2 * steps) // 3:
            n_fill, fill_ml, bsz = 1, 128, 6
        else:
            n_fill, fill_ml, bsz = 1, 256, 4
        eps = [make_sym_train_episode(rng, tq_train, tr_wiki, n_fill_pre=n_fill, n_fill_post=n_fill, no_update=(rng.random() < 0.25)) for _ in range(bsz)]
        n_c = len(eps[0]["prefix_chunks"])
        st = None
        for ci in range(n_c):
            ml = 128 if (ci <= 1 or ci == 2 + n_fill) else fill_ml
            enc = tok([e["prefix_chunks"][ci] for e in eps], padding=True, truncation=True, max_length=ml, return_tensors="pt")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, st = model.encode_block(enc["input_ids"].to(device), enc["attention_mask"].to(device), past_state=st, return_state=True)
        cl_enc = tok([e["close"] for e in eps], padding=True, truncation=True, max_length=96, return_tensors="pt")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hc, _ = model.encode_block(cl_enc["input_ids"].to(device), cl_enc["attention_mask"].to(device), past_state=st, return_state=False)
        ec = model.mean_pool(hc.float(), cl_enc["attention_mask"].to(device))
        cand1 = encode_standalone(model, tok, [c for e in eps for c in e["cands_1"]], 96, device).view(bsz, 3, -1)
        cand2 = encode_standalone(model, tok, [c for e in eps for c in e["cands_2"]], 96, device).view(bsz, 3, -1)
        tgt = torch.zeros(bsz, dtype=torch.long, device=device)
        l1 = torch.einsum("bd,bkd->bk", ec, cand1) / 0.04
        l2 = torch.einsum("bd,bkd->bk", ec, cand2) / 0.04
        loss = 0.5 * (F.cross_entropy(l1, tgt) + F.cross_entropy(l2, tgt))
        anchor = sum((p - p0.to(device)).pow(2).mean() for p, p0 in zip(train_ap, init_cpu)) / len(train_ap)
        (loss + 0.08 * anchor).backward()
        torch.nn.utils.clip_grad_norm_(train_ap, 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % 50 == 0 or step == steps:
            a1 = (l1.argmax(-1) == 0).float().mean().item() * 100.0
            a2 = (l2.argmax(-1) == 0).float().mean().item() * 100.0
            print(f"  [HARE-Sym seed={seed} step {step:3d}/{steps} {time.time()-t0:5.1f}s] loss={loss.item():.4f} e1={a1:.1f}% e2={a2:.1f}%", flush=True)
    model.eval()
    return time.time() - t0


@torch.no_grad()
def encode_hare_sym_vectors(model: HareV2Model, tok, pairs: List[dict], n_fill: int, device: str, batch_size: int = 12) -> Tuple[torch.Tensor, torch.Tensor]:
    ea_all, eb_all = [], []
    n_c = len(pairs[0]["pfx_a"])
    for s in range(0, len(pairs), batch_size):
        batch = pairs[s : s + batch_size]
        bsz = len(batch)
        st = None
        for ci in range(n_c):
            ml = 128 if (ci <= 1 or ci == 2 + n_fill) else 256
            txts = [p["pfx_a"][ci] for p in batch] + [p["pfx_b"][ci] for p in batch]
            enc = tok(txts, padding=True, truncation=True, max_length=ml, return_tensors="pt")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, st = model.encode_block(enc["input_ids"].to(device), enc["attention_mask"].to(device), past_state=st, return_state=True)
        cl_txts = [p["close"] for p in batch] * 2
        cl_enc = tok(cl_txts, padding=True, truncation=True, max_length=96, return_tensors="pt")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hc, _ = model.encode_block(cl_enc["input_ids"].to(device), cl_enc["attention_mask"].to(device), past_state=st, return_state=False)
        ec = model.mean_pool(hc.float(), cl_enc["attention_mask"].to(device)).float().cpu()
        ea_all.append(ec[:bsz])
        eb_all.append(ec[bsz:])
    return torch.cat(ea_all, dim=0), torch.cat(eb_all, dim=0)


@torch.no_grad()
def precompute_base_cache_tensors(base_model: HareV2Model, tok, pairs: List[dict], n_fill: int, device: str, batch_size: int = 12) -> dict:
    n_c = len(pairs[0]["pfx_a"])
    ca_list, cb_list, cl_list, c1_list, c2_list = [], [], [], [], []
    ta_batches, tb_batches = [], []
    raw_tok_all: List[int] = []
    kept_tok_all: List[int] = []
    init_ret_n = 0
    upd_ret_n = 0
    trunc_n = 0
    total_streams = 0

    for s in range(0, len(pairs), batch_size):
        batch = pairs[s : s + batch_size]
        bsz = len(batch)
        ca_c, cb_c = [], []
        ta_c, ma_c, tb_c, mb_c = [], [], [], []
        for ci in range(n_c):
            ml = 128 if (ci <= 1 or ci == 2 + n_fill) else 256
            txts = [p["pfx_a"][ci] for p in batch] + [p["pfx_b"][ci] for p in batch]
            c768, t128, msk = encode_chunk_and_128d(base_model, tok, txts, ml, device)
            ca_c.append(c768[:bsz].cpu())
            cb_c.append(c768[bsz:].cpu())
            ta_c.append(t128[:bsz].cpu())
            ma_c.append(msk[:bsz].cpu())
            tb_c.append(t128[bsz:].cpu())
            mb_c.append(msk[bsz:].cpu())
        ca_list.append(torch.stack(ca_c, dim=1))
        cb_list.append(torch.stack(cb_c, dim=1))
        ta, aa, ma, st_a = pack_full_history_tokens(ta_c, ma_c, max_tokens=4096)
        tb, ab, mb, st_b = pack_full_history_tokens(tb_c, mb_c, max_tokens=4096)
        ta_batches.append((ta, aa, ma))
        tb_batches.append((tb, ab, mb))
        for st_x in (st_a, st_b):
            raw_tok_all.extend(st_x["raw_tokens"])
            kept_tok_all.extend(st_x["kept_tokens"])
            init_ret_n += st_x["init_retained"]
            upd_ret_n += st_x["upd_retained"]
            trunc_n += st_x["truncated_items"]
            total_streams += bsz
        cl_list.append(encode_standalone(base_model, tok, [p["close"] for p in batch], 96, device).cpu())
        c1_list.append(encode_standalone(base_model, tok, [c for p in batch for c in p["cands_e1"]], 96, device).view(bsz, 3, -1).cpu())
        c2_list.append(encode_standalone(base_model, tok, [c for p in batch for c in p["cands_e2"]], 96, device).view(bsz, 3, -1).cpu())

    return {
        "C_a": torch.cat(ca_list, dim=0),
        "C_b": torch.cat(cb_list, dim=0),
        "ta_batches": ta_batches,
        "tb_batches": tb_batches,
        "cl": torch.cat(cl_list, dim=0),
        "c1": torch.cat(c1_list, dim=0),
        "c2": torch.cat(c2_list, dim=0),
        "token_stats": {
            "avg_nonpad_tokens_before_cap": round(float(np.mean(raw_tok_all)), 1),
            "avg_nonpad_tokens_retained": round(float(np.mean(kept_tok_all)), 1),
            "max_nonpad_tokens": int(max(raw_tok_all)),
            "token_cache_bf16_kib_avg": round(float(np.mean(kept_tok_all)) * 128.0 * 2.0 / 1024.0, 1),
            "token_cache_bf16_kib_max": round(float(max(kept_tok_all)) * 128.0 * 2.0 / 1024.0, 1),
            "init_binding_retention_pct": round(100.0 * init_ret_n / float(max(1, total_streams)), 2),
            "update_binding_retention_pct": round(100.0 * upd_ret_n / float(max(1, total_streams)), 2),
            "truncated_streams": int(trunc_n),
            "total_streams": int(total_streams),
            "max_tokens_cap": 4096,
        },
    }


def score_vectors(e_a: torch.Tensor, e_b: torch.Tensor, c1: torch.Tensor, c2: torch.Tensor, seed: int = 777) -> Tuple[dict, dict]:
    n_ep = e_a.size(0)
    sa1 = torch.einsum("nd,nkd->nk", e_a, c1)
    sa2 = torch.einsum("nd,nkd->nk", e_a, c2)
    sb1 = torch.einsum("nd,nkd->nk", e_b, c1)
    sb2 = torch.einsum("nd,nkd->nk", e_b, c2)
    ja = ((sa1.argmax(-1) == 0) & (sa2.argmax(-1) == 0)).numpy()
    jb = ((sb1.argmax(-1) == 1) & (sb2.argmax(-1) == 1)).numpy()
    mean_ab_ep = 0.5 * (ja.astype(np.float64) + jb.astype(np.float64)) * 100.0
    cf = ((sa1[:, 0] > sa1[:, 1]) & (sb1[:, 1] > sb1[:, 0]) & (sa2[:, 0] > sa2[:, 1]) & (sb2[:, 1] > sb2[:, 0])).numpy()
    all4 = ja & jb
    rng = np.random.default_rng(seed)
    docs = torch.cat([e_a, e_b], dim=0)
    perm = rng.permutation(2 * n_ep)
    inv_p = np.argsort(perm)
    docs_shuf = docs[perm]
    nd_a = tie_averaged_ndcg10(c1[:, 0, :] @ docs_shuf.T, inv_p[:n_ep])
    nd_b = tie_averaged_ndcg10(c2[:, 1, :] @ docs_shuf.T, inv_p[n_ep:])
    twin_ep = 0.5 * (nd_a + nd_b)
    metrics = {
        "N": int(n_ep),
        "stream_a_joint": round(float(ja.mean()) * 100.0, 2),
        "stream_b_joint": round(float(jb.mean()) * 100.0, 2),
        "mean_ab_joint": round(float(mean_ab_ep.mean()), 2),
        "cf_both_flip": round(float(cf.mean()) * 100.0, 2),
        "strict_all4": round(float(all4.mean()) * 100.0, 2),
        "twin_ndcg10_sym": round(float(twin_ep.mean()), 2),
    }
    raw = {"ja": ja, "jb": jb, "mean_ab": mean_ab_ep, "cf": cf, "all4": all4, "twin": twin_ep}
    return metrics, raw


def paired_suite(ra: dict, rb: dict) -> dict:
    return {
        "stream_a_joint": paired_binary_report(ra["ja"], rb["ja"]),
        "stream_b_joint": paired_binary_report(ra["jb"], rb["jb"]),
        "mean_ab_joint": paired_continuous_report(ra["mean_ab"], rb["mean_ab"]),
        "cf_both_flip": paired_binary_report(ra["cf"], rb["cf"]),
        "strict_all4": paired_binary_report(ra["all4"], rb["all4"]),
        "twin_ndcg10_sym": paired_continuous_report(ra["twin"], rb["twin"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Alibaba-NLP/gte-modernbert-base")
    parser.add_argument("--released-ckpt", required=True)
    parser.add_argument("--unified-adapter-ckpt", default="")
    parser.add_argument("--timeqa-json", default="")
    parser.add_argument("--seeds", default="42,137,2026")
    parser.add_argument("--cache-steps", type=int, default=450)
    parser.add_argument("--hare-steps", type=int, default=300)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    t_all = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    tq_train, tq_test = load_timeqa_splits(Path(args.timeqa_json) if args.timeqa_json else None)
    tq_clean = filter_verified_same_relation(tq_test)
    tr_wiki, ev_wiki = load_wiki_fillers(tok, n_train=200, n_eval=120)

    base_enc = AutoModel.from_pretrained(args.base_model, trust_remote_code=True, dtype=torch.float32)
    model = HareV2Model(base_enc, num_delta_heads=8, delta_head_size=64, colbert_dim=128).to(device)
    patch_hare_shared_wy(model, chunk_size=128)
    rel_sd = torch.load(args.released_ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v for k, v in rel_sd.items() if not k.startswith("salience_pooler.")}, strict=False)
    model.eval()

    splits = {
        "sym_1k_n120": (build_sym_eval_pairs(tq_test, ev_wiki, n_fill=2, seed=2101, n_episodes=120, disjoint_entities=False), 2),
        "sym_2k_n120": (build_sym_eval_pairs(tq_test, ev_wiki, n_fill=4, seed=2102, n_episodes=120, disjoint_entities=False), 4),
        "sym_2k_disjoint_n68": (build_sym_eval_pairs(tq_clean, ev_wiki, n_fill=4, seed=2103, n_episodes=68, disjoint_entities=True), 4),
    }

    precomp: Dict[str, dict] = {}
    split_meta: Dict[str, dict] = {}
    for sk, (pairs, nf) in splits.items():
        precomp[sk] = precompute_base_cache_tensors(model, tok, pairs, nf, device)
        uniq_ents = len({p["e1"] for p in pairs} | {p["e2"] for p in pairs})
        split_meta[sk] = {
            "num_pairs": len(pairs),
            "unique_primary_entities": uniq_ents,
            "entity_slots": 2 * len(pairs),
            "token_cache_accounting": precomp[sk]["token_stats"],
            "episode_entities": [[p["e1"], p["e2"]] for p in pairs],
        }
        print(f"Precomputed {sk}: N={len(pairs)}, unique_ents={uniq_ents}, tok={precomp[sk]['token_stats']}", flush=True)

    static_raw: Dict[str, Dict[str, dict]] = {sk: {} for sk in splits}
    static_metrics: Dict[str, Dict[str, dict]] = {sk: {} for sk in splits}
    for sk, (pairs, nf) in splits.items():
        pc = precomp[sk]
        cl, c_a, c_b, c1, c2 = pc["cl"], pc["C_a"], pc["C_b"], pc["c1"], pc["c2"]
        m_rst, r_rst = score_vectors(cl, cl, c1, c2)
        static_metrics[sk]["reset"] = m_rst
        static_raw[sk]["reset"] = r_rst

        rm_a = F.normalize(torch.cat([c_a, cl.unsqueeze(1)], dim=1).mean(dim=1), p=2, dim=-1)
        rm_b = F.normalize(torch.cat([c_b, cl.unsqueeze(1)], dim=1).mean(dim=1), p=2, dim=-1)
        m_rm, r_rm = score_vectors(rm_a, rm_b, c1, c2)
        static_metrics[sk]["run_mean"] = m_rm
        static_raw[sk]["run_mean"] = r_rm

        wa = torch.softmax(torch.einsum("nd,nmd->nm", cl, c_a) / 0.07, dim=-1)
        wb = torch.softmax(torch.einsum("nd,nmd->nm", cl, c_b) / 0.07, dim=-1)
        sc_a = F.normalize(0.5 * cl + 0.5 * torch.einsum("nm,nmd->nd", wa, c_a), p=2, dim=-1)
        sc_b = F.normalize(0.5 * cl + 0.5 * torch.einsum("nm,nmd->nd", wb, c_b), p=2, dim=-1)
        m_sc, r_sc = score_vectors(sc_a, sc_b, c1, c2)
        static_metrics[sk]["sim_cache_soft"] = m_sc
        static_raw[sk]["sim_cache_soft"] = r_sc

    if args.unified_adapter_ckpt and Path(args.unified_adapter_ckpt).exists():
        uni_sd = torch.load(args.unified_adapter_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict({k: v for k, v in rel_sd.items() if not k.startswith("salience_pooler.")}, strict=False)
        model.load_state_dict(uni_sd, strict=False)
        model.eval()
        for sk, (pairs, nf) in splits.items():
            ea, eb = encode_hare_sym_vectors(model, tok, pairs, nf, device)
            m_u, r_u = score_vectors(ea, eb, precomp[sk]["c1"], precomp[sk]["c2"])
            static_metrics[sk]["hare_unified_zeroshot"] = m_u
            static_raw[sk]["hare_unified_zeroshot"] = r_u
            print(f"HARE-Unified (0-shot) {sk}: {m_u}", flush=True)

    per_seed: Dict[str, dict] = {}
    seed42_raw: Dict[str, Dict[str, dict]] = {sk: {} for sk in splits}
    param_counts: Dict[str, int] = {}

    for seed in seeds:
        print(f"\n=== Seed {seed}: Training Symmetric Caches (1L, 2L-SA, 2L-FullTok) ===", flush=True)
        model.load_state_dict({k: v for k, v in rel_sd.items() if not k.startswith("salience_pooler.")}, strict=False)
        model.eval()
        c1_net, c2_net, tk_net = train_symmetric_caches(model, tok, tq_train, tr_wiki, device, steps=args.cache_steps, seed=seed)
        if not param_counts:
            param_counts = {
                "sup_sym_chunk_1l_params": sum(p.numel() for p in c1_net.parameters()),
                "sup_sym_chunk_2l_sa_params": sum(p.numel() for p in c2_net.parameters()),
                "sup_sym_token128_2l_full_params": sum(p.numel() for p in tk_net.parameters()),
            }

        print(f"=== Seed {seed}: Training HARE-Sym ({args.hare_steps} steps, shared block-WY) ===", flush=True)
        t_hs = train_hare_symmetric(model, rel_sd, tok, tq_train, tr_wiki, device, steps=args.hare_steps, seed=seed)

        seed_out: Dict[str, dict] = {"hare_sym_train_sec": round(t_hs, 1)}
        for sk, (pairs, nf) in splits.items():
            pc = precomp[sk]
            cl, c_a, c_b, c1, c2 = pc["cl"], pc["C_a"], pc["C_b"], pc["c1"], pc["c2"]
            with torch.no_grad():
                e1_a = c1_net(cl.to(device), c_a.to(device)).cpu()
                e1_b = c1_net(cl.to(device), c_b.to(device)).cpu()
                e2_a = c2_net(cl.to(device), c_a.to(device)).cpu()
                e2_b = c2_net(cl.to(device), c_b.to(device)).cpu()
                tk_a_l, tk_b_l = [], []
                off = 0
                for (ta, aa, ma), (tb, ab, mb) in zip(pc["ta_batches"], pc["tb_batches"]):
                    bsz_i = ta.size(0)
                    cl_i = cl[off : off + bsz_i].to(device)
                    tk_a_l.append(tk_net(cl_i, ta.to(device), aa.to(device), ma.to(device)).cpu())
                    tk_b_l.append(tk_net(cl_i, tb.to(device), ab.to(device), mb.to(device)).cpu())
                    off += bsz_i
                et_a, et_b = torch.cat(tk_a_l, dim=0), torch.cat(tk_b_l, dim=0)
            eh_a, eh_b = encode_hare_sym_vectors(model, tok, pairs, nf, device)

            m_c1, r_c1 = score_vectors(e1_a, e1_b, c1, c2)
            m_c2, r_c2 = score_vectors(e2_a, e2_b, c1, c2)
            m_tk, r_tk = score_vectors(et_a, et_b, c1, c2)
            m_hs, r_hs = score_vectors(eh_a, eh_b, c1, c2)

            split_entry = {
                "sup_sym_chunk_1l": m_c1,
                "sup_sym_chunk_2l_sa": m_c2,
                "sup_sym_token128_2l_full": m_tk,
                "hare_sym": m_hs,
                "paired_hare_sym_vs_chunk_1l": paired_suite(r_hs, r_c1),
                "paired_hare_sym_vs_chunk_2l_sa": paired_suite(r_hs, r_c2),
                "paired_hare_sym_vs_token128_2l_full": paired_suite(r_hs, r_tk),
            }
            if "hare_unified_zeroshot" in static_raw[sk]:
                ru = static_raw[sk]["hare_unified_zeroshot"]
                split_entry["paired_hare_unified_vs_chunk_1l"] = paired_suite(ru, r_c1)
                split_entry["paired_hare_unified_vs_chunk_2l_sa"] = paired_suite(ru, r_c2)
                split_entry["paired_hare_unified_vs_token128_2l_full"] = paired_suite(ru, r_tk)
            if seed == seeds[0]:
                seed42_raw[sk] = {"chunk_1l": r_c1, "chunk_2l_sa": r_c2, "tok_2l_full": r_tk, "hare_sym": r_hs}
                split_entry["seed0_episode_outcomes"] = {
                    "hare_sym_ja": r_hs["ja"].astype(int).tolist(),
                    "hare_sym_jb": r_hs["jb"].astype(int).tolist(),
                    "hare_sym_cf": r_hs["cf"].astype(int).tolist(),
                    "chunk_1l_ja": r_c1["ja"].astype(int).tolist(),
                    "chunk_1l_jb": r_c1["jb"].astype(int).tolist(),
                    "chunk_1l_cf": r_c1["cf"].astype(int).tolist(),
                    "chunk_2l_sa_ja": r_c2["ja"].astype(int).tolist(),
                    "chunk_2l_sa_jb": r_c2["jb"].astype(int).tolist(),
                    "chunk_2l_sa_cf": r_c2["cf"].astype(int).tolist(),
                }
            seed_out[sk] = split_entry
            print(
                f"  [{sk} seed={seed}] 1L={m_c1['mean_ab_joint']:.1f}/{m_c1['cf_both_flip']:.1f} "
                f"2L-SA={m_c2['mean_ab_joint']:.1f}/{m_c2['cf_both_flip']:.1f} "
                f"Tok2L={m_tk['mean_ab_joint']:.1f}/{m_tk['cf_both_flip']:.1f} "
                f"HARE-Sym={m_hs['mean_ab_joint']:.1f}/{m_hs['cf_both_flip']:.1f}",
                flush=True,
            )
        per_seed[str(seed)] = seed_out

    summary_3seed: Dict[str, dict] = {}
    metric_keys = ["stream_a_joint", "stream_b_joint", "mean_ab_joint", "cf_both_flip", "strict_all4", "twin_ndcg10_sym"]
    for sk in splits:
        sk_sum: Dict[str, dict] = {}
        for mname in ("sup_sym_chunk_1l", "sup_sym_chunk_2l_sa", "sup_sym_token128_2l_full", "hare_sym"):
            sk_sum[mname] = {}
            for mk in metric_keys:
                vals = [per_seed[str(sd)][sk][mname][mk] for sd in seeds]
                sk_sum[mname][mk] = {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals, ddof=0)), 2), "per_seed": vals}
        summary_3seed[sk] = sk_sum

    out = {
        "protocol": "3-seed symmetric separate-chunk TimeQA-Stream with zero-eviction full-history 2L-SA 128d token cache and 2L-SA chunk cache",
        "seeds": seeds,
        "param_counts": param_counts,
        "split_meta": split_meta,
        "static_baselines": static_metrics,
        "per_seed": per_seed,
        "summary_3seed": summary_3seed,
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved 3-seed symmetric results to {out_p} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
