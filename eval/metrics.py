from __future__ import annotations

import math
import re
from typing import Dict, List

import numpy as np
import torch


def tie_averaged_ndcg10(sim_mat: torch.Tensor, pos_indices: np.ndarray, tol: float = 1e-7) -> np.ndarray:
    sims = sim_mat.detach().cpu().numpy().astype(np.float64)
    n_rows = sims.shape[0]
    out = np.zeros(n_rows, dtype=np.float64)
    for i in range(n_rows):
        tgt = sims[i, pos_indices[i]]
        n_gt = int(np.sum(sims[i] > tgt + tol))
        n_tie = int(np.sum(np.abs(sims[i] - tgt) <= tol))
        total = 0.0
        for r in range(n_gt, n_gt + n_tie):
            if r < 10:
                total += 100.0 / math.log2(r + 2)
        out[i] = total / float(max(n_tie, 1))
    return out


def exact_mcnemar_2sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    log_half = -n * math.log(2.0)
    total = 0.0
    for i in range(k + 1):
        log_term = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half
        total += math.exp(log_term)
    return float(min(1.0, 2.0 * total))


def paired_binary_report(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> Dict[str, object]:
    a_b = a.astype(bool)
    b_b = b.astype(bool)
    both = int(np.sum(a_b & b_b))
    a_only = int(np.sum(a_b & ~b_b))
    b_only = int(np.sum(~a_b & b_b))
    neither = int(np.sum(~a_b & ~b_b))
    diff = a.astype(np.float64) - b.astype(np.float64)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boots = diff[idx].mean(axis=1)
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(diff)))
    perm = np.abs((signs * diff[None, :]).mean(axis=1))
    p_perm = float((np.sum(perm >= abs(obs) - 1e-12) + 1) / (n_boot + 1))
    return {
        "mean_a": round(float(a.mean()) * 100.0, 2),
        "mean_b": round(float(b.mean()) * 100.0, 2),
        "mean_diff": round(obs * 100.0, 2),
        "ci95": [round(float(np.percentile(boots, 2.5)) * 100.0, 2), round(float(np.percentile(boots, 97.5)) * 100.0, 2)],
        "p_perm_2sided": round(p_perm, 5),
        "p_mcnemar_exact": float(f"{exact_mcnemar_2sided(a_only, b_only):.6g}"),
        "discordant": {"both": both, "a_only": a_only, "b_only": b_only, "neither": neither},
    }


def paired_continuous_report(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> Dict[str, object]:
    diff = a.astype(np.float64) - b.astype(np.float64)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boots = diff[idx].mean(axis=1)
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(diff)))
    perm = np.abs((signs * diff[None, :]).mean(axis=1))
    p_perm = float((np.sum(perm >= abs(obs) - 1e-12) + 1) / (n_boot + 1))
    return {
        "mean_a": round(float(a.mean()), 2),
        "mean_b": round(float(b.mean()), 2),
        "mean_diff": round(obs, 2),
        "ci95": [round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)],
        "p_perm_2sided": round(p_perm, 5),
    }


_VERIFIED_REL_PATTERNS = {
    "P54": r"\b(play|played|playing|signed|joined|club|team|fc|sc|squad|drafted|season|league|transfer|loan)\b",
    "P39": r"\b(elected|appointed|served|minister|president|governor|senator|mayor|member|parliament|mp|representative|chair|leader|secretary|commissioner|judge|justice|chancellor|bishop|dean)\b",
    "P108": r"\b(worked|employed|joined|professor|faculty|taught|director|editor|chief|executive|researcher|university|company|firm|corporation|studio|network|agency|staff)\b",
    "P69": r"\b(attended|graduated|studied|enrolled|degree|university|college|school|institute|academy|b\.a\.|m\.a\.|ph\.d\.)\b",
    "P1037": r"\b(commander|commanded|director|led|headed|appointed|succeeded)\b",
    "P488": r"\b(chair|chairman|chairperson|president|elected|appointed|led)\b",
    "P102": r"\b(party|member|joined|switched|left|candidate|democrat|republican|labour|conservative|liberal)\b",
}


def filter_verified_same_relation(items: List[dict]) -> List[dict]:
    kept: List[dict] = []
    for it in items:
        prop = str(it.get("rel") or it.get("prop") or "")
        pat = _VERIFIED_REL_PATTERNS.get(prop)
        if not pat:
            continue
        s_old = str(it.get("sent_old") or "")
        s_new = str(it.get("sent_new") or "")
        a_old = str(it.get("ans_old") or "").strip()
        a_new = str(it.get("ans_new") or "").strip()
        if prop == "P69" and re.search(r"\bborn in\b", s_old, re.IGNORECASE):
            continue
        if re.search(pat, s_old, re.IGNORECASE) and re.search(pat, s_new, re.IGNORECASE):
            if len(a_old) >= 4 and len(a_new) >= 4:
                kept.append(it)
    return kept
