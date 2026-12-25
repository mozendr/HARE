from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn.functional as F

from eval.metrics import exact_mcnemar_2sided, tie_averaged_ndcg10
from eval.wy_block import gdr_sgpr_shared_wy

RESULTS = ROOT_DIR / "eval" / "results"


def _load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def verify_wy_block_parity() -> None:
    torch.manual_seed(2026)
    bsz, seq_len, n_heads, head_dim = 2, 130, 4, 32
    q = F.normalize(torch.randn(bsz, seq_len, n_heads, head_dim, dtype=torch.float64), p=2, dim=-1)
    k = F.normalize(torch.randn(bsz, seq_len, n_heads, head_dim, dtype=torch.float64), p=2, dim=-1)
    v = torch.randn(bsz, seq_len, n_heads, head_dim, dtype=torch.float64) * 0.5
    g = -torch.rand(bsz, seq_len, n_heads, dtype=torch.float64) * 0.4 - 0.02
    beta = torch.rand(bsz, seq_len, n_heads, dtype=torch.float64) * 0.85 + 0.1
    g[1, 110:] = 0.0
    beta[1, 110:] = 0.0
    s0 = torch.randn(bsz, n_heads, head_dim, head_dim, dtype=torch.float64) * 0.3

    bf = 2.0 * beta
    s_u = s0.clone()
    s_h = s0.clone()
    oh_ref = []
    for t in range(seq_len):
        at = torch.exp(g[:, t]).unsqueeze(-1).unsqueeze(-1)
        bt = bf[:, t].unsqueeze(-1).unsqueeze(-1)
        ksh = torch.einsum("bhd,bhde->bhe", k[:, t], s_h)
        s_h = at * (s_h - bt * torch.einsum("bhd,bhe->bhde", k[:, t], ksh))
        oh_ref.append(torch.einsum("bhd,bhde->bhe", q[:, t], s_h))
        ksu = torch.einsum("bhd,bhde->bhe", k[:, t], s_u)
        s_u = at * (s_u - bt * torch.einsum("bhd,bhe->bhde", k[:, t], ksu)) + bt * torch.einsum("bhd,bhe->bhde", k[:, t], v[:, t])
    oh_ref_t = torch.stack(oh_ref, dim=1)

    oh_wy, su_wy = gdr_sgpr_shared_wy(
        q.float(),
        k.float(),
        v.float(),
        g.float(),
        beta.float(),
        initial_state=s0.float(),
        capture=True,
        compute_hist=True,
        allow_neg_eigval=True,
        chunk_size=64,
    )
    err_o = float((oh_wy.double() - oh_ref_t).abs().max().item())
    err_s = float((su_wy.double() - s_u).abs().max().item())
    assert err_o < 5e-5 and err_s < 5e-5, f"WY parity exceeded tolerance: err_o={err_o}, err_s={err_s}"
    print(f"OK wy_block parity (max_o={err_o:.2e}, max_s={err_s:.2e})")


def verify_metrics_invariants() -> None:
    sim = torch.tensor([[1.0, 1.0, 0.2, 0.1]])
    val = float(tie_averaged_ndcg10(sim, np.array([0]))[0])
    assert abs(val - 81.54648768) < 1e-5
    p_exact = exact_mcnemar_2sided(40, 10)
    assert abs(p_exact - 2.38603e-5) < 1e-8
    print(f"OK metrics invariants (twin_ceil={val:.4f}, mcnemar_40_10={p_exact:.3e})")


def verify_json_tables() -> None:
    st = _load("state_tracking_3seed.json")
    assert abs(st["summary"]["householder"]["ov512_joint"]["mean"] - 51.63) < 0.1
    assert abs(st["summary"]["householder"]["ov2048_joint"]["mean"] - 44.43) < 0.1

    tv = _load("timeqa_verified_and_wy_parity.json")
    t2 = tv["full_2k_tie_avg"]["metrics"]
    assert round(t2["hare_v2"]["indep_joint"], 1) == 65.0
    assert round(t2["hare_v2"]["twin240_tie_avg_ndcg10"], 2) == 93.88
    assert round(t2["sup_matched_indep"]["twin240_tie_avg_ndcg10"], 2) == 88.89

    h3 = _load("timeqa_horizon_and_3seed.json")["summary_3seed"]
    assert h3["1k"]["hare_ind_mean_sd"][0] == 58.1
    assert h3["8k"]["hare_ind_mean_sd"][0] == 56.4

    u4 = _load("hare_unified_full_eval.json")["v2_interleaved_400"]
    assert u4["protocol_a_fixed"]["pooled_400"]["carry"] == 83.51
    assert u4["protocol_b_randomized_3seed"]["pooled_400_3seed_avg"]["carry"] == 84.37

    le = _load("longembed32k_hare.json")["longembed32k"]
    assert round(le["token768_carry"]["All6_AVG"], 1) == 86.5
    assert round(le["colbert128_carry"]["All6_AVG"], 1) == 82.6

    so = _load("state_operations.json")["track_2_hare_omni_crossmodal_cartridge_and_semantic_dvr"]["semantic_dvr_vlm_gating"]
    assert so["total_frame_transitions"] == 1189
    assert so["true_scene_cuts"] == 240

    sym = _load("timeqa_symmetric_and_token_cache.json")
    s2k = sym["summary_3seed"]["sym_2k_n120"]
    assert round(s2k["hare_sym"]["mean_ab_joint"]["mean"], 1) == 69.4
    assert round(s2k["sup_sym_chunk_2l_sa"]["mean_ab_joint"]["mean"], 1) == 49.2
    assert round(s2k["sup_sym_token128_2l_full"]["mean_ab_joint"]["mean"], 1) == 36.7
    sd68 = sym["summary_3seed"]["sym_2k_disjoint_n68"]
    assert round(sd68["hare_sym"]["mean_ab_joint"]["mean"], 1) == 67.7
    assert sym["split_meta"]["sym_2k_disjoint_n68"]["token_cache_accounting"]["truncated_streams"] == 0

    cs = _load("causal_streaming_hare.json")["hard_stream"]["macro_4task"]
    assert cs["stream_carry"] == 84.94 and cs["stream_reset"] == 78.24

    digests = {}
    for jf in sorted(RESULTS.glob("*.json")):
        h = hashlib.sha256(jf.read_bytes()).hexdigest()
        assert h not in digests, f"Duplicate JSON artifact: {jf.name} == {digests[h]}"
        digests[h] = jf.name

    print(f"OK core JSON anchors and {len(digests)} unique artifacts verified")


if __name__ == "__main__":
    verify_wy_block_parity()
    verify_metrics_invariants()
    verify_json_tables()
    print("VERIFY_TABLES_DONE")
