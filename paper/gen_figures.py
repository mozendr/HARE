import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval" / "results"
OUT_DIR = Path(__file__).resolve().parent

INK = "#1E1E1E"
BLUE = "#1F4E79"
BLUE_LIGHT = "#EEF4FA"
BLUE_MID = "#5B84B1"
BRICK = "#A63628"
TEAL = "#2D6A5F"
AMBER = "#B87A28"
GRAY_DARK = "#525252"
GRAY_MID = "#8A8A8A"
GRAY_LIGHT = "#C8C8C8"
GRID = "#DFDFDF"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.70,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.9,
    "ytick.labelsize": 7.9,
    "legend.fontsize": 7.2,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.70)
    ax.spines["bottom"].set_linewidth(0.70)
    ax.tick_params(direction="out", length=3.0, width=0.65, pad=3)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linestyle="--", linewidth=0.50, zorder=0)
        ax.set_axisbelow(True)


def _box(ax, x, y, w, h, fc="#FFFFFF", ec=INK, lw=0.80, r=0.03, z=3, ls="-"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(box)
    return box


def _arrow(ax, p0, p1, color=INK, lw=0.80, ls="-", z=4, ms=8.5, rad=0.0):
    arr = FancyArrowPatch(
        p0, p1,
        arrowstyle="-|>,head_length=0.45,head_width=0.25",
        color=color, linewidth=lw, linestyle=ls,
        mutation_scale=ms, zorder=z,
        connectionstyle=f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0.0",
    )
    ax.add_patch(arr)
    return arr


def _seg(ax, pts, color=INK, lw=0.80, ls="-", z=4):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, zorder=z, solid_capstyle="round", solid_joinstyle="round")


def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 2.40))
    ax.set_xlim(0.0, 14.4)
    ax.set_ylim(0.35, 5.05)
    ax.axis("off")

    ax.text(0.10, 4.82, "(a) Chunkwise streaming across layers", fontsize=9.0, fontweight="bold", va="center", color=INK)
    ax.text(6.14, 4.82, r"(b) Single SGPR layer ($\ell$)", fontsize=9.0, fontweight="bold", va="center", color=INK)
    ax.plot([5.86, 5.86], [0.45, 4.92], color="#D8D8D8", linewidth=0.70)

    chunk_xs = [0.92, 2.74, 4.56]
    cw, ch = 1.18, 2.30
    cy = 1.12

    y_sgpr = cy + 0.42
    y_attn = cy + 1.56
    y_sum_a = cy + 2.02

    ax.text(0.32, y_sgpr, r"$\mathbf{S}_0{=}\mathbf{0}$", fontsize=8.0, color=BLUE, ha="center", va="center")
    _arrow(ax, (0.66, y_sgpr), (chunk_xs[0] + 0.14, y_sgpr), color=BLUE, lw=0.90)

    for idx, cx in enumerate(chunk_xs, start=1):
        _box(ax, cx, cy, cw, ch, fc="#FFFFFF", ec="#B8B8B8", lw=0.70, r=0.03, z=1, ls="--")
        xm = cx + cw / 2
        ax.text(xm, cy - 0.38, rf"$\mathbf{{X}}_{idx}$", fontsize=8.4, ha="center", va="center", color=INK)
        _arrow(ax, (xm, cy - 0.20), (xm, cy + 0.18), color=INK, lw=0.75)

        _box(ax, cx + 0.14, cy + 0.20, cw - 0.28, 0.44, fc=BLUE_LIGHT, ec=BLUE, lw=0.80, r=0.02, z=3)
        ax.text(xm, y_sgpr, "SGPR", fontsize=7.4, fontweight="bold", ha="center", va="center", color=BLUE, zorder=4)

        _seg(ax, [(cx + 0.10, cy + 0.08), (cx + 0.10, y_attn)], color=INK, lw=0.68, z=2)
        _seg(ax, [(xm, cy + 0.08), (cx + 0.10, cy + 0.08)], color=INK, lw=0.68, z=2)
        _arrow(ax, (cx + 0.10, y_attn), (cx + 0.20, y_attn), color=INK, lw=0.68, ms=6.5)

        _box(ax, cx + 0.18, cy + 1.24, cw - 0.40, 0.56, fc="#FFFFFF", ec=INK, lw=0.75, r=0.02, z=3)
        tok_xs = [cx + 0.27, cx + 0.45, cx + 0.63, cx + 0.81]
        tok_y = cy + 1.44
        ax.scatter(tok_xs, [tok_y] * 4, s=7, color=INK, zorder=5)
        for i in range(4):
            for j in range(i + 1, 4):
                span = j - i
                arc = patches.Arc(
                    ((tok_xs[i] + tok_xs[j]) / 2, tok_y),
                    tok_xs[j] - tok_xs[i],
                    0.13 + 0.09 * span,
                    angle=0, theta1=0, theta2=180,
                    color=GRAY_DARK, linewidth=0.48, alpha=0.85, zorder=4,
                )
                ax.add_patch(arc)

        x_att_mid = cx + 0.18 + (cw - 0.40) / 2
        x_br = cx + cw - 0.11
        _seg(ax, [(x_br, cy + 0.64), (x_br, y_sum_a), (x_att_mid + 0.11, y_sum_a)], color=BLUE, lw=0.80, z=3)
        _arrow(ax, (x_att_mid + 0.24, y_sum_a), (x_att_mid + 0.11, y_sum_a), color=BLUE, lw=0.80, ms=6.2)
        _arrow(ax, (x_att_mid, cy + 1.80), (x_att_mid, y_sum_a - 0.11), color=INK, lw=0.75, ms=6.2)

        c_a = patches.Circle((x_att_mid, y_sum_a), 0.11, facecolor="#FFFFFF", edgecolor=INK, linewidth=0.75, zorder=5)
        ax.add_patch(c_a)
        ax.text(x_att_mid, y_sum_a - 0.005, "+", fontsize=7.6, ha="center", va="center", zorder=6)

        _arrow(ax, (x_att_mid, y_sum_a + 0.11), (x_att_mid, cy + ch + 0.56), color=INK, lw=0.80)
        ax.text(x_att_mid, cy + ch + 0.78, rf"$\mathbf{{E}}_{idx}$", fontsize=8.4, ha="center", va="center", color=INK)

        if idx < 3:
            x0 = cx + cw - 0.14
            x1 = chunk_xs[idx] + 0.14
            _arrow(ax, (x0, y_sgpr), (x1, y_sgpr), color=BLUE, lw=0.90)
            ax.text((x0 + x1) / 2, y_sgpr + 0.24, rf"$\mathbf{{S}}_{idx}$", fontsize=8.0, color=BLUE, ha="center", va="center")

    x_in = 6.14
    x_split = 6.52
    ax.text(x_in, 2.74, r"$\mathbf{X}$", fontsize=8.8, ha="center", va="center", color=INK)
    _seg(ax, [(x_in + 0.16, 2.74), (x_split, 2.74)], color=INK, lw=0.80)
    ax.scatter([x_split], [2.74], s=10, color=INK, zorder=5)

    y_a = 4.02
    y_r = 2.58
    y_w = 0.94
    y_sin = 1.74

    _seg(ax, [(x_split, 2.74), (x_split, y_a)], color=INK, lw=0.80)
    _arrow(ax, (x_split, y_a), (7.54, y_a), color=INK, lw=0.80)
    _seg(ax, [(x_split, 2.74), (x_split, y_r)], color=INK, lw=0.80)
    _arrow(ax, (x_split, y_r), (7.54, y_r), color=INK, lw=0.80)

    _seg(ax, [(x_split, y_r), (x_split, y_sin + 0.11)], color=INK, lw=0.80)
    bridge = patches.Arc((x_split, y_sin), 0.22, 0.22, angle=0, theta1=-90, theta2=90, color=INK, linewidth=0.80, zorder=5)
    ax.add_patch(bridge)
    _seg(ax, [(x_split, y_sin - 0.11), (x_split, y_w)], color=INK, lw=0.80)
    _arrow(ax, (x_split, y_w), (7.54, y_w), color=INK, lw=0.80)

    _seg(ax, [(x_split, 3.36), (11.58, 3.36)], color=GRAY_MID, lw=0.65, ls=":", z=2)
    _arrow(ax, (11.58, 3.36), (11.58, y_r + 0.44), color=GRAY_MID, lw=0.65, ms=6.8)
    ax.text(11.74, 3.22, r"$\mathbf{u}_\tau$", fontsize=7.4, color=GRAY_DARK, ha="left", va="center")

    ax.text(7.04, y_r + 0.22, r"$\mathbf{q},\mathbf{k},\alpha,\beta$", fontsize=7.2, color=INK, ha="center", va="center")
    ax.text(7.04, y_w - 0.22, r"$\mathbf{k},\alpha,\beta,\mathbf{v}$", fontsize=7.2, color=BLUE, ha="center", va="center")

    _box(ax, 7.56, y_a - 0.30, 5.38, 0.60, fc="#FFFFFF", ec=INK, lw=0.80, r=0.03)
    ax.text(10.25, y_a, r"Pretrained attention   $f_{\mathrm{attn}}(\mathbf{X})$", fontsize=8.4, ha="center", va="center", color=INK)

    _box(ax, 7.56, y_r - 0.44, 2.34, 0.88, fc=BLUE_LIGHT, ec=BLUE, lw=0.85, r=0.03)
    ax.text(8.73, y_r + 0.20, r"Homogeneous ($\mathbf{v}_\tau{=}\mathbf{0}$)", fontsize=7.4, color=BLUE, ha="center", va="center")
    ax.text(8.73, y_r - 0.16, r"$\mathbf{S}^{\mathrm{hom}}_\tau = \mathbf{A}_\tau \mathbf{S}^{\mathrm{hom}}_{\tau-1}$", fontsize=7.8, color=INK, ha="center", va="center")

    _arrow(ax, (9.90, y_r), (10.20, y_r), color=INK, lw=0.80)

    _box(ax, 10.22, y_r - 0.44, 2.72, 0.88, fc="#FAFAFA", ec=INK, lw=0.80, r=0.03)
    ax.text(11.58, y_r + 0.20, r"$\mathbf{o}^{\mathrm{hist}}_\tau = (\mathbf{S}^{\mathrm{hom}}_\tau)^\top \mathbf{q}_\tau$", fontsize=7.5, color=INK, ha="center", va="center")
    ax.text(11.58, y_r - 0.17, r"$\boldsymbol{\gamma}_\ell \odot W_o(\mathrm{SoftRMS}(\mathbf{o}^{\mathrm{hist}}_\tau)\odot\mathbf{u}_\tau)$", fontsize=6.9, color=INK, ha="center", va="center")

    _box(ax, 7.56, y_w - 0.42, 5.38, 0.84, fc=BLUE_LIGHT, ec=BLUE, lw=0.85, r=0.03)
    ax.text(10.25, y_w + 0.18, "State update", fontsize=7.7, color=BLUE, ha="center", va="center")
    ax.text(10.25, y_w - 0.16, r"$\mathbf{S}_\tau = \mathbf{A}_\tau \mathbf{S}_{\tau-1} + \beta_\tau \mathbf{k}_\tau \mathbf{v}_\tau^\top,\quad \mathbf{A}_\tau = \alpha_\tau(\mathbf{I} - \beta_\tau \mathbf{k}_\tau \mathbf{k}_\tau^\top)$", fontsize=7.6, color=INK, ha="center", va="center")

    ax.text(6.14, y_sin, r"$\mathbf{S}_{\mathrm{in}}$", fontsize=8.4, color=BLUE, ha="center", va="center")
    _seg(ax, [(6.36, y_sin), (8.73, y_sin)], color=BLUE, lw=0.90)
    ax.scatter([8.73], [y_sin], s=10, color=BLUE, zorder=5)
    _arrow(ax, (8.73, y_sin), (8.73, y_r - 0.46), color=BLUE, lw=0.90)
    _arrow(ax, (8.73, y_sin), (8.73, y_w + 0.44), color=BLUE, lw=0.90)

    x_sum = 13.48
    y_sum = 3.30
    _seg(ax, [(12.94, y_a), (x_sum, y_a)], color=INK, lw=0.80)
    _arrow(ax, (x_sum, y_a), (x_sum, y_sum + 0.20), color=INK, lw=0.80)
    _seg(ax, [(12.94, y_r), (x_sum, y_r)], color=BLUE, lw=0.85)
    _arrow(ax, (x_sum, y_r), (x_sum, y_sum - 0.20), color=BLUE, lw=0.85)

    circ = patches.Circle((x_sum, y_sum), 0.18, facecolor="#FFFFFF", edgecolor=INK, linewidth=0.80, zorder=5)
    ax.add_patch(circ)
    ax.text(x_sum, y_sum - 0.01, "+", fontsize=9.5, ha="center", va="center", zorder=6)
    _arrow(ax, (x_sum + 0.18, y_sum), (13.98, y_sum), color=INK, lw=0.80)
    ax.text(14.18, y_sum, r"$\mathbf{Y}$", fontsize=8.8, ha="center", va="center", color=INK)

    _arrow(ax, (12.94, y_w), (13.76, y_w), color=BLUE, lw=0.90)
    ax.text(14.10, y_w, r"$\mathbf{S}_{\mathrm{out}}$", fontsize=8.4, color=BLUE, ha="center", va="center")

    plt.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(OUT_DIR / "fig_overview.pdf", dpi=300)
    plt.close(fig)


def make_fig2_state_tracking():
    st = json.loads((RESULTS / "state_tracking_3seed.json").read_text(encoding="utf-8"))
    tc = json.loads((RESULTS / "trained_controls_3seed.json").read_text(encoding="utf-8"))
    sg = json.loads((RESULTS / "continuous_gdr_3seed.json").read_text(encoding="utf-8"))
    um = json.loads((RESULTS / "hare_unified_light_dist_eval.json").read_text(encoding="utf-8"))
    v9 = json.loads((RESULTS / "timeqa_matched_controls.json").read_text(encoding="utf-8"))
    summ = st["summary"]
    tsumm = tc["summary"]
    sgsumm = sg["smooth_gdr_3seed"]["summary"]
    sup_a = um["sup_recency_cache_associative"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.78), gridspec_kw={"width_ratios": [1.14, 1.0]})

    tracks = ["Overwrite\n512 tok", "Overwrite\n2,048 tok", "3-key\nzero-shot", "Swapped role\n1,024 tok"]
    t_keys = ["ov512_joint", "ov2048_joint", "ov3key_joint", "swap1024_flip"]
    x = np.arange(len(tracks), dtype=float)
    w = 0.155

    hh_raw = [[41/80*100, 42/80*100, 41/80*100], [30/60*100, 27/60*100, 23/60*100], [23/60*100, 16/60*100, 18/60*100], [194/240*100, 199/240*100, 210/240*100]]
    hh_m = [float(np.mean(v)) for v in hh_raw]
    hh_s = [float(np.std(v, ddof=0)) for v in hh_raw]
    sm_raw = [[44/80*100, 46/80*100, 44/80*100], [30/60*100, 28/60*100, 20/60*100], [15/60*100, 18/60*100, 20/60*100], [196/240*100, 209/240*100, 178/240*100]]
    sm_m = [float(np.mean(v)) for v in sm_raw]
    sm_s = [float(np.std(v, ddof=0)) for v in sm_raw]
    st_raw = [[12/80*100, 35/80*100, 30/80*100], [3/60*100, 17/60*100, 22/60*100], [4/60*100, 15/60*100, 16/60*100], [123/240*100, 167/240*100, 186/240*100]]
    st_m = [float(np.mean(v)) for v in st_raw]
    st_s = [float(np.std(v, ddof=0)) for v in st_raw]
    sup_m = [sup_a[k] for k in t_keys]
    lw_raw = [[80/80*100, 80/80*100, 80/80*100], [3/60*100, 1/60*100, 0/60*100], [60/60*100, 60/60*100, 60/60*100], [179/240*100, 150/240*100, 175/240*100]]
    lw_m = [float(np.mean(v)) for v in lw_raw]
    lw_s = [float(np.std(v, ddof=0)) for v in lw_raw]

    _clean_ax(ax1, grid_axis="y")
    ax1.bar(x - 2 * w, hh_m, w, yerr=hh_s, capsize=1.5, error_kw={"lw": 0.65, "ecolor": INK}, color=BLUE, edgecolor=INK, lw=0.35, label="Householder SGPR", zorder=4)
    ax1.bar(x - 1 * w, sm_m, w, yerr=sm_s, capsize=1.5, error_kw={"lw": 0.65, "ecolor": INK}, color=TEAL, edgecolor=INK, lw=0.35, label="Norm-gated GDR", zorder=4)
    ax1.bar(x + 0 * w, st_m, w, yerr=st_s, capsize=1.5, error_kw={"lw": 0.65, "ecolor": INK}, color=BLUE_MID, edgecolor=INK, lw=0.35, label="Static readout", zorder=4)
    ax1.bar(x + 1 * w, sup_m, w, color=AMBER, edgecolor=INK, lw=0.35, label="Sup. recency cache", zorder=4)
    ax1.bar(x + 2 * w, lw_m, w, yerr=lw_s, capsize=1.5, error_kw={"lw": 0.65, "ecolor": INK}, color="#E3E3E3", edgecolor=GRAY_DARK, lw=0.45, hatch="///", label="LoRA 1K window", zorder=3)

    ax1.set_xticks(x)
    ax1.set_xticklabels(tracks)
    ax1.set_ylim(0, 138)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("(a) Controlled associative tracking", loc="left", pad=6)
    ax1.legend(frameon=False, loc="upper left", fontsize=6.3, ncol=2, columnspacing=0.55, handletextpad=0.35, labelspacing=0.22)

    tq1 = v9["timeqa_counterfactual_1k"]["metrics"]
    tq2 = v9["timeqa_counterfactual_2k"]["metrics"]
    tq_groups = ["1K filler\n(indep. joint)", "2K filler\n(indep. joint)", "2K filler\n(CF both-flip)"]
    x2 = np.arange(len(tq_groups), dtype=float)
    w2 = 0.145
    tq_methods = [
        ("hare_v2", "HARE-Unified", BLUE, None),
        ("sup_matched_indep", "Sup. matched cache", AMBER, None),
        ("rec_cache_0.85", "Rec. cache (0.85)", TEAL, None),
        ("sim_cache_soft", "Sim. cache (soft)", BLUE_MID, None),
        ("run_mean", "Running mean", GRAY_MID, None),
        ("reset", "Stateless reset", "#E3E3E3", "///"),
    ]
    _clean_ax(ax2, grid_axis="y")
    for idx, (mkey, mlabel, mcol, mhatch) in enumerate(tq_methods):
        vals = [
            tq1[mkey]["stream_a_joint"],
            tq2[mkey]["stream_a_joint"],
            tq2[mkey]["cf_both_flip"],
        ]
        offset = (idx - 2.5) * w2
        ax2.bar(
            x2 + offset, vals, w2,
            color=mcol,
            edgecolor=GRAY_DARK if mhatch else INK,
            lw=0.45 if mhatch else 0.35,
            hatch=mhatch,
            label=mlabel,
            zorder=4 if not mhatch else 3,
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(tq_groups)
    ax2.set_ylim(0, 108)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("(b) TimeQA-Stream independent & CF flip", loc="left", pad=6)
    ax2.legend(frameon=False, loc="upper left", fontsize=6.0, ncol=2, columnspacing=0.48, handletextpad=0.35, labelspacing=0.22)

    plt.tight_layout(w_pad=1.8)
    fig.savefig(OUT_DIR / "fig_state_tracking.pdf", dpi=300)
    plt.close(fig)


def make_fig3_streaming_latency():
    ag = json.loads((RESULTS / "streaming_latency_t4.json").read_text(encoding="utf-8"))
    rb = json.loads((RESULTS / "streaming_latency_3090.json").read_text(encoding="utf-8"))["rtx3090_bf16_latency"]
    lat = ag["hare_mean_pool"]["track_c_incremental_latency_and_memory"]
    keys = ["1024_tok_turn_4", "2048_tok_turn_8", "4096_tok_turn_16", "8192_tok_turn_32", "16384_tok_turn_64"]
    Ls = ["1024", "2048", "4096", "8192", "16384"]
    x_k = np.array([1, 2, 4, 8, 16], dtype=float)
    hare_ms = [lat[k]["hare_incremental_ms_this_turn"] for k in keys]
    pref_ms = [lat[k]["full_prefix_reencode_ms_this_turn"] for k in keys]
    r3090_pref = [rb[f"prefix_{L}_ms"]["mean"] for L in Ls]
    r3090_hare = [rb["hare_256_turn_wy256_fused_ms"]["mean"] for _ in Ls]
    pref_gb = [rb[f"prefix_{L}_ms"]["peak_vram_mib"] / 1024.0 for L in Ls]
    hare_gb = [rb["hare_256_turn_wy256_fused_ms"]["peak_vram_mib"] / 1024.0 for _ in Ls]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.50))

    _clean_ax(ax1, grid_axis="y")
    ax1.plot(x_k, pref_ms, color=GRAY_DARK, lw=1.35, ls="--", marker="s", ms=4.2, mfc="white", label="Prefix replay (T4)", zorder=3)
    ax1.plot(x_k, hare_ms, color=BLUE, lw=1.55, marker="o", ms=4.4, label="HARE Triton (T4)", zorder=5)
    ax1.plot(x_k, r3090_pref, color=GRAY_MID, lw=1.20, ls=":", marker="D", ms=3.8, mfc="white", label="Prefix replay (3090)", zorder=2)
    ax1.plot(x_k, r3090_hare, color=BRICK, lw=1.35, ls="-.", marker="^", ms=4.2, mfc="white", label="HARE PyTorch (3090)", zorder=4)
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(x_k)
    ax1.set_xticklabels(["1K", "2K", "4K", "8K", "16K"])
    ax1.set_xlim(0.85, 19.0)
    ax1.set_ylim(16, 7000)
    ax1.set_xlabel("Accumulated prefix length (tokens)")
    ax1.set_ylabel("Per-turn latency (ms)")
    ax1.set_title("(a) Per-turn encoding latency", loc="left", pad=6)
    ax1.legend(frameon=False, loc="upper left", fontsize=6.9, handletextpad=0.40, labelspacing=0.24)

    _clean_ax(ax2, grid_axis="y")
    ax2.plot(x_k, pref_gb, color=GRAY_DARK, lw=1.40, ls="--", marker="s", ms=4.4, mfc="white", label="Prefix replay", zorder=3)
    ax2.plot(x_k, hare_gb, color=BLUE, lw=1.60, marker="o", ms=4.6, label="HARE incremental", zorder=4)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(x_k)
    ax2.set_xticklabels(["1K", "2K", "4K", "8K", "16K"])
    ax2.set_xlim(0.85, 19.0)
    ax2.set_ylim(0.0, 5.2)
    ax2.set_yticks([0, 1, 2, 3, 4, 5])
    ax2.set_xlabel("Accumulated prefix length (tokens)")
    ax2.set_ylabel("Peak GPU memory (GiB)")
    ax2.set_title("(b) Peak memory footprint (RTX 3090)", loc="left", pad=6)
    ax2.legend(frameon=False, loc="upper left", fontsize=7.1, handletextpad=0.40, labelspacing=0.26)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig_streaming_latency.pdf", dpi=300)
    plt.close(fig)


def make_fig4_video_memory():
    m = json.loads((RESULTS / "omni_video_memory.json").read_text(encoding="utf-8"))
    loc = json.loads((RESULTS / "omni_localization.json").read_text(encoding="utf-8"))
    sb = m["suite_b_nested_matched_horizons_3_6_16_32"]
    prem = loc["premature_b_40f"]["role_query"]["exact_hit1_pct"]
    sym = loc["symmetric_dual_episode_40f"]["role_query"]["exact_hit1_pct"]

    ks = [3, 6, 16, 32]
    k_keys = [f"K={k}" for k in ks]

    def grab(arm):
        return [sb[k]["arms"][arm]["top1_4way_acc_pct"] for k in k_keys]

    hare_y = grab("pure_pixel_carry_stock_query")
    hare_lo = [sb[k]["arms"]["pure_pixel_carry_stock_query"]["family_bootstrap_ci95"][0] for k in k_keys]
    hare_hi = [sb[k]["arms"]["pure_pixel_carry_stock_query"]["family_bootstrap_ci95"][1] for k in k_keys]
    mean_y = grab("cosine_mean_pool")
    joint_y = grab("stock_offline_joint_pixels")
    win8_y = grab("stock_offline_sliding_8frame")
    rst_y = grab("pure_pixel_reset")
    swap_y = grab("swapped_visual_state")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1.08, 1.0]})

    _clean_ax(ax1, grid_axis="y")
    ax1.axhline(25.0, color=GRAY_LIGHT, lw=0.85, ls=":", zorder=1)
    ax1.fill_between(ks, hare_lo, hare_hi, color=BLUE, alpha=0.13, zorder=2)
    ax1.plot(ks, mean_y, color=GRAY_DARK, lw=1.20, ls="--", marker="s", ms=3.8, mfc="white", label="Frame mean", zorder=3)
    ax1.plot(ks, hare_y, color=BLUE, lw=1.65, marker="o", ms=4.5, label="HARE-Omni", zorder=5)
    ax1.plot(ks, joint_y, color=TEAL, lw=1.30, ls="-.", marker="D", ms=3.8, mfc="white", label="Joint attention", zorder=4)
    ax1.plot(ks, rst_y, color=GRAY_MID, lw=1.05, ls="-", label="State reset", zorder=2)
    ax1.plot(ks, win8_y, color=AMBER, lw=1.10, ls=":", marker="v", ms=3.8, mfc="white", label="8-frame window", zorder=3)
    ax1.plot(ks, swap_y, color=BRICK, lw=1.05, ls="--", marker="x", ms=4.0, label="Swapped state", zorder=2)

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ks)
    ax1.set_xticklabels(["3\n(1.3K)", "6\n(2.1K)", "16\n(4.7K)", "32\n(8.8K)"])
    ax1.set_xlim(2.5, 39.0)
    ax1.set_ylim(12, 124)
    ax1.set_yticks([25, 50, 75, 100])
    ax1.set_xlabel("Intervening filler frames $K$ (visual tokens)")
    ax1.set_ylabel("4-way accuracy (%)")
    ax1.set_title("(a) Whole-clip memory across horizon $K$", loc="left", pad=6)
    ax1.legend(frameon=False, loc="upper left", fontsize=6.3, ncol=2, columnspacing=0.60, handletextpad=0.35, labelspacing=0.22)

    loc_items = [
        ("hare_carry", "HARE-Omni"),
        ("reset", "Reset"),
        ("ema_0.80", "EMA (0.80)"),
        ("ema_0.90", "EMA (0.90)"),
        ("last_b_heur", "Final-B"),
        ("run_mean", "Run. mean"),
        ("win12_mean", "12-fr win."),
    ]
    x2 = np.arange(len(loc_items), dtype=float)
    w2 = 0.34
    prem_vals = [prem[k] for k, _ in loc_items]
    sym_vals = [sym[k] for k, _ in loc_items]

    _clean_ax(ax2, grid_axis="y")
    ax2.bar(x2 - w2 / 2, prem_vals, w2, color=GRAY_LIGHT, edgecolor=GRAY_DARK, lw=0.45, label="Premature-B", zorder=3)
    ax2.bar(x2 + w2 / 2, sym_vals, w2, color=BLUE, edgecolor=INK, lw=0.40, label="Symmetric dual", zorder=4)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in loc_items], rotation=28, ha="right")
    ax2.set_ylim(0, 102)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylabel("Exact frame Hit@1 (%)")
    ax2.set_title("(b) 40-frame event localization", loc="left", pad=6)
    ax2.legend(frameon=False, loc="upper right", fontsize=6.9, handletextpad=0.35)

    plt.tight_layout(w_pad=1.8)
    fig.savefig(OUT_DIR / "fig_video_memory.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_state_tracking()
    make_fig3_streaming_latency()
    make_fig4_video_memory()
    print("ALL_4_FIGURES_GENERATED_OK")
