# -*- coding: utf-8 -*-
"""step27_figures_v2.py — 用 analysis_v2（corr 口径）数据重生成 main.tex 引用的
6 张无脚本留存的图（初版由 inline python 生成，脚本未留存）。

覆盖（图注规格见 main.tex 对应 caption；文件名对齐稿件 Figure 编号）：
    fig02_sample_overview_seq8.png   (A) release 人数 (B) age×sex 组 (C) CBCL 完整性
    fig05_mss_age_gam_both_cohorts.png  5 频带 GAM 曲线（seq6 上排 + seq8 下排）+ 右侧 Spearman 条形
    fig06_mss_accuracy_seq8.png      (A) α MSS vs accuracy (B) partial corr 条形 (C) zero/non-zero
    fig07_mss_cbcl_roc_seq8.png      (A) partial corr 热图 (B) p-factor AUC 条形 (C) AUC forest
    fig04_mss_band_age_heatmap_seq8.png (A) mean MSS 热图 (B) SD 热图
    fig11_gam_df_sensitivity.png     α MSS vs age，df=3--7 B-spline（seq6 + seq8）

数据源（全部 corr 修正口径，经 HBN_ANALYSIS_DIR 切换）：
    results/analysis_v2/sample_audit_seq{6,8}.csv
    results/analysis_v2/mss_per_subject_seq{6,8}.csv
    results/analysis_v2/mss_age_gam_seq{6,8}.csv
    results/analysis_v2/seq_accuracy_seq{6,8}.csv
    results/analysis_v2/mss_cbcl_partial_seq{6,8}.csv
    results/analysis_v2/mss_cbcl_roc_seq{6,8}_{factor}.csv

用法（默认即读 analysis_v2，env 可选覆盖）：
    python step27_figures_v2.py
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BAND_ORDER  # noqa: E402
from plot_style import (C_DATA, C_SIGNIF, SEX_COLORS,  # noqa: E402
                        COHORT_COLORS)
from utils import (compute_auc_ci, compute_partial_corr,  # noqa: E402
                   fit_gam, fdr_correction)

# nature-figure QA：面板对齐 gate（技能可用时接入，缺失则降级不阻断）
_SKILL_SCRIPTS = (Path.home() / ".trae-cn" / "skills"
                  / "nature-figure" / "scripts")
if _SKILL_SCRIPTS.is_dir() and str(_SKILL_SCRIPTS) not in sys.path:
    sys.path.append(str(_SKILL_SCRIPTS))
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except Exception:  # noqa: BLE001
    require_matplotlib_panel_alignment = None

PAPER_FIG_DIR = Path(os.environ.get(
    "HBN_PAPER_FIG_DIR", r"d:\TanHuangWork\HBN2\paper\figures"))
# 权威口径：analysis_v2（corr 修正）。config.ANALYSIS_DIR 默认指向已过期的
# results/analysis，不得使用——此前一次误用导致图中 Spearman 与正文 Table 1 矛盾。
ANALYSIS_DIR = Path(os.environ.get(
    "HBN_ANALYSIS_DIR",
    str(Path(__file__).resolve().parents[1] / "results" / "analysis_v2")))

BANDS = list(BAND_ORDER)
BAND_LABELS = {b: b.capitalize() for b in BANDS}
AGE_GROUPS = [("5-8", 5, 9), ("9-12", 9, 13), ("13-16", 13, 17), ("17-21", 17, 22)]
CBCL_VARS = ["p_factor", "attention", "internalizing", "externalizing"]
CBCL_LABELS = {"p_factor": "P-factor", "attention": "Attention",
               "internalizing": "Internalizing", "externalizing": "Externalizing"}
C_M, C_F = SEX_COLORS["M"], SEX_COLORS["F"]
C_SIG = C_SIGNIF
C_BAR = C_DATA

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42,
})


def save(fig, name):
    out = PAPER_FIG_DIR / name
    fig.savefig(out, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")  # 矢量 PDF
    fig.savefig(out.with_suffix(".svg"), facecolor="white")  # 矢量 SVG
    if require_matplotlib_panel_alignment is not None:
        try:
            require_matplotlib_panel_alignment(fig)
        except Exception as exc:  # noqa: BLE001  仅告警，不阻断交付
            print(f"[panel-align] WARN {out.stem}: {exc}")
    plt.close(fig)
    print("saved:", out.name)


def load_subjects(seq):
    return pd.read_csv(ANALYSIS_DIR / f"mss_per_subject_{seq}.csv")


def load_mss_matrix(df):
    mss = df[[f"mss_{b}" for b in BANDS]].to_numpy(dtype=float)
    ages = df["age"].to_numpy(dtype=float)
    return mss, ages


def age_group_labels(ages):
    labels = np.full(len(ages), "", dtype=object)
    for name, lo, hi in AGE_GROUPS:
        m = (ages >= lo) & (ages < hi)
        labels[m] = name
    return labels


# ── Figure 01: sample overview (seq8) ──────────────────────────────────────
def fig01_sample_overview():
    """P1 排版：删 (C) CBCL 完整性面板（与正文 Table 1 重复、无增量信息），
    改两行布局并收窄画布至 180mm；release 刻度改为 R1–R9。"""
    audit = pd.read_csv(ANALYSIS_DIR / "sample_audit_seq8.csv")
    df = load_subjects("seq8")
    fig, axes = plt.subplots(2, 1, figsize=(7.09, 5.4))

    ax = axes[0]
    counts = audit.groupby("release")["subject_id"].nunique().sort_index()
    ax.bar("R" + counts.index.astype(str), counts.values, color="#4C72B0")
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(v), ha="center", va="bottom", fontsize=7)
    ax.set_xlabel("Data release")
    ax.set_ylabel("Participants with usable EEG")
    ax.set_title("(A) Usable EEG per release", loc="left", fontsize=8.5)

    ax = axes[1]
    labels = age_group_labels(df["age"].to_numpy(dtype=float))
    width = 0.38
    xs = np.arange(len(AGE_GROUPS))
    for k, (sex, color, lab) in enumerate(
            [("M", C_M, "Male"), ("F", C_F, "Female")]):
        vals = [int(((labels == g[0]) & (df["sex"].astype(str) == sex)).sum())
                for g in AGE_GROUPS]
        ax.bar(xs + (k - 0.5) * width, vals, width, color=color, label=lab)
        for x, v in zip(xs + (k - 0.5) * width, vals):
            ax.text(x, v, str(v), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(xs)
    ax.set_xticklabels([g[0] for g in AGE_GROUPS])
    ax.set_xlabel("Age group (years)")
    ax.set_ylabel("Participants")
    ax.legend(frameon=False)
    ax.set_title(f"(B) Age $\\times$ sex distribution (n = {len(df)})",
                 loc="left", fontsize=8.5)

    fig.tight_layout()
    save(fig, "fig02_sample_overview_seq8.png")


# ── Figure 03: GAM age trajectories (seq6 + seq8) ─────────────────────────
def fig03_gam_seq6():
    """双队列 GAM 图，三行布局（180mm 宽，缩印字号可读）：
        seq6 (A–E) / seq8 (F–J)，同排共享 y 量程（P1–P99）；
        (K) 全宽 Spearman ρ，两队列并排 10 柱。
    审稿意见 N4：原图仅含 seq6 GAM 曲线，而正文同时讨论两个队列。
    P1：原图 13.73in 画布缩到 180mm 后字号 ~4.5pt 不可读；且无面板字母、
    同排 y 量程不一致。
    """
    from scipy.stats import spearmanr

    seqs = ["seq6", "seq8"]
    n_band = len(BANDS)
    fig = plt.figure(figsize=(7.09, 7.6))
    gs = fig.add_gridspec(3, n_band, height_ratios=[1, 1, 0.85],
                          hspace=0.52, wspace=0.32)
    letters = "ABCDEFGHIJK"
    li = 0
    for r, seq in enumerate(seqs):
        df = load_subjects(seq)
        gam = pd.read_csv(ANALYSIS_DIR / f"mss_age_gam_{seq}.csv").set_index("band")
        mss, ages = load_mss_matrix(df)
        # 同排共享 y 量程：跨 band 的 P1–P99
        lo_p, hi_p = np.nanpercentile(mss, [1, 99])
        pad = (hi_p - lo_p) * 0.08
        for b, band in enumerate(BANDS):
            ax = fig.add_subplot(gs[r, b])
            col = mss[:, b]
            mask = ~(np.isnan(col) | np.isnan(ages))
            x, y = ages[mask], col[mask]
            ax.scatter(x, y, s=4, alpha=0.30, color=C_DATA, linewidths=0)
            F, p, edof, fit = fit_gam(y, x)
            if fit[0] is not None:
                xg, yg, lo, hi = fit
                ax.plot(xg, yg, color="#333333", lw=1.4)
                ax.fill_between(xg, lo, hi, color="#333333", alpha=0.15)
            q = float(gam.loc[band, "p_fdr"])
            ax.set_title(f"({letters[li]}) {BAND_LABELS[band]}\n"
                         f"$q_{{\\mathrm{{FDR}}}}$={q:.2f}", fontsize=7.5)
            ax.set_ylim(lo_p - pad, hi_p + pad)
            ax.tick_params(labelsize=6.5)
            if r == 1:
                ax.set_xlabel("Age (years)", fontsize=7.5)
            if b == 0:
                ax.set_ylabel(f"MSS\n({seq}, n={len(df)})", fontsize=7.5)
            li += 1

    # (K) 全宽：两队列 Spearman rho 并排（10 柱，队列间留隔）
    ax = fig.add_subplot(gs[2, :])
    width = 0.38
    all_rho = []
    per_seq = {}
    for si, seq in enumerate(seqs):
        d = load_subjects(seq)
        m, a = load_mss_matrix(d)
        rhos, ps = [], []
        for b, band in enumerate(BANDS):
            col = m[:, b]
            mask = ~(np.isnan(col) | np.isnan(a))
            rho, p = spearmanr(a[mask], col[mask])
            rhos.append(rho)
            ps.append(p)
        _, qs = fdr_correction(np.asarray(ps))
        per_seq[seq] = (rhos, qs)
        all_rho.extend(rhos)
    span = max(abs(min(all_rho)), abs(max(all_rho)))
    gap = 0.7
    for si, seq in enumerate(seqs):
        rhos, qs = per_seq[seq]
        base = si * (n_band + gap)
        colors = [C_SIG if q < 0.05 else COHORT_COLORS[seq] for q in qs]
        xs = np.arange(n_band) + base
        ax.bar(xs, rhos, width=width * 0.9, color=colors, label=seq)
        for i, (rho, q) in enumerate(zip(rhos, qs)):
            va = "bottom" if rho >= 0 else "top"
            dy = span * 0.05 if rho >= 0 else -span * 0.05
            ax.text(xs[i], rho + dy, f"{rho:+.3f}\nq={q:.3f}",
                    ha="center", va=va, fontsize=5.5)
    ax.axhline(0, color="black", lw=0.8)
    ticks = np.concatenate([np.arange(n_band), np.arange(n_band) + n_band + gap])
    ax.set_xticks(ticks)
    ax.set_xticklabels([BAND_LABELS[b] for b in BANDS] * 2, fontsize=6.5)
    ax.text((n_band - 1) / 2, -0.34, "seq6",
            transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=7.5, fontweight="bold", color=COHORT_COLORS["seq6"])
    ax.text(n_band + gap + (n_band - 1) / 2, -0.34, "seq8",
            transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=7.5, fontweight="bold", color=COHORT_COLORS["seq8"])
    ax.set_ylabel("Spearman $\\rho$ (MSS vs age)", fontsize=7.5)
    ax.set_ylim(-span * 1.7, span * 1.7)
    ax.set_title("(K) Spearman correlations, both cohorts", loc="left",
                 fontsize=8)
    # 图例与右下角 seq8 Gamma 注释（+0.051 q=0.405）重叠；轴下方已有同色
    # 粗体 seq6/seq8 分组标签承载同一信息，故不再重复画图例。
    fig.tight_layout()
    save(fig, "fig05_mss_age_gam_both_cohorts.png")


# ── Figure 04: MSS vs accuracy (seq8) ─────────────────────────────────────
def fig04_accuracy_seq8():
    df = load_subjects("seq8")
    acc = pd.read_csv(ANALYSIS_DIR / "seq_accuracy_seq8.csv")
    m = df.merge(acc[["subject_id", "accuracy"]], on="subject_id",
                 how="left", validate="one_to_one")
    fig, axes = plt.subplots(1, 3, figsize=(7.09, 2.9))

    # (A) alpha scatter
    ax = axes[0]
    sub = m[["mss_alpha", "accuracy"]].dropna()
    ax.scatter(sub["accuracy"], sub["mss_alpha"], s=8, alpha=0.4,
               color="#4C72B0")
    rho_all, _ = spearman_safe(sub["accuracy"], sub["mss_alpha"])
    nz = sub[sub["accuracy"] > 0]
    rho_nz, p_nz = spearman_safe(nz["accuracy"], nz["mss_alpha"])
    # 注释放右上角：左上角原位置压住 accuracy≈0.13、MSS≈122 的散点；
    # 右上区域（accuracy>0.45）最高点 MSS≈55，无遮挡。
    ax.text(0.97, 0.95, f"non-zero: $\\rho$={rho_nz:.3f}, p={p_nz:.3g}",
            transform=ax.transAxes, va="top", ha="right", fontsize=8)
    ax.set_xlabel("Task accuracy")
    ax.set_ylabel("MSS ($\\alpha$)")
    ax.set_title("(A) MSS($\\alpha$) vs accuracy")

    # (B) partial corr per band (age + sex)
    ax = axes[1]
    sexm = (m["sex"].astype(str) == "M").astype(float)
    rs, qs = [], []
    for band in BANDS:
        ok = m[f"mss_{band}"].notna() & m["accuracy"].notna() & m["age"].notna()
        cov = np.column_stack([m.loc[ok, "age"].to_numpy(float),
                               sexm[ok].to_numpy(float)])
        r, p = compute_partial_corr(m.loc[ok, f"mss_{band}"].to_numpy(float),
                                    m.loc[ok, "accuracy"].to_numpy(float),
                                    cov)
        rs.append(r)
        qs.append(p)
    _, qs = fdr_correction(np.asarray(qs))
    colors = [C_SIG if q < 0.05 else "#4C72B0" for q in qs]
    ax.bar(np.arange(5), rs, color=colors)
    ax.axhline(0, color="black", lw=0.8)
    for i, (r, q) in enumerate(zip(rs, qs)):
        ax.text(i, r + (0.004 if r >= 0 else -0.004), f"q={q:.2f}",
                ha="center", va="bottom" if r >= 0 else "top", fontsize=7)
    lo, hi = min(min(rs), 0.0), max(max(rs), 0.0)
    span = (hi - lo) if hi > lo else 1.0
    ax.set_ylim(lo - 0.15 * span, hi + 0.32 * span)  # 标签不出面板、不压标题
    ax.set_xticks(np.arange(5))
    ax.set_xticklabels(BAND_LABELS, fontsize=7.5)
    ax.set_ylabel("Partial $r$ (age, sex controlled)")
    ax.set_title("(B) MSS vs accuracy per band")

    # (C) zero vs non-zero
    ax = axes[2]
    groups, labels = [], []
    for lab, sub_m in [("accuracy = 0", m[m["accuracy"] == 0]),
                       ("accuracy > 0", m[m["accuracy"] > 0])]:
        groups.append(sub_m["mss_alpha"].dropna().to_numpy(float))
        labels.append(f"{lab}\n(n={len(sub_m['mss_alpha'].dropna())})")
    bp = ax.boxplot(groups, tick_labels=labels, patch_artist=True,
                    medianprops=dict(color="black"))
    for patch in bp["boxes"]:
        patch.set_facecolor("#4C72B0")
        patch.set_alpha(0.6)
    ax.set_ylabel("MSS ($\\alpha$)")
    ax.set_title("(C) Zero vs non-zero accuracy")

    fig.tight_layout()
    save(fig, "fig06_mss_accuracy_seq8.png")


def spearman_safe(x, y):
    from scipy.stats import spearmanr
    return spearmanr(x, y)


# ── Figure 05: MSS vs CBCL (seq8) ─────────────────────────────────────────
def fig05_cbcl_seq8():
    """P1 排版：(A) 20 个格内数值全打印且无一格显著，文字过密易误导成对
    比较 → 去掉数值，仅对 p_FDR<0.05 的格画 *（当前数据无显著格，热图只
    留色编码+色条；数值见 SI 表）；(B) AUC 柱状自 0.35 起有夸大效应之嫌 →
    改点+CI 森林图、收紧量程并标注每 band n；(C) 同样加 n 角注。画布收窄
    至 180mm。C2：(C) AUC 数值列固定在 x=0.615（attention CI 上限 0.600），
    原固定 x=0.56 会压在 attention 的 CI 线上。"""
    part = pd.read_csv(ANALYSIS_DIR / "mss_cbcl_partial_seq8.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.09, 3.0))

    # (A) partial corr heatmap band x cbcl
    ax = axes[0]
    mat = np.full((5, 4), np.nan)
    sig = np.zeros_like(mat, dtype=bool)
    for _, row in part.iterrows():
        bi = BANDS.index(row["band"])
        ci = CBCL_VARS.index(row["cbcl"])
        mat[bi, ci] = row["r"]
        sig[bi, ci] = row["p_fdr"] < 0.05
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.15, vmax=0.15, aspect="auto")
    for bi in range(5):
        for ci in range(4):
            if sig[bi, ci]:
                ax.text(ci, bi, "*", ha="center", va="center",
                        fontsize=10, fontweight="bold", color="black")
    ax.set_xticks(range(4))
    ax.set_xticklabels([CBCL_LABELS[v] for v in CBCL_VARS], rotation=20,
                       ha="right", fontsize=6.5)
    ax.set_yticks(range(5))
    ax.set_yticklabels(BAND_LABELS, fontsize=6.5)
    ax.set_title("(A) Partial $r$ (age, sex controlled)", loc="left",
                 fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.85)

    # (B) p-factor AUC：点 + 95% CI 森林（不再用 0.35 起的截断柱）
    ax = axes[1]
    roc = pd.read_csv(ANALYSIS_DIR / "mss_cbcl_roc_seq8_p_factor.csv")
    for i, (a, lo, hi) in enumerate(
            zip(roc["auc"], roc["auc_ci_low"], roc["auc_ci_high"])):
        ax.plot([i, i], [lo, hi], color="#333333", lw=1.2)
        ax.plot(i, a, "o", color=C_BAR, ms=4.5)
    ax.axhline(0.5, color="black", lw=0.8, ls="--")
    ax.set_xticks(np.arange(5))
    ax.set_xticklabels(BAND_LABELS, fontsize=6.5, rotation=45, ha="right")
    ax.set_ylabel("ROC AUC (high vs low P-factor)")
    ax.set_ylim(0.42, 0.62)
    ax.text(0.03, 0.03,
            f"n = {int(roc['n_lo'].iloc[0])} vs {int(roc['n_hi'].iloc[0])} per band",
            transform=ax.transAxes, fontsize=6.5, va="bottom", color="0.25")
    ax.set_title("(B) AUC ± 95% CI per band (P-factor)", loc="left",
                 fontsize=8)

    # (C) AUC forest per cbcl factor (alpha band)
    ax = axes[2]
    r_last = None
    for k, v in enumerate(CBCL_VARS):
        r = pd.read_csv(ANALYSIS_DIR / f"mss_cbcl_roc_seq8_{v}.csv")
        r_last = r
        row = r[r["band"] == "alpha"].iloc[0]
        y = 3 - k
        color = C_SIG if not (row["auc_ci_low"] <= 0.5 <= row["auc_ci_high"]) \
            else C_BAR
        ax.plot([row["auc_ci_low"], row["auc_ci_high"]], [y, y],
                color=color, lw=1.4)
        ax.plot(row["auc"], y, "o", color=color, ms=5)
        ax.text(0.615, y, f"{row['auc']:.2f}", va="center", fontsize=6.5)
    ax.axvline(0.5, color="black", lw=0.8, ls="--")
    ax.set_yticks(range(4))
    ax.set_yticklabels([CBCL_LABELS[v] for v in reversed(CBCL_VARS)],
                       fontsize=6.5)
    ax.set_xlabel("ROC AUC ($\\alpha$ band)")
    ax.set_xlim(0.35, 0.68)
    # 底部留出空带放 n 角注：默认 5% 边距会把 (0.03,0.03) 角注顶到
    # Externalizing 行高度，横向撞上其 AUC 数值标签（缩印后不可读）。
    ax.set_ylim(-1.1, 3.4)
    ax.text(0.03, 0.04,
            f"n = {int(r_last['n_lo'].iloc[0])} vs {int(r_last['n_hi'].iloc[0])} per factor",
            transform=ax.transAxes, fontsize=6.5, va="center", color="0.25")
    ax.set_title("(C) AUC forest (MSS($\\alpha$))", loc="left", fontsize=8)

    fig.tight_layout()
    save(fig, "fig07_mss_cbcl_roc_seq8.png")


# ── Figure 06: band x age heatmaps (seq8) ─────────────────────────────────
def fig06_heatmap_seq8():
    df = load_subjects("seq8")
    mss, ages = load_mss_matrix(df)
    labels = age_group_labels(ages)
    gnames = [g[0] for g in AGE_GROUPS]
    mean_mat = np.zeros((5, 4))
    sd_mat = np.zeros((5, 4))
    for gi, g in enumerate(AGE_GROUPS):
        sel = labels == g[0]
        for bi in range(5):
            col = mss[sel, bi]
            col = col[~np.isnan(col)]
            mean_mat[bi, gi] = np.mean(col) if len(col) else np.nan
            sd_mat[bi, gi] = np.std(col, ddof=1) if len(col) else np.nan
    fig, axes = plt.subplots(1, 2, figsize=(7.09, 3.0))
    import matplotlib.colors as mcolors
    for ax, mat, title, fmt in [
            (axes[0], mean_mat, "(A) Mean MSS", "{:.1f}"),
            (axes[1], sd_mat, "(B) SD of MSS", "{:.1f}")]:
        im = ax.imshow(mat, cmap="viridis", aspect="auto")   # 两面板统一 viridis
        norm = mcolors.Normalize(vmin=np.nanmin(mat), vmax=np.nanmax(mat))
        cmap = plt.get_cmap("viridis")
        for bi in range(5):
            for gi in range(4):
                # 按格子底色亮度自适应文字色，保证对比度
                rgba = cmap(norm(mat[bi, gi]))
                lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                ax.text(gi, bi, fmt.format(mat[bi, gi]), ha="center",
                        va="center", fontsize=7.5,
                        color="white" if lum < 0.55 else "black")
        ax.set_xticks(range(4))
        ax.set_xticklabels(gnames)
        ax.set_xlabel("Age group (years)")
        ax.set_yticks(range(5))
        ax.set_yticklabels(BAND_LABELS)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    save(fig, "fig04_mss_band_age_heatmap_seq8.png")


# ── Figure S1: GAM df sensitivity (seq6 + seq8, alpha) ────────────────────
def figS1_gam_df():
    """P1：(1) 主分析 df=5 加 GLM 95% CI 带（其余 df 仅曲线）；
    (2) 每岁被试 ≤ 15 的年龄区间灰化并标注（回应「边缘处分歧增大」）；
    (3) 图例移出数据区至 figure 顶部；面板字母；180mm 画布。"""
    from utils import fit_gam
    fig, axes = plt.subplots(1, 2, figsize=(7.09, 3.4))
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, 5))
    for ax, seq, letter in [(axes[0], "seq6", "A"), (axes[1], "seq8", "B")]:
        df = load_subjects(seq)
        sub = df[["age", "mss_alpha"]].dropna()
        x, y = sub["age"].to_numpy(float), sub["mss_alpha"].to_numpy(float)
        ax.scatter(x, y, s=5, alpha=0.3, color="#bbbbbb", linewidths=0)
        # 稀疏年龄区间灰化（每 1 岁窗被试数 ≤ 15）
        bins = np.arange(np.floor(x.min()), np.ceil(x.max()) + 1.0, 1.0)
        cnt, _ = np.histogram(x, bins=bins)
        sparse = bins[:-1][cnt <= 15]
        if len(sparse):
            groups = np.split(sparse, np.where(np.diff(sparse) > 1.5)[0] + 1)
            for g in groups:
                ax.axvspan(g[0] - 0.5, g[-1] + 1.5, color="0.90", zorder=0)
            ax.text(0.02, 0.97, "shaded: $\\leq$15 participants per year",
                    transform=ax.transAxes, ha="left", va="top",
                    fontsize=6, color="0.35")
        for c, k in zip(colors, [3, 4, 5, 6, 7]):
            # 修订（执行清单 2.4）：与主分析同一模型实现（utils.fit_gam，
            # GLMGam + BSplines），预测基由训练 smoother 的结点变换生成，
            # 旧版 patsy bs(df=k) 在网格上重建样条导致结点随预测数据漂移。
            F, p, edof, (gx, yg, lo, hi) = fit_gam(y, x, n_splines=k)
            print(f"  figS1 {seq} df={k}: F={F:.3f}, p={p:.4g}, edof={edof:.2f}")
            if k == 5:      # 主分析自由度：95% CI 带
                ax.fill_between(gx, lo, hi, color=c, alpha=0.18, lw=0)
            ax.plot(gx, yg, color=c, lw=1.4, label=f"df={k}")
        ax.set_xlabel("Age (years)")
        ax.set_ylabel("MSS ($\\alpha$)")
        ax.set_title(f"({letter}) {seq} (n = {len(sub)})", loc="left",
                     fontsize=8)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, frameon=False, fontsize=7,
               loc="upper center", bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, "fig11_gam_df_sensitivity.png")


def main():
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig01_sample_overview()
    fig03_gam_seq6()
    fig04_accuracy_seq8()
    fig05_cbcl_seq8()
    fig06_heatmap_seq8()
    figS1_gam_df()
    print("ALL DONE")


if __name__ == "__main__":
    main()
