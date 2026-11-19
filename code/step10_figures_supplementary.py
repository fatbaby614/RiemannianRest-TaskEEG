# -*- coding: utf-8 -*-
r"""
step10_figures_supplementary.py — 补充图（Figure 6/7/9/10 + S1–S3）

输出（paper/figures/）：
    figure06_mss_cbcl_partial_*.png    MSS vs CBCL 偏相关条形图
    figure07_roc_curves_*.png          ROC 曲线叠加
    figure09_corr_heat_*.png           频带间 MSS 相关矩阵
    figure10_age_stratified_*.png      年龄分层 MSS 趋势
    figureS1_topomap_rest_*.png        RestingState 头顶图
    figureS2_topomap_seq_*.png         Seq 头顶图
    figureS3_summary_*.png             综合摘要
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from config import (
    BAND_ORDER, ANALYSIS_DIR, PAPER_FIG_DIR, CBCL_VARS, PRIORITY_BANDS,
)
from plot_style import (
    apply_global_style, C_PRIMARY, C_SECONDARY, C_MINT, C_SIGNIF,
    band_color, set_axes_style,
)
from utils import setup_logging

apply_global_style()
logger = setup_logging("step10_figures_supplementary", to_file=False)


def _load_mss(seq_label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    p = ANALYSIS_DIR / f"mss_per_subject_{seq_label}.npz"
    d = np.load(p, allow_pickle=True)
    cbcl = {v: d[v] for v in CBCL_VARS if v in d.files}
    return d["mss"], d["subject_ids"], d["ages"], d["sexes"], cbcl


# ── Figure 6: MSS vs CBCL 偏相关条形图 ───────────────────────────────────
def fig06_cbcl_partial(seq_label: str) -> None:
    p = ANALYSIS_DIR / f"mss_cbcl_partial_{seq_label}.csv"
    if not p.exists():
        logger.warning(f"{p.name} not found, skip figure06")
        return
    df = pd.read_csv(p)
    if df.empty:
        return
    cbcls = df["cbcl"].unique().tolist()
    fig, axes = plt.subplots(1, len(cbcls), figsize=(3.0 * len(cbcls), 3.0),
                              sharey=True, squeeze=False)
    axes = axes[0]
    for i, v in enumerate(cbcls):
        ax = axes[i]
        sub = df[df["cbcl"] == v].sort_values("band")
        x = np.arange(len(sub))
        # 兼容 band 列存为字符串（如 'delta'）或整数（0..4）
        band_labels = [_band_label(b) for b in sub["band"]]
        ax.bar(x, sub["r"], color=[band_color(lbl) for lbl in band_labels],
               alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(band_labels)
        ax.set_title(v)
        ax.axhline(0, color="black", lw=0.5)
        set_axes_style(ax)
    axes[0].set_ylabel("Partial r (controlling age+sex)")
    fig.suptitle(f"Figure 6. MSS-CBCL partial correlation — {seq_label}")
    fig.tight_layout()
    out = PAPER_FIG_DIR / f"figure06_mss_cbcl_partial_{seq_label}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"figure06 → {out}")


def _band_label(b) -> str:
    """把 band 列（可能是 int 或 str）转成 BAND_ORDER 中的字符串标签。"""
    s = str(b)
    if s.isdigit():
        idx = int(s)
        if 0 <= idx < len(BAND_ORDER):
            return BAND_ORDER[idx]
    return s


# ── Figure 7: ROC 曲线叠加 ───────────────────────────────────────────────
def fig07_roc(seq_label: str) -> None:
    from sklearn.metrics import roc_curve
    fig, axes = plt.subplots(1, len(CBCL_VARS), figsize=(3.5 * len(CBCL_VARS), 3.0),
                              sharey=True, squeeze=False)
    axes = axes[0]
    mss, sids, ages, sexes, cbcl = _load_mss(seq_label)
    for i, v in enumerate(CBCL_VARS):
        ax = axes[i]
        if v not in cbcl:
            continue
        for b, band in enumerate(PRIORITY_BANDS):
            col = mss[:, BAND_ORDER.index(band)]
            mask = ~(np.isnan(col) | np.isnan(cbcl[v]))
            if mask.sum() < 30:
                continue
            thr_hi = np.nanpercentile(cbcl[v][mask], 75)
            thr_lo = np.nanpercentile(cbcl[v][mask], 25)
            sel = mask & ((cbcl[v] >= thr_hi) | (cbcl[v] <= thr_lo))
            y_true = (cbcl[v][sel] >= thr_hi).astype(int)
            y_score = col[sel]
            if len(np.unique(y_true)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y_true, y_score)
            ax.plot(fpr, tpr, color=band_color(band), lw=1.5,
                    label=f"{band} (n={sel.sum()})")
        ax.plot([0, 1], [0, 1], "k:", lw=0.6)
        ax.set_xlabel("FPR")
        ax.set_title(v)
        ax.legend(fontsize=7, loc="lower right")
        set_axes_style(ax)
    axes[0].set_ylabel("TPR")
    fig.suptitle(f"Figure 7. ROC: MSS → high/low CBCL — {seq_label}")
    fig.tight_layout()
    out = PAPER_FIG_DIR / f"figure07_roc_curves_{seq_label}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"figure07 → {out}")


# ── Figure 9: 频带间 MSS 相关矩阵 ───────────────────────────────────────
def fig09_corr_heat(seq_label: str) -> None:
    mss, sids, ages, sexes, _ = _load_mss(seq_label)
    corr = np.zeros((5, 5))
    pval = np.zeros((5, 5))
    for i in range(5):
        for j in range(5):
            mask = ~(np.isnan(mss[:, i]) | np.isnan(mss[:, j]))
            if mask.sum() < 10:
                continue
            r, p = stats.spearmanr(mss[:, i][mask], mss[:, j][mask])
            corr[i, j] = r
            pval[i, j] = p
    fig, ax = plt.subplots(figsize=(4.5, 4.0))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(BAND_ORDER)
    ax.set_yticklabels(BAND_ORDER)
    for i in range(5):
        for j in range(5):
            sig = "***" if pval[i, j] < 0.001 else "**" if pval[i, j] < 0.01 else "*" if pval[i, j] < 0.05 else ""
            ax.text(j, i, f"{corr[i, j]:.2f}{sig}", ha="center", va="center", fontsize=8)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(f"Figure 9. Band-band MSS correlation — {seq_label}")
    fig.tight_layout()
    out = PAPER_FIG_DIR / f"figure09_corr_heat_{seq_label}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"figure09 → {out}")


# ── Figure 10: 年龄分层 MSS 趋势 ────────────────────────────────────────
def fig10_age_stratified(seq_label: str) -> None:
    mss, sids, ages, sexes, _ = _load_mss(seq_label)
    from config import AGE_GROUPS
    age_groups = []
    for a in ages:
        if np.isnan(a):
            age_groups.append("")
            continue
        for g, (lo, hi) in AGE_GROUPS.items():
            if lo <= a < hi:
                age_groups.append(g)
                break
        else:
            age_groups.append("")
    age_groups = np.array(age_groups)

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    x = np.arange(len(AGE_GROUPS))
    w = 0.15
    for b, band in enumerate(PRIORITY_BANDS):
        medians = []
        for g in AGE_GROUPS:
            vals = mss[age_groups == g, BAND_ORDER.index(band)]
            vals = vals[~np.isnan(vals)]
            medians.append(np.median(vals) if len(vals) > 0 else np.nan)
        ax.bar(x + (b - 1) * w, medians, w, color=band_color(band),
               label=band, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(AGE_GROUPS.keys())
    ax.set_xlabel("Age group")
    ax.set_ylabel("Median MSS")
    ax.set_title(f"Figure 10. Age-stratified MSS — {seq_label}")
    ax.legend(frameon=True)
    set_axes_style(ax)
    fig.tight_layout()
    out = PAPER_FIG_DIR / f"figure10_age_stratified_{seq_label}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"figure10 → {out}")


# ── Figure S1: 头顶图（RestingState alpha 频带参考协方差矩阵） ─────────
def figS1_topomap(seq_label: str) -> None:
    """绘制 alpha 频带群体几何均值的矩阵热图（不依赖 mne 完整布局）。"""
    p = ANALYSIS_DIR / f"c_ref_per_band_{seq_label}.npz"
    if not p.exists():
        logger.warning(f"{p.name} not found, skip figureS1")
        return
    d = np.load(p)
    c_ref = d["c_ref"]  # (5, 128, 128)
    fig, ax = plt.subplots(figsize=(4.5, 4.0))
    im = ax.imshow(c_ref[2], cmap="viridis")  # alpha
    plt.colorbar(im, ax=ax)
    ax.set_title(f"S1. Alpha-band C_ref (geom mean) — {seq_label}")
    fig.tight_layout()
    out = PAPER_FIG_DIR / f"figureS1_c_ref_alpha_{seq_label}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"figureS1 → {out}")


# ── Figure S2: 各频带参考协方差均值 ─────────────────────────────────────
def figS2_c_ref_all(seq_label: str) -> None:
    p = ANALYSIS_DIR / f"c_ref_per_band_{seq_label}.npz"
    if not p.exists():
        return
    d = np.load(p)
    c_ref = d["c_ref"]
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.8))
    for b, band in enumerate(BAND_ORDER):
        ax = axes[b]
        im = ax.imshow(c_ref[b], cmap="viridis")
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(band)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"S2. C_ref per band — {seq_label}")
    fig.tight_layout()
    out = PAPER_FIG_DIR / f"figureS2_c_ref_all_{seq_label}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"figureS2 → {out}")


# ── Figure S3: 综合摘要（MSS 全部指标一张图） ──────────────────────────
def figS3_summary(seq_label: str) -> None:
    mss, sids, ages, sexes, _ = _load_mss(seq_label)
    p = ANALYSIS_DIR / f"mdc_per_band_{seq_label}.csv"
    if not p.exists():
        logger.warning(f"{p.name} not found, skip figureS3")
        return
    mdc = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    x = np.arange(5)
    w = 0.35
    med = [np.nanmedian(mss[:, b]) for b in range(5)]
    sd = [np.std(mss[:, b][~np.isnan(mss[:, b])], ddof=1) for b in range(5)]
    ax.bar(x - w/2, med, w, color=[band_color(b) for b in BAND_ORDER], alpha=0.85,
           label="median(MSS)")
    ax.bar(x + w/2, sd, w, color=[band_color(b) for b in BAND_ORDER], alpha=0.4,
           hatch="//", label="sd(MSS) ≈ MDC")
    ax.set_xticks(x)
    ax.set_xticklabels(BAND_ORDER)
    ax.set_xlabel("Band")
    ax.set_ylabel("MSS / MDC")
    ax.legend()
    ax.set_title(f"S3. MSS summary — {seq_label}")
    set_axes_style(ax)
    fig.tight_layout()
    out = PAPER_FIG_DIR / f"figureS3_summary_{seq_label}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"figureS3 → {out}")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--releases", default=None, help="（兼容参数）")
    ap.parse_args()
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for seq in ("seq6", "seq8"):
        logger.info(f"========== {seq} ==========")
        try:
            fig06_cbcl_partial(seq)
            fig07_roc(seq)
            fig09_corr_heat(seq)
            fig10_age_stratified(seq)
            figS1_topomap(seq)
            figS2_c_ref_all(seq)
            figS3_summary(seq)
        except FileNotFoundError as exc:
            logger.warning(f"{seq} 跳过（缺文件）: {exc}")
        except Exception as exc:
            # 单个图函数崩了不应阻塞其他图
            logger.warning(f"{seq} 单个图函数异常: {type(exc).__name__}: {exc}")
    print("Done. All supplementary figures in:", PAPER_FIG_DIR)


if __name__ == "__main__":
    main()