# -*- coding: utf-8 -*-
r"""
step09_figures_mss_mdc.py — 主图（Figure 1–5 + 8）

输入：
    results/analysis/mss_per_subject_seq{6,8}.npz
    results/analysis/mss_age_gam_seq{6,8}.csv
    results/analysis/mdc_per_band_seq{6,8}.csv
    results/analysis/c_ref_per_band_seq{6,8}.npz

输出（paper/figures/）：
    figure01_mss_distribution_*.png     各频带 MSS 分布
    figure02_mss_age_gam_*.png          GAM 拟合曲线（带 95% CI）
    figure03_mss_by_band_*.png          频带间 MSS 比较（per-subject）
    figure04_mss_by_sex_*.png           性别差异
    figure05_md_by_band_*.png           MDC 柱状图
    figure08_mdc_violin_*.png            MDC 性别×年龄段 violin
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
    BAND_ORDER, ANALYSIS_DIR, PAPER_FIG_DIR,
    PRIORITY_BANDS, AGE_GROUPS,
)
from plot_style import (
    apply_global_style, C_PRIMARY, C_SECONDARY, C_MINT, C_SIGNIF, C_TEXT,
    band_color, set_axes_style,
)
from utils import setup_logging, fit_gam, bootstrap_ci

apply_global_style()
logger = setup_logging("step09_figures_mss_mdc", to_file=False)


def _load_mss(seq_label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p = ANALYSIS_DIR / f"mss_per_subject_{seq_label}.npz"
    d = np.load(p, allow_pickle=True)
    return (d["mss"], d["subject_ids"], d["ages"], d["sexes"])


# ── Figure 1: MSS 分布（5 频带） ─────────────────────────────────────────
def fig01_distribution(seq_label: str) -> None:
    mss, sids, ages, sexes = _load_mss(seq_label)
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.8), sharey=True)
    for b, band in enumerate(BAND_ORDER):
        ax = axes[b]
        col = mss[:, b]
        col = col[~np.isnan(col)]
        ax.hist(col, bins=40, color=band_color(band), alpha=0.85, edgecolor="white")
        med = np.median(col)
        ax.axvline(med, color=C_SIGNIF, ls="--", lw=1.2)
        ax.set_title(f"{band}\nmed={med:.2f}", fontsize=8.5)
        set_axes_style(ax)
    axes[0].set_ylabel("# subjects")
    fig.suptitle(f"Figure 1. MSS distribution — {seq_label}")
    fig.tight_layout()
    out = PAPER_FIG_DIR / f"figure01_mss_distribution_{seq_label}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"figure01 → {out}")


# ── Figure 2: GAM 拟合（每频带 MSS vs Age） ───────────────────────────────
def fig02_gam(seq_label: str) -> None:
    mss, sids, ages, sexes = _load_mss(seq_label)
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.8), sharey=False)
    for b, band in enumerate(BAND_ORDER):
        ax = axes[b]
        col = mss[:, b]
        mask = ~(np.isnan(col) | np.isnan(ages))
        x, y = ages[mask], col[mask]
        ax.scatter(x, y, s=8, alpha=0.4, color=band_color(band))
        F, p, edof, fit = fit_gam(y, x)
        if fit[0] is not None:
            xg, yg, lo, hi = fit
            ax.plot(xg, yg, color=C_PRIMARY, lw=2)
            ax.fill_between(xg, lo, hi, color=C_PRIMARY, alpha=0.15)
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        ax.set_title(f"{band}\nF={F:.2f}, p={p:.3g} ({sig})", fontsize=8.5)
        set_axes_style(ax)
    axes[0].set_ylabel("MSS")
    axes[0].set_xlabel("Age (years)")
    for ax in axes[1:]:
        ax.set_xlabel("Age (years)")
    fig.suptitle(f"Figure 2. GAM fit — {seq_label}")
    fig.tight_layout()
    out = PAPER_FIG_DIR / f"figure02_mss_age_gam_{seq_label}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"figure02 → {out}")


# ── Figure 3: 各频带 MSS 柱状图（per-subject 视角） ───────────────────────
def fig03_per_band(seq_label: str) -> None:
    mss, sids, ages, sexes = _load_mss(seq_label)
    medians = [np.nanmedian(mss[:, b]) for b in range(5)]
    q25 = [np.nanquantile(mss[:, b], 0.25) for b in range(5)]
    q75 = [np.nanquantile(mss[:, b], 0.75) for b in range(5)]
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    x = np.arange(5)
    ax.bar(x, medians, yerr=[np.array(medians) - np.array(q25),
                              np.array(q75) - np.array(medians)],
           color=[band_color(b) for b in BAND_ORDER],
           capsize=4, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(BAND_ORDER)
    ax.set_xlabel("Band")
    ax.set_ylabel("MSS (median [IQR])")
    ax.set_title(f"Figure 3. MSS by band — {seq_label}")
    set_axes_style(ax)
    fig.tight_layout()
    out = PAPER_FIG_DIR / f"figure03_mss_by_band_{seq_label}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"figure03 → {out}")


# ── Figure 4: 性别差异 ─────────────────────────────────────────────────
def fig04_sex_diff(seq_label: str) -> None:
    mss, sids, ages, sexes = _load_mss(seq_label)
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.8), sharey=False)
    sex_arr = np.asarray([str(s) for s in sexes])
    for b, band in enumerate(BAND_ORDER):
        ax = axes[b]
        col = mss[:, b]
        m = col[sex_arr == "M"]
        f = col[sex_arr == "F"]
        m = m[~np.isnan(m)]
        f = f[~np.isnan(f)]
        bp = ax.boxplot([m, f], labels=["M", "F"], patch_artist=True, widths=0.6)
        for patch, color in zip(bp["boxes"], [C_PRIMARY, C_MINT]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        if len(m) >= 3 and len(f) >= 3:
            _, p = stats.mannwhitneyu(m, f, alternative="two-sided")
            ax.set_title(f"{band}\np={p:.3g}", fontsize=8.5)
        else:
            ax.set_title(band)
        set_axes_style(ax)
    axes[0].set_ylabel("MSS")
    fig.suptitle(f"Figure 4. MSS by sex — {seq_label}")
    fig.tight_layout()
    out = PAPER_FIG_DIR / f"figure04_mss_by_sex_{seq_label}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"figure04 → {out}")


# ── Figure 5: MDC by band ──────────────────────────────────────────────
def fig05_mdc(seq_label: str) -> None:
    p = ANALYSIS_DIR / f"mdc_per_band_{seq_label}.csv"
    if not p.exists():
        logger.warning(f"mdc_per_band_{seq_label}.csv not found, skip figure05")
        return
    df = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    x = np.arange(len(df))
    cv = df["cv"].astype(float).values
    lo = df["cv_ci_low"].astype(float).values if "cv_ci_low" in df.columns else np.full_like(cv, np.nan)
    hi = df["cv_ci_high"].astype(float).values if "cv_ci_high" in df.columns else np.full_like(cv, np.nan)
    # 兜底：若 CI 为 nan，用 (cv - sd/median, cv + sd/median)
    if np.isnan(lo).any() or np.isnan(hi).any():
        fallback_lo = np.abs(cv - df["sd"].astype(float).values / df["median"].astype(float).values)
        fallback_hi = cv + df["sd"].astype(float).values / df["median"].astype(float).values
        lo = np.where(np.isnan(lo), fallback_lo, lo)
        hi = np.where(np.isnan(hi), fallback_hi, hi)
    err_lo = np.clip(cv - lo, 0, None)  # 下半误差
    err_hi = np.clip(hi - cv, 0, None)  # 上半误差
    # df["band"] 可能是字符串（如 'delta'）也可能是整数（0..4）；统一转字符串
    band_labels = [str(b) for b in df["band"]]
    # 兼容：如果 band 列存的是数字，转成 BAND_ORDER 名称
    try:
        band_labels = [BAND_ORDER[int(b)] if str(b).isdigit() else str(b) for b in df["band"]]
    except (ValueError, IndexError):
        pass
    ax.bar(x, cv, color=[band_color(b) for b in band_labels],
           yerr=[err_lo, err_hi], alpha=0.85, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(band_labels)
    ax.set_xlabel("Band")
    ax.set_ylabel("CV(MSS) [95% CI]")
    ax.set_title(f"Figure 5. MDC (CV) by band — {seq_label}")
    set_axes_style(ax)
    fig.tight_layout()
    out = PAPER_FIG_DIR / f"figure05_mdc_by_band_{seq_label}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"figure05 → {out}")


# ── Figure 8: MDC violin (sex × age group) ────────────────────────────
def fig08_mdc_violin(seq_label: str) -> None:
    mss, sids, ages, sexes = _load_mss(seq_label)
    sex_arr = np.asarray([str(s) for s in sexes])
    age_arr = ages.copy()
    age_groups = []
    for a in age_arr:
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

    fig, axes = plt.subplots(1, 5, figsize=(14, 3.2), sharey=False)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.82, bottom=0.14, wspace=0.30)
    for b, band in enumerate(BAND_ORDER):
        ax = axes[b]
        col = mss[:, b]
        data_to_plot = []
        for g in AGE_GROUPS:
            for s in ("M", "F"):
                vals = col[(age_groups == g) & (sex_arr == s)]
                vals = vals[~np.isnan(vals)]
                data_to_plot.append(vals)
        positions = np.arange(len(AGE_GROUPS) * 2, dtype=float)
        bp = ax.boxplot(data_to_plot, positions=positions, patch_artist=True,
                        widths=0.62, showfliers=True)
        for i, patch in enumerate(bp["boxes"]):
            patch.set_facecolor(C_PRIMARY if i % 2 == 0 else C_MINT)
            patch.set_alpha(0.6)
        ax.set_xticks(np.arange(len(AGE_GROUPS)) * 2 + 0.5)
        ax.set_xticklabels(list(AGE_GROUPS.keys()))
        ax.set_title(band)
        set_axes_style(ax)
    axes[0].set_ylabel("MSS")
    handles = [
        plt.Line2D([0], [0], marker="s", linestyle="none", markersize=7,
                   markerfacecolor=C_PRIMARY, markeredgecolor=C_TEXT,
                   markeredgewidth=0.5, label="Male (M)"),
        plt.Line2D([0], [0], marker="s", linestyle="none", markersize=7,
                   markerfacecolor=C_MINT, markeredgecolor=C_TEXT,
                   markeredgewidth=0.5, label="Female (F)"),
    ]
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=9,
               bbox_to_anchor=(0.994, 1.012), borderaxespad=0.0)
    fig.suptitle(f"Figure 8. MSS by age-group × sex — {seq_label}", y=0.98)
    out = PAPER_FIG_DIR / f"figure08_mdc_violin_{seq_label}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"figure08 → {out}")


# ── main ─────────────────────────────────────────────────────────────────
def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--releases", default=None, help="（兼容参数，绘图脚本读 npz 即可）")
    ap.parse_args()
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for seq in ("seq6", "seq8"):
        logger.info(f"========== {seq} ==========")
        try:
            fig01_distribution(seq)
            fig02_gam(seq)
            fig03_per_band(seq)
            fig04_sex_diff(seq)
            fig05_mdc(seq)
            fig08_mdc_violin(seq)
        except FileNotFoundError as exc:
            logger.warning(f"{seq} 跳过（缺文件）: {exc}")
    print("Done. All figures in:", PAPER_FIG_DIR)


if __name__ == "__main__":
    main()