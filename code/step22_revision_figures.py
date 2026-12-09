# -*- coding: utf-8 -*-
"""重绘修订意见14相关图件（图2/图8/图9/图S2），与已修订题注严格对齐。
数据源：
  figure02 <- results/analysis/mss_per_subject_seq8.csv          (log 值轴 violin)
  figure08 <- results/revision0922/mdc_cosine_revised.csv        (新 MDC + bootstrap CI + sign-flip 零模型)
  figure09 <- results/revision0922/sex_robustness.csv            (M-F median diff + bootstrap CI + p_fdr)
             results/analysis/mss_per_subject_seq8.csv           (A/C 面板 median MSS)
  figureS2 <- results/revision0922/regional_mss_sex_seq8.csv     (14 ROI rank-biserial r, alpha)
"""
import matplotlib
import os
import sys
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import SEX_COLORS, C_DATA, C_SIGNIF  # noqa: E402  语义配色单一真源

# nature-figure QA：面板对齐 gate（技能可用时接入，缺失则降级不阻断）
_SKILL_SCRIPTS = (Path.home() / ".trae-cn" / "skills"
                  / "nature-figure" / "scripts")
if _SKILL_SCRIPTS.is_dir() and str(_SKILL_SCRIPTS) not in sys.path:
    sys.path.append(str(_SKILL_SCRIPTS))
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except Exception:  # noqa: BLE001
    require_matplotlib_panel_alignment = None

PAPER_FIG_DIR = Path(r"d:\TanHuangWork\HBN2\paper\figures")
REV_DIR = Path(os.environ.get(
    "HBN_REVISION_DIR", r"d:\TanHuangWork\HBN2\results\revision_v2"))
ANALYSIS_DIR = Path(os.environ.get(
    "HBN_ANALYSIS_DIR", r"d:\TanHuangWork\HBN2\results\analysis_v2"))
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
BAND_LABELS = [b.capitalize() for b in BANDS]
C_M, C_F = SEX_COLORS["M"], SEX_COLORS["F"]
C_BAR = C_DATA
C_SIG = C_SIGNIF
# 5-band 分组柱色板（无红，避免与全文「红=显著」语义冲突）
BAND_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#8172B3", "#937860"]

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


# ════════════════ PART 1: figure02 — MSS 分布，log 值轴 ════════════════
def fig02():
    df = pd.read_csv(ANALYSIS_DIR / "mss_per_subject_seq8.csv")
    fig, ax = plt.subplots(figsize=(7.09, 3.3))
    for i, band in enumerate(BANDS):
        v = df[f"mss_{band}"].to_numpy(float)
        lv = np.log10(v)                       # log10 空间做 KDE，保证 log 轴上形状不失真
        kde_x = np.linspace(lv.min() - 0.15, lv.max() + 0.15, 240)
        dens = gaussian_kde_safe(lv)(kde_x)
        dens = dens / dens.max() * 0.34
        xc = i + 1
        ax.fill_betweenx(10 ** kde_x, xc - dens, xc + dens,
                         color=C_BAR, alpha=0.28, lw=0)
        ax.plot(xc - dens, 10 ** kde_x, color=C_BAR, lw=0.8, alpha=0.85)
        ax.plot(xc + dens, 10 ** kde_x, color=C_BAR, lw=0.8, alpha=0.85)
        # 箱线（原始值，log 轴自适应）
        bp = ax.boxplot(v, positions=[xc], widths=0.16, vert=True,
                        showfliers=False, patch_artist=True,
                        medianprops=dict(color="k", lw=1.2),
                        whiskerprops=dict(lw=0.9), capprops=dict(lw=0.9))
        for box in bp["boxes"]:
            box.set(facecolor="white", edgecolor="k", lw=0.9, alpha=0.9)
    ax.set_yscale("log")
    ax.set_xticks(range(1, 6)); ax.set_xticklabels(BAND_LABELS)
    ax.set_xlim(0.4, 5.6)
    ax.set_ylabel("MSS (log scale)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.LogFormatterMathtext())
    fig.tight_layout()
    save(fig, "fig03_mss_band_distribution_seq8.png")


def gaussian_kde_safe(x):
    from scipy.stats import gaussian_kde
    return gaussian_kde(x, bw_method=0.25)


# ════════════════ PART 2: fig10 — MDC 三面板，seq6/seq8 上下两排（A–F）══════════
def fig08():
    mdc = pd.read_csv(REV_DIR / "mdc_cosine_revised.csv")
    fig, axes = plt.subplots(2, 3, figsize=(7.09, 5.6))
    letters = ("A", "B", "C", "D", "E", "F")
    for r, seq_label in enumerate(["seq6", "seq8"]):
        sub = mdc[mdc["seq"] == seq_label]
        al = sub[(sub["stratum"] == "all") & (sub["level"] == "all")] \
            .set_index("band").loc[BANDS]

        # —— A/D: MDC by band + 95% CI + sign-flip null 带 ——
        ax = axes[r, 0]
        x = np.arange(5)
        m = al["mdc"].to_numpy(float)
        lo, hi = al["ci_lo"].to_numpy(float), al["ci_hi"].to_numpy(float)
        nm, ns = al["null_mean"].to_numpy(float), al["null_sd"].to_numpy(float)
        for i in range(5):
            ax.bar(x[i], m[i], width=0.62, color=C_BAR, alpha=0.85, zorder=2)
            ax.errorbar(x[i], m[i], yerr=[[m[i] - lo[i]], [hi[i] - m[i]]],
                        fmt="none", ecolor="k", elinewidth=0.9, capsize=2.5,
                        zorder=4)
        for i in range(5):                          # 零模型 95% 带（逐 band 宽度不同）
            ax.bar(x[i], 2 * 1.96 * ns[i], bottom=nm[i] - 1.96 * ns[i],
                   width=0.62, color="0.55", alpha=0.35, zorder=1)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(BAND_LABELS, fontsize=6.5,
                                             rotation=45, ha="right")
        ax.set_ylabel("MDC (median cosine)")
        ax.set_title(f"({letters[r * 3]}) MDC by band — {seq_label}",
                     loc="left", fontsize=8)
        vtop = max(hi.max(), (nm + 1.96 * ns).max())
        vbot = min(lo.min(), (nm - 1.96 * ns).min(), 0.0)
        ax.set_ylim(vbot * 1.30 - 0.003, vtop * 1.22 + 0.004)

        # —— B/E: MDC by age group × band ——
        ax = axes[r, 1]
        ag = sub[sub["stratum"] == "age_group"].copy()
        order = sorted(ag["level"].unique(), key=lambda s: int(s.split("-")[0]))
        na = len(order)
        w = 0.8 / 5
        vmax = 0.0
        for j, band in enumerate(BANDS):
            vals = [ag[(ag["level"] == lv) & (ag["band"] == band)]["mdc"].iloc[0]
                    for lv in order]
            xs = np.arange(na) - 0.4 + w * (j + 0.5)
            ax.bar(xs, vals, width=w * 0.92, color=BAND_COLORS[j], alpha=0.9,
                   label=band.capitalize())
            vmax = max(vmax, max(vals))
        ax.axhline(0, color="k", lw=0.8)
        ag_n = {lv: int(ag[ag["level"] == lv]["n"].iloc[0]) for lv in order}
        ax.set_xticks(np.arange(na))
        ax.set_xticklabels([f"{lv}\n(n={ag_n[lv]})" for lv in order],
                           fontsize=6.5)
        ax.set_xlabel("Age group (yr)")
        ax.set_ylabel("MDC (median cosine)")
        ax.set_title(f"({letters[r * 3 + 1]}) MDC by age group × band — {seq_label}",
                     loc="left", fontsize=8)
        ax.legend(ncol=3, frameon=False, loc="upper left", fontsize=5.8,
                  handlelength=1.0, columnspacing=0.8, handletextpad=0.4)
        ax.set_ylim(0, vmax * 1.42)

        # —— C/F: MDC by sex × band（描述性）——
        ax = axes[r, 2]
        sx = sub[sub["stratum"] == "sex"]
        w = 0.36
        vmax = 0.0
        for k, (lvl, col, lab) in enumerate(
                [("M", C_M, "Male"), ("F", C_F, "Female")]):
            vals = [sx[(sx["level"] == lvl) & (sx["band"] == b)]["mdc"].iloc[0]
                    for b in BANDS]
            ax.bar(np.arange(5) + (k - 0.5) * w, vals, width=w * 0.92,
                   color=col, alpha=0.9, label=lab)
            vmax = max(vmax, max(vals))
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(np.arange(5))
        ax.set_xticklabels(BAND_LABELS, fontsize=6.5, rotation=45, ha="right")
        ax.set_ylabel("MDC (median cosine)")
        ax.set_title(f"({letters[r * 3 + 2]}) MDC by sex × band — {seq_label}",
                     loc="left", fontsize=8)
        ax.legend(frameon=False, loc="upper right", fontsize=6.5)
        ax.set_ylim(0, vmax * 1.40)

    fig.tight_layout()
    save(fig, "fig10_mdc_direction.png")


# ════════════════ PART 3: figure09 — 性别×年龄（seq8，三面板）════════════════
def fig09():
    sr = pd.read_csv(REV_DIR / "sex_robustness.csv")
    s8 = sr[sr["cohort"] == "seq8"].set_index("band").loc[BANDS]
    ag = pd.read_csv(ANALYSIS_DIR / "sex_diff_by_agegroup_seq8.csv")
    ag = ag[ag["band"] == "alpha"].set_index("age_group") \
        .reindex(["5-8", "9-12", "13-16", "17-21"])
    df = pd.read_csv(ANALYSIS_DIR / "mss_per_subject_seq8.csv")
    df["age_group"] = pd.cut(df["age"], [4.9, 8.99, 12.99, 16.99, 21.5],
                             labels=["5-8", "9-12", "13-16", "17-21"])
    order = ["5-8", "9-12", "13-16", "17-21"]
    med = df.groupby(["age_group", "sex"], observed=True)["mss_alpha"] \
            .median().unstack()
    fig, axes = plt.subplots(1, 3, figsize=(7.09, 3.1))

    # —— A: MSS(alpha) by sex × age group（折线 + 每格 n）——
    ax = axes[0]
    x = np.arange(4)
    for sex, col in [("M", C_M), ("F", C_F)]:
        ax.plot(x, med[sex].reindex(order), "o-", color=col, lw=1.3, ms=4,
                label="Male" if sex == "M" else "Female")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{g}\n({int(ag.loc[g, 'n_m'])}M/{int(ag.loc[g, 'n_f'])}F)"
                        for g in order], fontsize=6.5)
    ax.set_xlabel("Age group (yr)")
    ax.set_ylabel("Median MSS ($\\alpha$)")
    ax.set_title("(A) MSS($\\alpha$) by sex × age group", loc="left", fontsize=8)
    ax.legend(frameon=False, loc="upper left", fontsize=6.5)
    ax.set_ylim(0, med.max().max() * 1.32)

    # —— B: M − F median difference + bootstrap 95% CI（全值域，含负 CI）——
    ax = axes[1]
    xb = np.arange(5)
    d = s8["median_diff"].to_numpy(float)
    lo = s8["boot_ci_lo"].to_numpy(float)
    hi = s8["boot_ci_hi"].to_numpy(float)
    pf = s8["p_fdr"].to_numpy(float)
    for i in range(5):
        filled = pf[i] < 0.05
        ax.bar(i, d[i], width=0.6,
               color=C_SIG if filled else C_BAR, alpha=0.9, zorder=2)
        ax.errorbar(i, d[i], yerr=[[d[i] - lo[i]], [hi[i] - d[i]]],
                    fmt="none", ecolor="k", elinewidth=0.9, capsize=2.5, zorder=4)
        ax.text(i, hi[i] + 0.25, f"{d[i]:.3g}", ha="center", fontsize=5.8,
                color="0.25")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xb)
    ax.set_xticklabels(BAND_LABELS, fontsize=6.5, rotation=45, ha="right")
    ax.set_ylabel("Median diff. (M $-$ F)")
    pad = (hi.max() - lo.min()) * 0.14
    ax.set_ylim(lo.min() - pad, hi.max() + pad)   # 全值域，负 CI 不裁剪
    ax.set_title("(B) M $-$ F median MSS difference\n"
                 "whiskers: bootstrap 95% CI; red: $q$<0.05",
                 loc="left", fontsize=8)

    # —— C: MSS(alpha) M − F by age cell + FDR q + 每格 n ——
    ax = axes[2]
    dd = ag["diff_median"].to_numpy(float)
    qq = ag["p_fdr"].to_numpy(float)
    for i in range(4):
        ax.bar(i, dd[i], width=0.6,
               color=C_SIG if qq[i] < 0.05 else C_BAR, alpha=0.9, zorder=2)
        ax.text(i, dd[i] + 0.32, f"$q$={qq[i]:.2g}", ha="center",
                va="bottom", fontsize=5.8, color="0.25")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(order, fontsize=7)   # 每格 n 已在 (A) 标出，避免重复
    ax.set_xlabel("Age group (yr)")
    ax.set_ylabel("Median diff. (M $-$ F)")
    ax.set_title("(C) MSS($\\alpha$) M $-$ F by age cell\nred: $q$<0.05",
                 loc="left", fontsize=8)
    padc = (dd.max() - dd.min()) * 0.22
    ax.set_ylim(dd.min() - padc, dd.max() + padc)

    fig.tight_layout()
    save(fig, "fig08_sex_age_mss_seq8.png")


# ════════════════ PART 4: figureS2 — seq8 区域性别差异（5 band × 14 ROI）══════════
ROI_LABEL = {
    "occipital": "Occipital", "parietal": "Parietal",
    "central": "Central", "frontal": "Frontal",
    "left_hemisphere": "Left hemisphere", "right_hemisphere": "Right hemisphere",
    "occipital_left": "Occipital (L)", "occipital_right": "Occipital (R)",
    "parietal_left": "Parietal (L)", "parietal_right": "Parietal (R)",
    "central_left": "Central (L)", "central_right": "Central (R)",
    "frontal_left": "Frontal (L)", "frontal_right": "Frontal (R)",
}


def figS2():
    df = pd.read_csv(REV_DIR / "regional_mss_sex_seq8.csv")
    assert (df.groupby("band").size() == 14).all(), "expect 14 ROIs per band"
    # 统一 ROI 顺序：按 α 效应量降序（跨 band 对齐，便于对比）
    roi_order = list(df[df["band"] == "alpha"]
                     .sort_values("r", ascending=False)["roi"])
    rmax = float(np.abs(df["r"]).max())
    fig, axes = plt.subplots(2, 3, figsize=(7.09, 7.0), sharex=True)
    letters = ("A", "B", "C", "D", "E")
    for k, band in enumerate(BANDS):
        ax = axes[k // 3, k % 3]
        sub = df[df["band"] == band].set_index("roi").loc[roi_order][::-1]
        y = np.arange(len(sub))
        cols = [C_SIG if q < 0.05 else C_BAR for q in sub["p_fdr"]]
        ax.barh(y, sub["r"], color=cols, alpha=0.9, height=0.62)
        for yi, (rr, q) in enumerate(zip(sub["r"], sub["p_fdr"])):
            if q < 0.05:                     # 只标注显著 ROI 的 q 值
                off = 0.02 * rmax
                ax.text(rr + off if rr >= 0 else rr - off, yi,
                        f"$q$={q:.2g}", va="center",
                        ha="left" if rr >= 0 else "right",
                        fontsize=5.8, color="0.25")
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"({letters[k]}) {band.capitalize()}", loc="left",
                     fontsize=8)
        # 负侧放宽给 q 标注留空间，正条标注在条端右侧
        ax.set_xlim(-rmax * 2.15, rmax * 1.45)
        if k // 3 == 1:
            ax.set_xlabel("Rank-biserial effect size $r$ (M $-$ F)",
                          fontsize=7.5)
    for r_ in range(2):
        axes[r_, 0].set_yticks(np.arange(len(roi_order)))
        axes[r_, 0].set_yticklabels(
            [ROI_LABEL.get(rr, rr) for rr in roi_order[::-1]], fontsize=6.5)
    # 第 6 格：图例与口径说明
    leg = axes[1, 2]
    leg.axis("off")
    leg.text(0.04, 0.78,
             "Red: $q_{\\mathrm{FDR}}$ < 0.05\n(14-ROI family per band)\n\n"
             "$n_M$ = 365, $n_F$ = 167 (seq8)\n\n"
             "ROI order in every panel:\n"
             "sorted by $\\alpha$-band effect\nsize (descending)",
             fontsize=7, va="top", color="0.15", linespacing=1.5)
    fig.tight_layout()
    save(fig, "fig09_regional_mss_sex_seq8.png")


if __name__ == "__main__":
    fig02()
    fig08()          # seq6/seq8 合并为 fig10（2×3，A–F）
    fig09()
    figS2()
    print("ALL DONE")
