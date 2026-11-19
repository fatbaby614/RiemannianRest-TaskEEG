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

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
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
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    rng = np.random.default_rng(20260923)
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
        # 个体点（子采样 160 个以防过密）
        idx = rng.choice(len(v), size=min(160, len(v)), replace=False)
        jit = rng.uniform(-0.16, 0.16, len(idx))
        ax.scatter(xc + jit, v[idx], s=3, color="#333333", alpha=0.18,
                   lw=0, rasterized=True, zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(range(1, 6)); ax.set_xticklabels(BAND_LABELS)
    ax.set_xlim(0.4, 5.6)
    ax.set_ylabel("MSS (log scale)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.LogFormatterMathtext())
    ax.set_title("State-shift magnitude (MSS) by frequency band — seq8, n = 532", loc="left")
    fig.tight_layout()
    save(fig, "fig03_mss_band_distribution_seq8.png")


def gaussian_kde_safe(x):
    from scipy.stats import gaussian_kde
    return gaussian_kde(x, bw_method=0.25)


# ════════════════ PART 2: fig10 — MDC 三面板，seq6/seq8 上下两排（A–F）══════════
def fig08():
    mdc = pd.read_csv(REV_DIR / "mdc_cosine_revised.csv")
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.4))
    letters = ("A", "B", "C", "D", "E", "F")
    n_an = {}
    for r, seq_label in enumerate(["seq6", "seq8"]):
        sub = mdc[mdc["seq"] == seq_label]
        al = sub[(sub["stratum"] == "all") & (sub["level"] == "all")] \
            .set_index("band").loc[BANDS]
        n_an[seq_label] = int(al["n"].iloc[0])

        # —— A/D: MDC by band + 95% CI + sign-flip null 带 ——
        ax = axes[r, 0]
        x = np.arange(5)
        m = al["mdc"].to_numpy(float)
        lo, hi = al["ci_lo"].to_numpy(float), al["ci_hi"].to_numpy(float)
        nm, ns = al["null_mean"].to_numpy(float), al["null_sd"].to_numpy(float)
        for i in range(5):
            col = C_SIG if BANDS[i] == "alpha" else C_BAR
            ax.bar(x[i], m[i], width=0.62, color=col, alpha=0.85, zorder=2)
            ax.errorbar(x[i], m[i], yerr=[[m[i] - lo[i]], [hi[i] - m[i]]],
                        fmt="none", ecolor="k", elinewidth=1.0, capsize=3,
                        zorder=4)
        for i in range(5):                          # 零模型 95% 带（逐 band 宽度不同）
            ax.bar(x[i], 2 * 1.96 * ns[i], bottom=nm[i] - 1.96 * ns[i],
                   width=0.62, color="0.55", alpha=0.35, zorder=1)
        for i, b in enumerate(BANDS):               # p 值标注
            p = float(al.loc[b, "p_perm"])
            txt = f"p={p:.3f}" if p >= 0.001 else "p$\\leq$.0002"
            ax.text(x[i], hi[i] + 0.0035, txt, ha="center", fontsize=6.6,
                    color=C_SIG if b == "alpha" else "0.35")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(BAND_LABELS)
        ax.set_ylabel("MDC (median cosine)")
        ax.set_title(f"({letters[r * 3]}) MDC by band — {seq_label}\n"
                     "bars: MDC, whiskers: bootstrap 95% CI", loc="left")
        # 动态 ylim：为 p 值标注留出顶部空间
        vtop = max(hi.max(), (nm + 1.96 * ns).max())
        vbot = min(lo.min(), (nm - 1.96 * ns).min(), 0.0)
        ax.set_ylim(vbot * 1.35 - 0.003, vtop * 1.35 + 0.006)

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
            col = C_SIG if band == "alpha" else C_BAR
            ax.bar(xs, vals, width=w * 0.92, color=col, alpha=0.85,
                   label=band.capitalize() if seq_label == "seq6" else None)
            vmax = max(vmax, max(vals))
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(np.arange(na)); ax.set_xticklabels(order)
        ax.set_xlabel("Age group (yr)")
        ax.set_ylabel("MDC (median cosine)")
        ttl = f"({letters[r * 3 + 1]}) MDC by age group × band — {seq_label}\n" + (
            "5–8 yr cell only (n = 372/380)" if seq_label == "seq6"
            else "seq8 spans 5–21 yr")
        ax.set_title(ttl, loc="left")
        if seq_label == "seq6":
            ax.legend(ncol=2, frameon=False, loc="upper right")
            ax.set_ylim(0, vmax * 1.55)   # 图例留白，避免压盖柱体
        else:
            ax.set_ylim(0, vmax * 1.18)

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
        ax.set_xticks(np.arange(5)); ax.set_xticklabels(BAND_LABELS)
        ax.set_ylabel("MDC (median cosine)")
        ax.set_title(f"({letters[r * 3 + 2]}) MDC by sex × band — {seq_label} "
                     "(descriptive)", loc="left")
        ax.legend(frameon=False, loc="upper right")
        ax.set_ylim(0, vmax * 1.35)       # 图例留白

    fig.suptitle(
        f"MDC directional consistency — top row: seq6 (n = {n_an['seq6']} "
        f"analyzed), bottom row: seq8 (n = {n_an['seq8']} analyzed)",
        y=1.02, fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig10_mdc_direction.png")


# ════════════════ PART 3: figure09 — 性别×年龄（seq8，三面板）════════════════
def fig09():
    sr = pd.read_csv(REV_DIR / "sex_robustness.csv")
    s8 = sr[sr["cohort"] == "seq8"].set_index("band").loc[BANDS]
    df = pd.read_csv(ANALYSIS_DIR / "mss_per_subject_seq8.csv")
    df["age_group"] = pd.cut(df["age"], [4.9, 8.99, 12.99, 16.99, 21.5],
                             labels=["5-8", "9-12", "13-16", "17-21"])
    order = ["5-8", "9-12", "13-16", "17-21"]
    med = df.groupby(["age_group", "sex"], observed=True)["mss_alpha"] \
            .median().unstack()
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.9))

    # —— A: median MSS(alpha) by sex × age group ——
    ax = axes[0]
    x = np.arange(4); w = 0.36
    ax.bar(x - w / 2, med["M"].reindex(order), width=w * 0.92,
           color=C_M, label="Male")
    ax.bar(x + w / 2, med["F"].reindex(order), width=w * 0.92,
           color=C_F, label="Female")
    ax.set_xticks(x); ax.set_xticklabels(order)
    ax.set_xlabel("Age group (yr)")
    ax.set_ylabel("Median MSS ($\\alpha$)")
    ax.set_title("(A) MSS($\\alpha$) by sex × age group", loc="left")
    ax.legend(frameon=False, loc="upper left")
    ax.set_ylim(0, max(med["M"].max(), med["F"].max()) * 1.45)  # 图例留白

    # —— B: M − F median difference + bootstrap 95% CI，p_fdr<.05 填充 ——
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
                    fmt="none", ecolor="k", elinewidth=1.0, capsize=3, zorder=4)
        ax.text(i, hi[i] + 0.004, f"{d[i]:.3g}", ha="center", fontsize=6.6)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xb); ax.set_xticklabels(BAND_LABELS)
    ax.set_ylabel("Median difference (M $-$ F)")
    ns = sum(pf < 0.05)
    ax.set_title(f"(B) M $-$ F median MSS difference\nwhiskers: bootstrap 95% CI; "
                 f"red: $p_{{\\mathrm{{FDR}}}}$<0.05 ({ns}/5)", loc="left")
    ax.set_ylim(-0.012, max(hi.max(), d.max()) * 1.18)

    # —— C: median MSS(alpha) by age group（M/F 折线）——
    ax = axes[2]
    for sex, col in [("M", C_M), ("F", C_F)]:
        ax.plot(x, med[sex].reindex(order), "o-", color=col, lw=1.4, ms=5,
                label="Male" if sex == "M" else "Female")
    ax.set_xticks(x); ax.set_xticklabels(order)
    ax.set_xlabel("Age group (yr)")
    ax.set_ylabel("Median MSS ($\\alpha$)")
    ax.set_title("(C) MSS($\\alpha$) by age group", loc="left")
    ax.legend(frameon=False)

    fig.suptitle("Sex differences in MSS — seq8 (n = 532)", y=1.02, fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig08_sex_age_mss_seq8.png")


# ════════════════ PART 4: figureS2 — seq8 区域性别差异（α 波段，14 ROI）════════════════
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
    df = df[df["band"] == "alpha"].copy()
    assert len(df) == 14, f"expect 14 ROIs, got {len(df)}"
    df = df.sort_values("r", ascending=True)          # 最大在顶部（水平条形）
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    cols = [C_SIG if p < 0.05 else C_BAR for p in df["p_fdr"]]
    ax.barh(y, df["r"], color=cols, alpha=0.9, height=0.62)
    for yi, (r, p) in enumerate(zip(df["r"], df["p_fdr"])):
        ptxt = f"p={p:.3g}" if p >= 0.001 else "p<.001"
        # 条端为负时标签会落到 y 轴标签区（xlim 从 0 起），夹回轴内
        ax.text(max(r, 0.0) + 0.004, yi, ptxt, va="center", fontsize=6.6,
                color="0.3")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([ROI_LABEL.get(rr, rr) for rr in df["roi"]])
    ax.set_xlabel("Rank-biserial effect size $r$ (M $-$ F), MSS($\\alpha$)")
    ax.set_xlim(0, df["r"].max() * 1.22)
    ax.set_title("Regional sex differences in MSS ($\\alpha$ band) — seq8 "
                 "($n_M$ = 365, $n_F$ = 167); red: $p_{\\mathrm{FDR}}$ < 0.05 "
                 "(14-region family)", loc="left")
    fig.tight_layout()
    save(fig, "fig09_regional_mss_sex_seq8.png")


if __name__ == "__main__":
    fig02()
    fig08()          # seq6/seq8 合并为 fig10（2×3，A–F）
    fig09()
    figS2()
    print("ALL DONE")
