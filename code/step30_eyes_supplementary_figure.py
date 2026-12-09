"""step30_eyes_supplementary_figure.py — 睁闭眼敏感性补充图（审稿意见 N4-b）。

生成 results/revision0922/eyes_stratified_mss_seq{6,8}_R{1..9}.csv 合并后的
三面板补充图：

    (A) 分层 MSS 分布：每频带 open vs closed 的箱线/散点（两队列并排）
    (B) 个体内相对差异 2|o-c|/(o+c)（每频带中位数 + 四分位）
    (C) 条件间相关散点：primary(pooled) vs eyes-closed、vs eyes-open

数据源：results/revision0922/eyes_stratified_mss_seq{6,8}_R{1..9}.csv
        （R1–R9 按 subject_id 合并去重 = seq6 380 人 / seq8 532 人，全量纳入）
        results/analysis_v2/mss_per_subject_seq{6,8}.csv（primary 分析 MSS）

输出：paper/figures/fig12_eye_state_sensitivity.png

用法：
    python step30_eyes_supplementary_figure.py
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
from plot_style import (EYE_COLORS, COHORT_COLORS,  # noqa: E402
                        C_DATA)

# nature-figure QA：面板对齐 gate（技能可用时接入，缺失则降级不阻断）
_SKILL_SCRIPTS = (Path.home() / ".trae-cn" / "skills"
                  / "nature-figure" / "scripts")
if _SKILL_SCRIPTS.is_dir() and str(_SKILL_SCRIPTS) not in sys.path:
    sys.path.append(str(_SKILL_SCRIPTS))
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except Exception:  # noqa: BLE001
    require_matplotlib_panel_alignment = None

ROOT = Path(__file__).resolve().parent.parent
REV_DIR = ROOT / "results" / "revision0922"
ANALYSIS_DIR = Path(os.environ.get(
    "HBN_ANALYSIS_DIR", str(ROOT / "results" / "analysis_v2")))
PAPER_FIG_DIR = Path(os.environ.get(
    "HBN_PAPER_FIG_DIR", str(ROOT / "paper" / "figures")))

BANDS = list(BAND_ORDER)
BAND_LABELS = {b: b.capitalize() for b in BANDS}
C_OPEN, C_CLOSED = EYE_COLORS["open"], EYE_COLORS["closed"]   # 绿系=眼状态专属
SEQ_LABEL = {"seq6": "6-target (seq6, n = 380)",
             "seq8": "8-target (seq8, n = 532)"}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42,
})


def load_eyes(seq):
    """合并 R1–R9 并按 subject_id 去重（全量纳入，无排除）。"""
    frames = []
    for r in range(1, 10):
        p = REV_DIR / f"eyes_stratified_mss_{seq}_R{r}.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    d = pd.concat(frames, ignore_index=True)
    d = d.drop_duplicates(subset=["subject_id"]).reset_index(drop=True)
    return d


def main():
    eyes = {s: load_eyes(s) for s in ["seq6", "seq8"]}
    primary = {s: pd.read_csv(ANALYSIS_DIR / f"mss_per_subject_{s}.csv")
               for s in ["seq6", "seq8"]}

    fig = plt.figure(figsize=(7.09, 7.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 1.0, 1.15], hspace=0.46,
                          wspace=0.26)

    # ── Panel A：分层 MSS 分布（open vs closed） ────────────────────────
    axA = fig.add_subplot(gs[0, :])
    xpos = np.arange(len(BANDS), dtype=float)
    w = 0.185          # 单个箱体宽
    gap_in = 0.022     # 同队列内两条件间距
    gap_grp = 0.075   # 两队列间距
    seqs = ["seq6", "seq8"]
    # 每频带 4 个箱体：seq6-open, seq6-closed | seq8-open, seq8-closed
    offsets = {}
    base = -(w + gap_in) / 2 - gap_grp / 2
    for si, seq in enumerate(seqs):
        offsets[(seq, "open")] = base + si * (2 * w + gap_in + gap_grp)
        offsets[(seq, "closed")] = offsets[(seq, "open")] + w + gap_in

    med_marks = []
    for si, seq in enumerate(seqs):
        d = eyes[seq]
        for b, band in enumerate(BANDS):
            for cond, color in [("open", C_OPEN), ("closed", C_CLOSED)]:
                v = d[f"mss_{cond}_{band}"].to_numpy(dtype=float)
                v = v[~np.isnan(v)]
                if len(v) == 0:
                    continue
                pos = xpos[b] + offsets[(seq, cond)]
                bp = axA.boxplot([v], positions=[pos], widths=w,
                                 patch_artist=True, showfliers=False,
                                 medianprops=dict(color="#333333", lw=1.3))
                for patch in bp["boxes"]:
                    patch.set_facecolor(color)
                    patch.set_alpha(0.55)
                    patch.set_edgecolor(color)
                for key in ("whiskers", "caps"):
                    for artist in bp[key]:
                        artist.set_color(color)
                med_marks.append((pos, float(np.median(v))))
    axA.set_xticks(xpos)
    axA.set_xticklabels([BAND_LABELS[b] for b in BANDS])
    axA.set_ylabel("MSS (AIRD units)")
    axA.set_title("(A) MSS by eye state and cohort", fontsize=8.5, pad=6)
    axA.set_xlim(-0.6, len(BANDS) - 0.4)
    axA.set_ylim(top=axA.get_ylim()[1] * 1.10)
    # 中位数标签统一置于面板顶部固定高度（原随各 band 99 分位浮动，参差难读）
    y_lbl = axA.get_ylim()[1]
    for pos, med in med_marks:
        axA.text(pos, y_lbl, f"{med:.1f}", ha="center", va="top",
                 fontsize=5.5, color="#333333")
    # 队列分组标签：每 band 内左半区 seq6、右半区 seq8
    for b in range(len(BANDS)):
        for si, seq in enumerate(seqs):
            half_center = xpos[b] + offsets[(seq, "open")] + (w + gap_in) / 2
            axA.text(half_center, -0.115, seq,
                     transform=axA.get_xaxis_transform(),
                     ha="center", va="top", fontsize=6, fontweight="bold",
                     color=COHORT_COLORS[seq])
    axA.set_xlim(-0.6, len(BANDS) - 0.4)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=C_OPEN, alpha=0.55,
                             edgecolor=C_OPEN),
               plt.Rectangle((0, 0), 1, 1, facecolor=C_CLOSED, alpha=0.55,
                             edgecolor=C_CLOSED)]
    axA.legend(handles, ["eyes open", "eyes closed"], ncol=2,
               loc="upper right", frameon=False, fontsize=7)

    # ── Panel B：个体内相对差异 ──────────────────────────────────────────
    axB = fig.add_subplot(gs[1, :])
    bw = 0.26
    for si, seq in enumerate(seqs):
        d = eyes[seq]
        meds = []
        for b, band in enumerate(BANDS):
            o = d[f"mss_open_{band}"].to_numpy(dtype=float)
            c = d[f"mss_closed_{band}"].to_numpy(dtype=float)
            ok = ~(np.isnan(o) | np.isnan(c))
            o, c = o[ok], c[ok]
            rel = 2.0 * np.abs(o - c) / (o + c) * 100.0
            meds.append(np.nanmedian(rel) if len(rel) else np.nan)
        meds = np.asarray(meds)
        off = (si - 0.5) * (bw + 0.03)
        bars = axB.bar(xpos + off, meds, width=bw,
                       color=COHORT_COLORS[seq],
                       alpha=0.85, edgecolor="none")
        for rect, m in zip(bars, meds):
            axB.text(rect.get_x() + rect.get_width() / 2, m + 0.22,
                     f"{m:.1f}%", ha="center", va="bottom", fontsize=6.8)
    axB.set_xticks(xpos)
    axB.set_xticklabels([BAND_LABELS[b] for b in BANDS])
    axB.set_ylabel("Within-participant\nrelative difference (%)")
    axB.set_title("(B) Within-participant relative open$-$closed difference",
                  fontsize=8.5)
    axB.set_ylim(0, max(16, axB.get_ylim()[1]))
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=COHORT_COLORS["seq6"],
                             alpha=0.85),
               plt.Rectangle((0, 0), 1, 1, facecolor=COHORT_COLORS["seq8"],
                             alpha=0.85)]
    axB.legend(handles, [SEQ_LABEL["seq6"], SEQ_LABEL["seq8"]], ncol=1,
               loc="upper left", frameon=False)  # 单列+左上：双列宽度会压 Alpha 13.4% 标签

    # ── Panel C/D：条件间相关散点 ────────────────────────────────────────
    axC1 = fig.add_subplot(gs[2, 0])
    axC2 = fig.add_subplot(gs[2, 1])
    from scipy.stats import spearmanr

    for seq, ax, letter in [("seq8", axC1, "C"), ("seq6", axC2, "D")]:
        d = eyes[seq]
        prim = primary[seq]
        m = prim.merge(d, on="subject_id", how="inner")
        for b, band in enumerate(BANDS):
            x = m[f"mss_pooled_{band}"].to_numpy(dtype=float)
            y = m[f"mss_closed_{band}"].to_numpy(dtype=float)
            ok = ~(np.isnan(x) | np.isnan(y))
            x, y = x[ok], y[ok]
            if len(x) < 5:
                continue
            rho, p = spearmanr(x, y)
            ax.scatter(x, y, s=5, alpha=0.35, color=C_DATA,
                       linewidths=0)
            lim = [min(x.min(), y.min()), max(x.max(), y.max())]
            ax.plot(lim, lim, color="#999999", lw=0.8, ls="--", zorder=0)
            ax.text(0.04, 0.95 - 0.075 * b,
                    f"{BAND_LABELS[band]}: $\\rho$={rho:.2f}",
                    transform=ax.transAxes, fontsize=6.0, va="top")
        ax.set_xlabel("Primary (pooled) MSS")
        ax.set_ylabel("Eyes-closed MSS")
        ax.set_title(f"({letter}) {SEQ_LABEL[seq]}: primary vs eyes-closed",
                     fontsize=8)

    out = PAPER_FIG_DIR / "fig12_eye_state_sensitivity.png"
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


if __name__ == "__main__":
    main()
