# -*- coding: utf-8 -*-
"""step20_fig_sample_flow.py — 意见8：样本筛选流程（CONSORT 风格）图件

输入（results/revision0922/）：
  sample_funnel.csv、sample_excl_vs_incl_stats.csv（本脚本内以数字常量呈现，
  与上述 CSV 一致；数值来源 step20_sample_flow.py）
输出：
  paper/figures/figure00_sample_flow.png（300 dpi）

布局：seq6 / seq8 双泳道；主流程竖直（available → files verified →
rest+task features → final analysis sample），预处理/特征提取排除以旁支
红框表示；每泳道下方附"排除者 vs 纳入者"比较框。
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot_style as ps  # noqa: E402

OUT = HERE.parent / "paper" / "figures" / "figure00_sample_flow.png"
ps.apply_global_style(fontsize=8.5)
plt.rcParams["axes.grid"] = False


def box(ax, x, y, w, h, text, fc, ec, fs=8.0, bold=False):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle="round,pad=0.02,rounding_size=0.06",
                       linewidth=1.0, facecolor=fc, edgecolor=ec)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=ps.C_TEXT,
            fontweight="bold" if bold else "normal", linespacing=1.4)


def varrow(ax, x, y1, y2):
    ax.add_patch(FancyArrowPatch((x, y1), (x, y2), arrowstyle="-|>",
                                 mutation_scale=11, linewidth=1.2,
                                 color=ps.C_TEXT))


def harrow(ax, x1, x2, y, color=None):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>",
                                 mutation_scale=11, linewidth=1.2,
                                 color=color or ps.C_TEXT))


def draw_lane(ax, x0, mw, sw, d):
    """一条泳道：主列宽 mw，旁支列宽 sw（左边距 x0）。"""
    cx = x0 + mw / 2                # 主列中心
    sx = x0 + mw + 0.18             # 旁支列左边
    blue, blue_edge = "#EAF1F8", ps.C_SECONDARY

    ax.text(x0 + (mw + sw + 0.18) / 2, 12.55, d["title"],
            ha="center", va="center", fontsize=9.5, fontweight="bold",
            color=ps.C_PRIMARY)

    # L1 available
    box(ax, x0, 11.35, mw, 1.0,
        f"EEG data available\n(HBN R1–R9, participants.tsv)\nn = {d['avail']:,}",
        blue, blue_edge)
    varrow(ax, cx, 11.35, 10.75)
    # L2 files verified
    box(ax, x0, 9.75, mw, 1.0,
        f"Files verified (.set + events.tsv)\nn = {d['files']:,}\n(no additional loss)",
        blue, blue_edge)
    varrow(ax, cx, 9.75, 8.15)
    ax.text(cx + 0.08, 8.95, f"−{d['excl']:,}", ha="left", va="center",
            fontsize=7.6, color=ps.C_SIGNIF)
    # side: excluded box, horizontal branch at y=8.95
    harrow(ax, cx + mw / 2, sx, 8.95)
    box(ax, sx, 8.2, sw, 1.5,
        f"Excluded\nn = {d['excl']:,} ({d['excl'] / d['avail']:.1%})\n"
        "preprocessing /\nfeature QC",
        "#FBEAEA", ps.C_SIGNIF, fs=7.2)
    # L3 features
    box(ax, x0, 7.15, mw, 1.0,
        f"Rest + task features extracted\n(paired recordings available)\nn = {d['feat']:,}",
        blue, blue_edge)
    varrow(ax, cx, 7.15, 6.55)
    # L4 final
    box(ax, x0, 5.1, mw, 1.45,
        f"Final analysis sample\nn = {d['final']:,}  ({d['mf']})\n{d['age']}",
        ps.C_MINT_LIGHT, ps.C_MINT, bold=True, fs=7.8)
    # comparison box (spans lane)
    box(ax, x0, 3.1, mw + sw + 0.18, 1.7,
        "Excluded vs included participants:\n" + d["cmp"],
        "#F5F5F0", ps.C_NS, fs=7.7)


def main() -> None:
    lanes = [
        {"x0": 0.25, "title": "6-target sequence learning (seq6)",
         "avail": 690, "files": 690, "excl": 310, "feat": 380, "final": 380,
         "mf": "248 M / 132 F", "age": "median age 7.4 y (5.0–12.9)",
         "cmp": ("Age: Mann–Whitney p = .83, n.s.\n"
                 "Sex: Fisher p = .69, n.s.\n"
                 "No differential attrition by age or sex.")},
        {"x0": 5.15, "title": "8-target sequence learning (seq8)",
         "avail": 1198, "files": 1198, "excl": 666, "feat": 532, "final": 532,
         "mf": "365 M / 167 F", "age": "median age 11.3 y (8.2–20.3)",
         "cmp": ("Age: Mann–Whitney p < .001; excluded older\n"
                 "(median 12.1 vs 11.3 y; CL = 0.58)\n"
                 "Sex: Fisher p = .058, n.s. (FDR q = .12)")},
    ]
    fig, ax = plt.subplots(figsize=(7.6, 7.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(1.6, 13.0)
    ax.axis("off")

    mw, sw = 3.05, 1.45
    for d in lanes:
        draw_lane(ax, d["x0"], mw, sw, d)

    ax.text(0.25, 2.75,
            "Exclusion criteria at preprocessing/feature extraction (identical rules applied to "
            "all candidates):\n"
            "excessive bad-channel fraction; ICA/EOG variance loss > 40%; insufficient valid "
            "epochs after artifact cleaning;\nmissing rest or task recording. "
            "Final analysis sample equals the feature-complete sample (no analysis-stage drops).",
            ha="left", va="top", fontsize=7.2, color=ps.C_TEXT_LIGHT, linespacing=1.5)
    ax.text(0.25, 1.75,
            "Counts recomputed from current participants.tsv (R1–R9). An earlier pipeline "
            "preflight listed 1,200 seq8 candidates; the current table gives 1,198 (R3 −1, R5 −1).",
            ha="left", va="top", fontsize=7.2, color=ps.C_TEXT_LIGHT)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300)
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
