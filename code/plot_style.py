# -*- coding: utf-8 -*-
r"""
plot_style.py — HBN-课题2 统一绘图风格

调色板：蓝→青→绿渐变（替代原绿→米色单调配色，更适合期刊印刷）
  C_PRIMARY   蓝（深）       — 主数据
  C_SECONDARY 青（中性）     — 对照
  C_MINT      绿（亮）       — 高亮
  C_SIGNIF    红             — 显著性标记
  C_NS        灰             — 非显著
  C_LIGHT_BG  米色背景       — 网格
"""
from __future__ import annotations
import matplotlib as mpl
import matplotlib.pyplot as plt

# ── Color palette (蓝→青→绿渐变) ──────────────────────────────────────────
C_PRIMARY   = "#1F4E79"   # 深蓝（流程图/结构色）
C_SECONDARY = "#3F88C5"   # 中蓝
C_MINT      = "#7AC74F"   # 鲜绿
C_MINT_LIGHT = "#C5E1A5"  # 浅绿
C_SIGNIF    = "#B04A4A"   # 显著性红（全稿唯一红，q<0.05 专用）
C_NS        = "#7F7F7F"   # 灰
C_LIGHT_BG  = "#F2EFEA"   # 米色背景
C_GRID      = "#D0CFC8"   # 浅灰网格
C_TEXT      = "#1F1F1F"    # 正文文字
C_TEXT_LIGHT = "#5F5F5F"  # 副文字

# ── 一色一义语义配色（论文插图单一真源，勿在步骤脚本内另行内联） ──────────
C_DATA = "#4C72B0"        # 默认数据/未显著（柱、散点、箱线的统一底色）

SEX_COLORS = {            # 性别：Male 蓝 / Female 橙（橙=女性专属）
    "M": "#4C72B0",
    "F": "#DD8452",
}

COHORT_COLORS = {         # 队列：深蓝 seq6 / 浅蓝 seq8
    "seq6": "#1F4E79",
    "seq8": "#6BAED6",
}

EYE_COLORS = {            # 眼状态：open 深绿 / closed 浅绿（绿=眼状态专属）
    "open": "#55A868",
    "closed": "#AED6A6",
}

# ── 5 频段配色（非稿件步骤/旧图用；论文插图中频带一律直标、不身份配色） ──
BAND_COLORS = {
    "delta":  "#2E5C8A",
    "theta":  "#3F88C5",
    "alpha":  "#7AC74F",
    "beta":   "#1B7837",
    "gamma":  "#C0392B",
}

# ── rcParams ─────────────────────────────────────────────────────────────
def apply_global_style(fontsize: float = 8.5, dpi: int = 300) -> None:
    """全局应用期刊风格 rcParams。"""
    mpl.rcParams.update({
        # 字体
        "font.family":        "sans-serif",
        "font.sans-serif":    ["DejaVu Sans", "Arial", "Liberation Sans"],
        "font.size":          fontsize,
        "axes.titlesize":     fontsize + 1,
        "axes.labelsize":     fontsize,
        "xtick.labelsize":    fontsize - 0.5,
        "ytick.labelsize":    fontsize - 0.5,
        "legend.fontsize":    fontsize - 0.5,
        # 颜色
        "axes.edgecolor":     C_TEXT,
        "axes.labelcolor":    C_TEXT,
        "xtick.color":        C_TEXT,
        "ytick.color":        C_TEXT,
        "text.color":         C_TEXT,
        # 网格
        "axes.grid":          True,
        "grid.color":         C_GRID,
        "grid.linewidth":     0.5,
        "grid.alpha":         0.6,
        # spines
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "axes.linewidth":     0.8,
        # figure
        "figure.dpi":         dpi,
        "savefig.dpi":        dpi,
        "savefig.bbox":       "tight",
        "savefig.pad_inches": 0.05,
        # 其它
        "lines.linewidth":    1.5,
        "scatter.edgecolors": "face",
        "errorbar.capsize":   3,
    })


# ── 便捷函数 ────────────────────────────────────────────────────────────
def band_color(band: str) -> str:
    """根据频段名获取颜色。"""
    return BAND_COLORS.get(band, C_PRIMARY)


def set_axes_style(ax, *, grid: bool = True, grid_alpha: float = 0.6) -> None:
    """单图风格微调。"""
    if grid:
        ax.grid(True, color=C_GRID, linewidth=0.5, alpha=grid_alpha)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_TEXT)
    ax.spines["bottom"].set_color(C_TEXT)
    ax.tick_params(colors=C_TEXT, which="both")


def add_pvalue_bracket(ax, x1, x2, y, p, dh: float = 0.04):
    """在两个 x 位置画显著性支架。p < 0.05 显示星号。"""
    if p < 0.001:
        star = "***"
    elif p < 0.01:
        star = "**"
    elif p < 0.05:
        star = "*"
    else:
        return
    ax.plot([x1, x1, x2, x2], [y, y + dh, y + dh, y], lw=0.8, c=C_TEXT)
    ax.text((x1 + x2) / 2, y + dh, star, ha="center", va="bottom",
            fontsize=10, fontweight="bold", color=C_SIGNIF)