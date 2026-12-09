# -*- coding: utf-8 -*-
"""
step33_fig01_schematic.py — 重制图 1（概念与分析框架示意；清单 3.14 / 4.1）

作者指示（BRB_改投修订执行清单 §三 3.14、§四 4.1）：
  * (A) 仿 EEG 波形与相关矩阵为示意，须标注 schematic / illustrative
  * (C) seq6/seq8 单一性别人物 → 两个中性队列框（标 n、年龄范围）
  * (B) MDC 角度符号随 §一 1.1 公式改写更新：位移向量在 C_ref 处的
        congruence（共轭）坐标下计算成对余弦，取中位数
  * 本图由 matplotlib 绘制，替代 Gemini 生成位图（GenAI 声明已同步更新）

队列数值（与 main.tex 图注定稿一致）：
  seq6: n = 380, ages 5.0–12.9 yr；seq8: n = 532, ages 8.2–20.3 yr

输出: paper/figures/fig01_conceptual_workflow_diagram.png（覆盖稿件引用名）
      旧 Gemini 版已备份为 fig01_conceptual_workflow_diagram_gemini_v1.png
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Arc, Polygon
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures" / "fig01_conceptual_workflow_diagram.png"

# ── 配色（沿用原版观感）───────────────────────────────────────
BLUE = "#3f6d9e"      # rest / 结构线
BLUE_LIGHT = "#5b7fa6"
RED = "#d0553f"       # task
ORANGE = "#e8923d"    # C_ref
GREY = "#4a4a4a"
BAND_EDGE = "#5b7fa6"
BAND_FACE = "#eef2f7"
FACE_BOX = "#f7f9fc"

cmap_rest = LinearSegmentedColormap.from_list("rest", ["#f5f7fa", "#5b7fa6"])
cmap_task = LinearSegmentedColormap.from_list("task", ["#fdf3ef", "#d0553f"])

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "axes.linewidth": 0.0,
})

fig = plt.figure(figsize=(16, 9))


# ── 示意相关矩阵（结构化块状，仅作视觉示意，非真实数据）──────
def illustrative_corr(seed, n=48, n_blocks=6):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    C = A @ A.T / n
    blk = n // n_blocks
    for k in range(n_blocks):
        sl = slice(k * blk, (k + 1) * blk)
        Bv = rng.normal(size=(blk, blk))
        C[sl, sl] += (Bv @ Bv.T) / blk * 1.6
    d = np.sqrt(np.diag(C))
    C = C / np.outer(d, d)
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 1.0)
    return np.clip(C, -1, 1)


C_rest = illustrative_corr(seed=11)
C_task = illustrative_corr(seed=23)


def arrow(ax, x0, y0, x1, y1, lw=1.6, color=GREY, style="-|>", ms=14, con="arc3,rad=0.0"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style,
                                 mutation_scale=ms, lw=lw, color=color,
                                 connectionstyle=con, shrinkA=2, shrinkB=2))


# ════════════════════════════════════════════════════════════
# (A) 数据采集与预处理
# ════════════════════════════════════════════════════════════
axA = fig.add_axes([0.005, 0.055, 0.325, 0.895])
axA.set_xlim(0, 10); axA.set_ylim(-0.4, 14); axA.axis("off")
axA.text(5, 13.55, "(A) Data acquisition and preprocessing",
         ha="center", va="top", fontsize=15, fontweight="bold", color="#1a1a2e")

# 128 通道电极帽示意
cap = Circle((1.25, 11.5), 1.02, fill=False, lw=1.8, color=BLUE)
axA.add_patch(cap)
for ang in np.linspace(0, 2 * np.pi, 10, endpoint=False):
    axA.plot(1.25 + 0.72 * np.cos(ang), 11.5 + 0.72 * np.sin(ang), "o", ms=3.2, color=BLUE)
for ang in np.linspace(0.31, 2 * np.pi, 6, endpoint=False):
    axA.plot(1.25 + 0.38 * np.cos(ang), 11.5 + 0.38 * np.sin(ang), "o", ms=2.6, color=BLUE)
axA.text(1.25, 9.95, "128-channel\nEGI HydroCel", ha="center", va="top",
         fontsize=11, color=GREY)

# 两条示意波形（rest 灰蓝 / task 橙红）
tw = np.linspace(0, 1, 600)
wav_rest = 0.32 * np.sin(2 * np.pi * 3.2 * tw) + 0.18 * np.sin(2 * np.pi * 7.1 * tw + 0.6)
wav_task = 0.42 * np.sin(2 * np.pi * 9.5 * tw + 0.3) + 0.22 * np.sin(2 * np.pi * 17 * tw + 1.1)
axA.text(6.15, 13.0, "schematic traces", ha="center", va="top",
         fontsize=9.5, style="italic", color="#8a8a8a")
axA.plot(3.45 + 3.5 * tw, 12.15 + wav_rest, lw=1.1, color=BLUE_LIGHT)
axA.plot(3.45 + 3.5 * tw, 10.75 + wav_task, lw=1.1, color=RED)
axA.text(7.12, 12.15, "Eyes-closed rest", ha="left", va="center", fontsize=10.5, color=BLUE_LIGHT)
axA.text(7.12, 10.75, "Sequence-\nlearning task", ha="left", va="center", fontsize=10.5, color=RED)

arrow(axA, 5.0, 9.55, 5.0, 8.95)

# 五频带框
bands = [("$\\delta$", "0.5–4 Hz"), ("$\\theta$", "4–8 Hz"), ("$\\alpha$", "8–13 Hz"),
         ("$\\beta$", "13–30 Hz"), ("$\\gamma$", "30–45 Hz")]
y0 = 8.35
for i, (g, hz) in enumerate(bands):
    yb = y0 - i * 0.92
    axA.add_patch(FancyBboxPatch((2.55, yb - 0.36), 5.3, 0.72,
                                 boxstyle="round,pad=0.02,rounding_size=0.12",
                                 fc=BAND_FACE, ec=BAND_EDGE, lw=1.1))
    axA.text(3.35, yb, g, ha="center", va="center", fontsize=12, color=GREY)
    axA.text(5.9, yb, hz, ha="center", va="center", fontsize=10.5, color=GREY)

# 频带 → 两个相关矩阵
arrow(axA, 3.6, 3.55, 2.5, 3.25, con="arc3,rad=0.12")
arrow(axA, 6.8, 3.55, 7.7, 3.25, con="arc3,rad=-0.12")

# 两个示意相关矩阵
axA.imshow(C_rest, extent=(1.15, 3.65, 0.55, 3.05), cmap=cmap_rest,
           origin="lower", interpolation="nearest", zorder=2)
axA.imshow(C_task, extent=(6.55, 9.05, 0.55, 3.05), cmap=cmap_task,
           origin="lower", interpolation="nearest", zorder=2)
axA.text(2.4, 3.62, "Correlation — Rest", ha="center", fontsize=11, color=BLUE_LIGHT)
axA.text(7.8, 3.62, "Correlation — Task", ha="center", fontsize=11, color=RED)
axA.text(2.4, 0.12, "illustrative", ha="center", fontsize=9, style="italic", color="#8a8a8a")
axA.text(7.8, 0.12, "illustrative", ha="center", fontsize=9, style="italic", color="#8a8a8a")
axA.text(0.62, 1.8, "128", ha="center", va="center", fontsize=10, color=GREY, rotation=90)
axA.text(5.25, 1.8, "Ledoit–Wolf covariance $\\rightarrow$\ncorrelation normalization",
         ha="center", va="center", fontsize=9.5, color=GREY)

# ════════════════════════════════════════════════════════════
# (B) 黎曼流形分析（上半：3D 流形 + MSS/AIRD；下半：共轭坐标 MDC）
# ════════════════════════════════════════════════════════════
fig.text(0.497, 0.965, "(B) Riemannian manifold analysis",
         ha="center", va="top", fontsize=15, fontweight="bold", color="#1a1a2e")

axB = fig.add_axes([0.335, 0.44, 0.32, 0.50], projection="3d")
axB.set_facecolor("none")


def surf_z(x, y):
    return 0.55 * np.sin(0.9 * x) * np.cos(0.9 * y) + 0.04 * y ** 2


u = np.linspace(-2.3, 2.3, 70)
UU, VV = np.meshgrid(u, u)
ZZ = surf_z(UU, VV)
surf = axB.plot_surface(UU, VV, ZZ, cmap="Blues", alpha=0.55,
                        rstride=2, cstride=2, linewidth=0, antialiased=True,
                        vmin=-1.2, vmax=1.6, zorder=1)

p_rest, p_task, p_ref = (-1.45, -0.55), (1.15, 0.65), (-0.15, 0.05)
tt = np.linspace(0, 1, 60)
gx = p_rest[0] + (p_task[0] - p_rest[0]) * tt + 0.18 * np.sin(np.pi * tt)
gy = p_rest[1] + (p_task[1] - p_rest[1]) * tt
gz = surf_z(gx, gy) + 0.06 * np.sin(np.pi * tt)
axB.plot(gx, gy, gz + 0.02, color="#222222", lw=2.2, zorder=5)
axB.scatter(*p_rest, surf_z(*p_rest) + 0.02, s=85, color=BLUE, depthshade=False, zorder=6)
axB.scatter(*p_task, surf_z(*p_task) + 0.02, s=85, color=RED, depthshade=False, zorder=6)
axB.scatter(*p_ref, surf_z(*p_ref) + 0.02, s=85, color=ORANGE, depthshade=False, zorder=6)
axB.text(p_rest[0] - 0.15, p_rest[1] - 0.25, surf_z(*p_rest) + 0.42,
         "Rest point\n($C_{rest}$)", ha="center", fontsize=10.5, color=BLUE, fontweight="bold")
axB.text(p_task[0] + 0.15, p_task[1] + 0.3, surf_z(*p_task) + 0.42,
         "Task point\n($C_{task}$)", ha="center", fontsize=10.5, color=RED, fontweight="bold")
axB.text(p_ref[0], p_ref[1] + 0.45, surf_z(*p_ref) - 0.52,
         "Karcher mean\nreference ($C_{ref}$)", ha="center", fontsize=10, color="#b06f18",
         fontweight="bold")
axB.text(0.05, 0.02, surf_z(0.05, 0.02) + 0.62,
         "MSS$_{i,b}=\\delta_R(C_{rest},\\,C_{task})$",
         ha="center", fontsize=11, color="#222222")
axB.text(-2.1, -1.9, surf_z(-2.1, -1.9) - 0.35,
         "SPD manifold $\\mathcal{S}_{++}^{128}$", ha="left", fontsize=10,
         color="#2b5d8c", style="italic")
axB.set_axis_off()
axB.view_init(elev=26, azim=-58)

# 下半：MDC = 共轭坐标成对余弦中位数
axB2 = fig.add_axes([0.335, 0.055, 0.32, 0.30])
axB2.set_xlim(0, 10); axB2.set_ylim(0, 5.6); axB2.axis("off")
floor = Polygon([(1.6, 1.0), (8.8, 1.0), (9.8, 3.6), (2.6, 3.6)],
                closed=True, fc="#fbeee8", ec="#e5c4b4", lw=1.0)
axB2.add_patch(floor)
o = (5.0, 2.25)
tip_i = (7.75, 3.15)
tip_j = (6.75, 1.35)
arrow(axB2, o[0], o[1], tip_i[0], tip_i[1], lw=2.2, color=RED, ms=16)
arrow(axB2, o[0], o[1], tip_j[0], tip_j[1], lw=2.2, color=BLUE, ms=16)
axB2.plot(*o, "o", ms=8, color=ORANGE, zorder=5)
axB2.text(o[0] - 0.15, o[1] - 0.42, "$C_{ref}$", ha="center", fontsize=10.5, color="#b06f18")
axB2.text(tip_i[0] + 0.25, tip_i[1] + 0.1, "$\\mathbf{t}_i$", fontsize=12, color=RED)
axB2.text(tip_j[0] + 0.1, tip_j[1] - 0.4, "$\\mathbf{t}_j$", fontsize=12, color=BLUE)
th1 = np.degrees(np.arctan2(tip_i[1] - o[1], tip_i[0] - o[0]))
th2 = np.degrees(np.arctan2(tip_j[1] - o[1], tip_j[0] - o[0]))
axB2.add_patch(Arc(o, 2.3, 2.3, theta1=th2, theta2=th1, lw=1.4, color="#222222"))
th_mid = np.radians((th1 + th2) / 2)
axB2.text(o[0] + 1.55 * np.cos(th_mid), o[1] + 1.55 * np.sin(th_mid),
          "cos$\\,\\theta_{ij}$", ha="center", fontsize=10.5, color="#222222")
axB2.text(5.2, 4.85, "MDC$_b$ = median pairwise cosine of $\\mathbf{t}_i$ in the",
          ha="center", fontsize=10.5, color="#222222")
axB2.text(5.2, 4.28, "congruence coordinates at $C_{ref}^{(b)}$",
          ha="center", fontsize=10.5, color="#222222")

# ════════════════════════════════════════════════════════════
# (C) 统计关联与协变量（中性队列框）
# ════════════════════════════════════════════════════════════
axC = fig.add_axes([0.665, 0.055, 0.33, 0.895])
axC.set_xlim(0, 10); axC.set_ylim(0, 14); axC.axis("off")
axC.text(5, 13.55, "(C) Statistical associations and covariates",
         ha="center", va="top", fontsize=15, fontweight="bold", color="#1a1a2e")

cohorts = [
    ("Cohort seq6", "6-target sequence learning", "n = 380", "ages 5.0–12.9 yr", 8.55),
    ("Cohort seq8", "8-target sequence learning", "n = 532", "ages 8.2–20.3 yr", 4.45),
]
for name, sub, nn, age, yb in cohorts:
    axC.add_patch(FancyBboxPatch((0.25, yb), 4.15, 2.95,
                                 boxstyle="round,pad=0.02,rounding_size=0.18",
                                 fc=FACE_BOX, ec=BLUE, lw=1.6))
    axC.text(2.32, yb + 2.45, name, ha="center", fontsize=12.5, fontweight="bold", color="#1a1a2e")
    axC.text(2.32, yb + 1.82, sub, ha="center", fontsize=10, color=GREY)
    axC.text(2.32, yb + 1.05, nn, ha="center", fontsize=12, fontweight="bold", color=BLUE)
    axC.text(2.32, yb + 0.42, age, ha="center", fontsize=10.5, color=GREY)

hubs = [
    ("H1 — Age", "cross-sectional association", 11.55),
    ("H2 — Task accuracy", "exploratory", 9.35),
    ("H3 — CBCL dimensions", "psychopathology", 7.15),
    ("H4 — Sex / 14-ROI", "exploratory", 4.95),
]
arrow(axC, 4.55, 7.95, 5.55, 7.95, lw=2.0, ms=18)
for title, sub, yb in hubs:
    axC.add_patch(FancyArrowPatch((5.6, 7.95), (5.95, yb + 0.8),
                                  arrowstyle="-", lw=1.6, color="#666666",
                                  connectionstyle="arc3,rad=0.0", shrinkA=0, shrinkB=0))
    axC.add_patch(FancyBboxPatch((6.0, yb), 3.85, 1.6,
                                 boxstyle="round,pad=0.02,rounding_size=0.14",
                                 fc="white", ec=BAND_EDGE, lw=1.3))
    axC.text(7.92, yb + 1.05, title, ha="center", fontsize=11.5, fontweight="bold", color="#1a1a2e")
    axC.text(7.92, yb + 0.42, sub, ha="center", fontsize=9.5, color=GREY)

# ── 底部缩写行 ───────────────────────────────────────────────
fig.text(0.5, 0.006,
         "AIRD, affine-invariant Riemannian distance; CBCL, Child Behavior Checklist; "
         "MSS/MDC, manifold state shift / manifold directional consistency; ROI, region of interest",
         ha="center", va="bottom", fontsize=10.5, color="#333333")

fig.savefig(OUT, dpi=150, facecolor="white")
print(f"saved: {OUT}")
