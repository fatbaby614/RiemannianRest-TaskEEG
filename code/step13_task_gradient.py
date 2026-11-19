# -*- coding: utf-8 -*-
r"""
step13_task_gradient.py — 实验2：Task Gradient（Rest / Seq / Symbol 两两 MSS）

科学问题
--------
不同任务态对静息态流形造成不同大小的位移（MSS）。若 symbolSearch（视觉搜索）
比序列学习（工作记忆/运动序列）驱动更大或不同的位移，则 MSS 构成"任务梯度"。

设计
----
对每个共同被试（Rest ∩ Seq ∩ Symbol）与每个频带：
  MSS_R_S   = AIRD(C_rest, C_seq)
  MSS_R_Sym = AIRD(C_rest, C_symbol)
  MSS_S_Sym = AIRD(C_seq, C_symbol)

统计：
  - 配对 Wilcoxon（MSS_R_S vs MSS_R_Sym）
  - 秩双列效应量 r = Z / sqrt(N)
  - Spearman 相关（检验个体稳定性，位移大小的跨任务一致性）

输入：
    FEATURE_DIR/RestingState_features_R*.npz       —— 主分析已生成
    FEATURE_DIR/seqLearning6target_features_R*.npz
    FEATURE_DIR/seqLearning8target_features_R*.npz
    FEATURE_DIR/symbolSearch_features_all.npz      —— step12 输出

输出（ANALYSIS_DIR/）：
    task_gradient_per_subject_seq{6,8}.csv
    task_gradient_summary_seq{6,8}.csv
    paper/figures/figure_task_gradient_seq{6,8}.png

用法：
    python step13_task_gradient.py --seq both
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from config import (
    BAND_ORDER, REST_TASK, SEQ6_TASK, SEQ8_TASK, FEATURE_DIR,
    ANALYSIS_DIR, PAPER_FIG_DIR,
)
from utils import (
    setup_logging, load_merged_features, load_participants,
    align_to_participants, affine_invariant_distance, regularize_spd,
)

try:
    from plot_style import apply_global_style, C_PRIMARY, C_MINT, C_SIGNIF
    apply_global_style()
except ImportError:
    pass

logger = setup_logging("step13_task_gradient")


def load_symbol_features() -> dict:
    """加载 step12 生成的 symbolSearch_features_all.npz。"""
    p = FEATURE_DIR / "symbolSearch_features_all.npz"
    if not p.exists():
        raise FileNotFoundError(
            f"{p} 不存在。先运行 step12_extract_newtask_features.py 生成。"
        )
    d = np.load(p, allow_pickle=True)
    return {k: d[k] for k in d.files}


def align_subjects(feat_rest, feat_task, feat_sym):
    """三向交集并对齐顺序。"""
    common = np.intersect1d(np.intersect1d(feat_rest["subject_ids"], feat_task["subject_ids"]),
                            feat_sym["subject_ids"])

    def _restrict(feat):
        keep = np.isin(feat["subject_ids"], common)
        n_sub = len(feat["subject_ids"])
        return ({k: (feat[k][keep] if (isinstance(feat[k], np.ndarray)
                                       and feat[k].shape[0] == n_sub)
                     else feat[k]) for k in feat},
                feat["subject_ids"][keep])

    fr, _ = _restrict(feat_rest)
    ft, _ = _restrict(feat_task)
    fs, _ = _restrict(feat_sym)
    for f in (fr, ft, fs):
        order = np.argsort(f["subject_ids"])
        for k in f:
            if isinstance(f[k], np.ndarray) and f[k].shape[0] == len(order):
                f[k] = f[k][order]
    assert (fr["subject_ids"] == ft["subject_ids"]).all()
    assert (fr["subject_ids"] == fs["subject_ids"]).all()
    return fr, ft, fs


def compute_pairwise_mss(cov_a: np.ndarray, cov_b: np.ndarray) -> np.ndarray:
    """逐对 AIRD：(n, n_bands)。"""
    n, n_bands = cov_a.shape[:2]
    out = np.zeros((n, n_bands))
    for i in range(n):
        for b in range(n_bands):
            try:
                out[i, b] = affine_invariant_distance(
                    regularize_spd(cov_a[i, b]),
                    regularize_spd(cov_b[i, b]),
                )
            except Exception:
                out[i, b] = np.nan
    return out


def _plot_task_gradient(summ: pd.DataFrame, seq_label: str) -> None:
    if summ.empty:
        return
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    bands = summ["band"].tolist()
    x = np.arange(len(bands))
    w = 0.36
    med_seq = summ["mss_rest_seq_median"].values
    med_sym = summ["mss_rest_symbol_median"].values
    pvals = summ["wilcoxon_p"].values

    ax.bar(x - w / 2, med_seq, w, label="Rest→Seq", color=C_PRIMARY, alpha=0.9)
    ax.bar(x + w / 2, med_sym, w, label="Rest→Symbol", color=C_MINT, alpha=0.9)

    for xi, p in zip(x, pvals):
        if p < 0.001:
            star = "***"
        elif p < 0.01:
            star = "**"
        elif p < 0.05:
            star = "*"
        else:
            continue
        ymax = max(med_seq[int(xi)], med_sym[int(xi)])
        ax.text(xi, ymax * 1.05, star, ha="center", va="bottom",
                color=C_SIGNIF, fontsize=12, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(bands)
    ax.set_xlabel("Band")
    ax.set_ylabel("Median MSS")
    ax.set_title(f"Task Gradient — {seq_label} (Rest→Seq vs Rest→Symbol)")
    ax.legend(frameon=True)
    ax.set_ylim(top=max(med_seq.max(), med_sym.max()) * 1.25)
    fig.tight_layout()
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = PAPER_FIG_DIR / f"figure_task_gradient_{seq_label}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"figure → {out}")


def run_one_seq(seq_label: str, task_name: str) -> None:
    logger.info(f"========== Task Gradient: {seq_label} ==========")
    feat_rest = load_merged_features(REST_TASK)
    feat_task = load_merged_features(task_name)
    feat_sym = load_symbol_features()
    participants = load_participants()
    feat_rest = align_to_participants(feat_rest, participants)
    feat_task = align_to_participants(feat_task, participants)
    feat_sym = align_to_participants(feat_sym, participants)

    fr, ft, fs = align_subjects(feat_rest, feat_task, feat_sym)
    n = len(fr["subject_ids"])
    logger.info(f"Common subjects (Rest ∩ {seq_label} ∩ Symbol): {n}")
    if n < 30:
        logger.warning("Sample too small; skipping")
        return

    mss_rs = compute_pairwise_mss(fr["covmats"], ft["covmats"])
    mss_rsym = compute_pairwise_mss(fr["covmats"], fs["covmats"])
    mss_ssym = compute_pairwise_mss(ft["covmats"], fs["covmats"])

    df = pd.DataFrame({
        "subject_id": fr["subject_ids"],
        "age": fr["ages"],
        "sex": fr["sexes"],
        "release": fr["releases"] if "releases" in fr else np.nan,
    })
    for b, band in enumerate(BAND_ORDER):
        df[f"mss_rest_{seq_label}_{band}"] = mss_rs[:, b]
        df[f"mss_rest_symbol_{band}"] = mss_rsym[:, b]
        df[f"mss_{seq_label}_symbol_{band}"] = mss_ssym[:, b]
    df.to_csv(ANALYSIS_DIR / f"task_gradient_per_subject_{seq_label}.csv", index=False)
    logger.info(f"per-subject → task_gradient_per_subject_{seq_label}.csv")

    rows = []
    for b, band in enumerate(BAND_ORDER):
        a = mss_rs[:, b]
        c = mss_rsym[:, b]
        mask = ~(np.isnan(a) | np.isnan(c))
        if mask.sum() < 10:
            continue
        av, cv = a[mask], c[mask]
        w_stat, p = stats.wilcoxon(av, cv)
        d = av - cv
        try:
            z = stats.norm.isf(p / 2) * np.sign(np.nansum(d))
            r_eff = float(z / np.sqrt(len(d)))
        except Exception:
            r_eff = np.nan
        rho, p_rho = stats.spearmanr(av, cv)
        rows.append({
            "band": band, "n": int(mask.sum()),
            "mss_rest_seq_median": float(np.nanmedian(av)),
            "mss_rest_symbol_median": float(np.nanmedian(cv)),
            "diff_median": float(np.nanmedian(d)),
            "wilcoxon_stat": float(w_stat),
            "wilcoxon_p": float(p),
            "effect_r": r_eff,
            "spearman_rho": float(rho),
            "spearman_p": float(p_rho),
        })
    summ = pd.DataFrame(rows)
    summ.to_csv(ANALYSIS_DIR / f"task_gradient_summary_{seq_label}.csv", index=False)
    logger.info("\n" + summ.to_string(index=False))
    _plot_task_gradient(summ, seq_label)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", choices=["seq6", "seq8", "both"], default="both")
    ap.add_argument("--releases", default=None, help="（兼容参数）")
    args = ap.parse_args()
    # step13 依赖 step12 生成的 symbolSearch_features_all.npz；若没有就整批跳过
    sym_p = FEATURE_DIR / "symbolSearch_features_all.npz"
    if not sym_p.exists():
        logger.warning(f"跳过 step13：{sym_p} 不存在（需先跑 step12）")
        return
    if args.seq in ("seq6", "both"):
        run_one_seq("seq6", SEQ6_TASK)
    if args.seq in ("seq8", "both"):
        run_one_seq("seq8", SEQ8_TASK)


if __name__ == "__main__":
    main()