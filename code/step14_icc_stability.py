# -*- coding: utf-8 -*-
r"""
step14_icc_stability.py — 实验1：ICC 个体稳定性（surroundSupp 重复 run）

科学问题
--------
个体水平的 MSS 是否在重复测量中稳定？使用 surroundSupp 任务
（同一被试有 run-1/run-2 两次测量）评估测试-重测信度。

设计
----
对每个有 Rest + surroundSupp run-1 + run-2 的被试与每个频带：
  MSS_r1 = AIRD(C_rest, C_run1)
  MSS_r2 = AIRD(C_rest, C_run2)

统计：
  ICC(2,1)（two-way random, absolute agreement, pingouin）
  Spearman 相关（个体排序稳定性）
  Bland-Altman 均值差 ± 1.96 SD（绝对重复性）

输入：
    FEATURE_DIR/RestingState_features_R*.npz
    FEATURE_DIR/surroundSupp_features_run-1.npz      step12 输出
    FEATURE_DIR/surroundSupp_features_run-2.npz

输出（ANALYSIS_DIR/）：
    icc_stability_summary.csv
    icc_stability_per_subject.csv

用法：
    python step14_icc_stability.py
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import pingouin as pg

from config import (
    BAND_ORDER, REST_TASK, ANALYSIS_DIR, FEATURE_DIR,
)
from utils import (
    setup_logging, load_merged_features, load_participants,
    align_to_participants, affine_invariant_distance, regularize_spd,
)

logger = setup_logging("step14_icc_stability")


def load_run_feat(path: Path) -> dict:
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def align_two(feat_rest, feat_run):
    """rest 与某个 run 的二向交集。"""
    common = np.intersect1d(feat_rest["subject_ids"], feat_run["subject_ids"])

    def _restrict(feat):
        keep = np.isin(feat["subject_ids"], common)
        n_sub = len(feat["subject_ids"])
        return ({k: (feat[k][keep] if (isinstance(feat[k], np.ndarray)
                                       and feat[k].shape[0] == n_sub)
                     else feat[k]) for k in feat},
                feat["subject_ids"][keep])

    fr, _ = _restrict(feat_rest)
    ft, _ = _restrict(feat_run)
    for f in (fr, ft):
        order = np.argsort(f["subject_ids"])
        for k in f:
            if isinstance(f[k], np.ndarray) and f[k].shape[0] == len(order):
                f[k] = f[k][order]
    assert (fr["subject_ids"] == ft["subject_ids"]).all()
    return fr, ft


def mss_vs_rest(cov_rest: np.ndarray, cov_task: np.ndarray) -> np.ndarray:
    """(n, n_bands) MSS。"""
    n, n_bands = cov_rest.shape[:2]
    out = np.full((n, n_bands), np.nan)
    for i in range(n):
        for b in range(n_bands):
            try:
                out[i, b] = affine_invariant_distance(
                    regularize_spd(cov_rest[i, b]),
                    regularize_spd(cov_task[i, b]),
                )
            except Exception:
                out[i, b] = np.nan
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--releases", default=None, help="（兼容参数）")
    ap.parse_args()
    participants = load_participants()
    feat_rest = align_to_participants(load_merged_features(REST_TASK), participants)

    p1 = FEATURE_DIR / "surroundSupp_features_run-1.npz"
    p2 = FEATURE_DIR / "surroundSupp_features_run-2.npz"
    if not p1.exists() or not p2.exists():
        logger.warning(f"跳过 step14：{p1.name} 或 {p2.name} 不存在（需先跑 step12）")
        return
    fr1, f1 = align_two(feat_rest, load_run_feat(p1))
    fr2, f2 = align_two(feat_rest, load_run_feat(p2))
    ids1, ids2 = f1["subject_ids"], f2["subject_ids"]
    common = np.intersect1d(ids1, ids2)
    keep1 = np.isin(ids1, common)
    keep2 = np.isin(ids2, common)
    ids1c, ids2c = ids1[keep1], ids2[keep2]
    order1 = np.argsort(ids1c)
    order2 = np.argsort(ids2c)
    cov_r1 = f1["covmats"][keep1][order1]
    cov_r2 = f2["covmats"][keep2][order2]
    cov_rest = fr1["covmats"]
    keep_r = np.isin(fr1["subject_ids"], common)
    cov_rest_c = cov_rest[keep_r]
    order_r = np.argsort(fr1["subject_ids"][keep_r])
    cov_rest_c = cov_rest_c[order_r]
    sids = np.sort(common)
    assert cov_r1.shape[0] == cov_r2.shape[0] == cov_rest_c.shape[0] == len(sids)

    mss_r1 = mss_vs_rest(cov_rest_c, cov_r1)
    mss_r2 = mss_vs_rest(cov_rest_c, cov_r2)
    logger.info(f"ICC analysis: {len(sids)} subjects with both runs")

    per_sub = pd.DataFrame({"subject_id": sids})
    for b, band in enumerate(BAND_ORDER):
        per_sub[f"mss_run1_{band}"] = mss_r1[:, b]
        per_sub[f"mss_run2_{band}"] = mss_r2[:, b]
    per_sub.to_csv(ANALYSIS_DIR / "icc_stability_per_subject.csv", index=False)

    rows = []
    for b, band in enumerate(BAND_ORDER):
        x = mss_r1[:, b]
        y = mss_r2[:, b]
        mask = ~(np.isnan(x) | np.isnan(y))
        if mask.sum() < 10:
            continue
        xv, yv = x[mask], y[mask]
        long = pd.DataFrame({
            "subject": np.repeat(np.arange(len(xv)), 2),
            "session": np.tile(["run1", "run2"], len(xv)),
            "value": np.column_stack([xv, yv]).ravel(order="F"),
        })
        icc = pg.intraclass_corr(data=long, targets="subject",
                                 raters="session", ratings="value")
        icc2_row = icc[icc["Type"] == "ICC(A,1)"]
        if icc2_row.empty:
            icc2_row = icc[icc["Type"] == "ICC2"]
        icc2 = icc2_row.iloc[0]
        ci95 = icc2["CI95"]
        rho, p_rho = stats.spearmanr(xv, yv)
        diff = xv - yv
        md = float(np.mean(diff))
        sd = float(np.std(diff, ddof=1))
        rows.append({
            "band": band, "n": int(mask.sum()),
            "icc2": float(icc2["ICC"]),
            "icc2_low": float(ci95[0]),
            "icc2_high": float(ci95[1]),
            "icc2_F": float(icc2["F"]),
            "icc2_pval": float(icc2["pval"]),
            "spearman_rho": float(rho),
            "spearman_p": float(p_rho),
            "mean_diff": md,
            "sd_diff": sd,
            "loa_low": md - 1.96 * sd,
            "loa_high": md + 1.96 * sd,
        })
    summ = pd.DataFrame(rows)
    summ.to_csv(ANALYSIS_DIR / "icc_stability_summary.csv", index=False)
    logger.info("\n" + summ.to_string(index=False))


if __name__ == "__main__":
    main()