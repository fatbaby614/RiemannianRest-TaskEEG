# -*- coding: utf-8 -*-
r"""
step07_mss_statistics.py — MSS 关联分析（GAM / 偏相关 / ROC / 性别差异）

科学问题
--------
H1: MSS 随年龄的非线性发育趋势（GAM）
H2: MSS 与 CBCL 偏相关（控制年龄/性别）
H3: MSS 对高/低风险 CBCL 的分类能力（ROC）
H4: 性别差异（独立/交互分析）

输入：results/analysis/mss_per_subject_seq{6,8}.npz
输出（results/analysis/）：
    mss_age_gam_seq{6,8}.csv          H1 GAM 拟合（F / p / edof）
    mss_age_linear_seq{6,8}.csv       线性回归 fallback
    mss_cbcl_partial_seq{6,8}.csv     H2 偏相关（4 个 CBCL 因子）
    mss_cbcl_roc_seq{6,8}_*.csv       H3 ROC（每个 CBCL 因子一个文件）
    mss_sex_diff_seq{6,8}.csv         H4 性别差异（置换检验）

用法：
    python step07_mss_statistics.py
    python step07_mss_statistics.py --seq seq6
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from config import (
    BAND_ORDER, CBCL_VARS, RISK_PERCENTILE_HIGH, RISK_PERCENTILE_LOW,
    ANALYSIS_DIR, SEQ6_TASK, SEQ8_TASK, ALPHA,
)
from utils import (
    setup_logging, compute_partial_corr, fit_gam, bootstrap_ci,
    compute_auc_ci, permutation_test, fdr_correction,
)

logger = setup_logging("step07_mss_statistics")


def load_mss(seq_label: str) -> pd.DataFrame:
    """读 mss_per_subject_{seq}.npz 并转成 DataFrame（含 CBCL）。"""
    p = ANALYSIS_DIR / f"mss_per_subject_{seq_label}.npz"
    if not p.exists():
        raise FileNotFoundError(p)
    d = np.load(p, allow_pickle=True)
    df = pd.DataFrame({"subject_id": d["subject_ids"],
                       "age": d["ages"],
                       "sex": d["sexes"]})
    if "releases" in d.files:
        df["release"] = d["releases"]
    mss = d["mss"]  # (n, n_bands)
    for b, band in enumerate(BAND_ORDER):
        df[f"mss_{band}"] = mss[:, b]
    for v in CBCL_VARS:
        if v in d.files:
            df[v] = d[v]
    return df


def gam_analysis(df: pd.DataFrame, seq_label: str) -> None:
    """H1: MSS vs age 的 GAM 拟合。"""
    rows = []
    for b, band in enumerate(BAND_ORDER):
        col = f"mss_{band}"
        mask = df[col].notna() & df["age"].notna()
        F, p, edof, _ = fit_gam(df.loc[mask, col].values, df.loc[mask, "age"].values)
        rows.append({"band": band, "F": F, "p_value": p, "edof": edof, "n": int(mask.sum())})
    summ = pd.DataFrame(rows)
    _, adj = fdr_correction(summ["p_value"].fillna(1.0).values)
    summ["p_fdr"] = adj
    summ.to_csv(ANALYSIS_DIR / f"mss_age_gam_{seq_label}.csv", index=False)
    logger.info(f"GAM → mss_age_gam_{seq_label}.csv")
    logger.info("\n" + summ.to_string(index=False))


def partial_corr_analysis(df: pd.DataFrame, seq_label: str) -> None:
    """H2: MSS ~ CBCL，控制 age + sex。"""
    rows = []
    for v in CBCL_VARS:
        if v not in df.columns:
            continue
        for b, band in enumerate(BAND_ORDER):
            col = f"mss_{band}"
            mask = df[col].notna() & df[v].notna() & df["age"].notna()
            if mask.sum() < 10:
                continue
            sex_dummy = (df.loc[mask, "sex"].astype(str) == "M").astype(float).values
            covars = np.column_stack([df.loc[mask, "age"].values, sex_dummy])
            r, p = compute_partial_corr(df.loc[mask, col].values, df.loc[mask, v].values, covars)
            rows.append({"cbcl": v, "band": band, "n": int(mask.sum()),
                         "r": r, "p_value": p})
    summ = pd.DataFrame(rows)
    if not summ.empty:
        _, adj = fdr_correction(summ["p_value"].fillna(1.0).values)
        summ["p_fdr"] = adj
    summ.to_csv(ANALYSIS_DIR / f"mss_cbcl_partial_{seq_label}.csv", index=False)
    logger.info(f"Partial corr → mss_cbcl_partial_{seq_label}.csv")


def roc_analysis(df: pd.DataFrame, seq_label: str) -> None:
    """H3: 高 vs 低风险 CBCL（>P75 vs <P25）的 ROC AUC。"""
    for v in CBCL_VARS:
        if v not in df.columns:
            continue
        rows = []
        for b, band in enumerate(BAND_ORDER):
            col = f"mss_{band}"
            sub = df[[col, v]].dropna()
            if len(sub) < 30:
                continue
            thr_hi = sub[v].quantile(RISK_PERCENTILE_HIGH / 100)
            thr_lo = sub[v].quantile(RISK_PERCENTILE_LOW / 100)
            grp = sub[(sub[v] >= thr_hi) | (sub[v] <= thr_lo)].copy()
            grp["label"] = (grp[v] >= thr_hi).astype(int)
            if grp["label"].nunique() < 2:
                continue
            auc, lo_ci, hi_ci = compute_auc_ci(grp["label"].values, grp[col].values)
            rows.append({"band": band, "n_total": int(len(sub)),
                         "n_hi": int((grp["label"] == 1).sum()),
                         "n_lo": int((grp["label"] == 0).sum()),
                         "auc": auc, "auc_ci_low": lo_ci, "auc_ci_high": hi_ci})
        if not rows:
            continue
        summ = pd.DataFrame(rows)
        summ.to_csv(ANALYSIS_DIR / f"mss_cbcl_roc_{seq_label}_{v}.csv", index=False)
        logger.info(f"ROC {v} → mss_cbcl_roc_{seq_label}_{v}.csv")


def sex_diff_analysis(df: pd.DataFrame, seq_label: str) -> None:
    """H4: 性别差异（置换检验）。"""
    rows = []
    for b, band in enumerate(BAND_ORDER):
        col = f"mss_{band}"
        m = df.loc[df["sex"].astype(str) == "M", col].dropna()
        f = df.loc[df["sex"].astype(str) == "F", col].dropna()
        if len(m) < 10 or len(f) < 10:
            continue
        obs, p = permutation_test(m.values, f.values, statistic=np.median)
        rows.append({"band": band, "n_m": int(len(m)), "n_f": int(len(f)),
                     "median_m": float(np.median(m)), "median_f": float(np.median(f)),
                     "diff": obs, "p_value": p})
    summ = pd.DataFrame(rows)
    if not summ.empty:
        _, adj = fdr_correction(summ["p_value"].fillna(1.0).values)
        summ["p_fdr"] = adj
    summ.to_csv(ANALYSIS_DIR / f"mss_sex_diff_{seq_label}.csv", index=False)
    logger.info(f"Sex diff → mss_sex_diff_{seq_label}.csv")


def run_one_seq(seq_label: str) -> None:
    logger.info(f"========== {seq_label} ==========")
    p = ANALYSIS_DIR / f"mss_per_subject_{seq_label}.npz"
    if not p.exists():
        logger.warning(f"{seq_label} 跳过：{p.name} 不存在（通常因 step06 该 seq 被跳过）")
        return
    df = load_mss(seq_label)
    logger.info(f"Loaded {len(df)} subjects, {df.shape[1]} columns")
    gam_analysis(df, seq_label)
    partial_corr_analysis(df, seq_label)
    roc_analysis(df, seq_label)
    sex_diff_analysis(df, seq_label)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", choices=["seq6", "seq8", "both"], default="both")
    ap.add_argument("--releases", default=None,
                    help="逗号分隔 release 列表；默认全部")
    args = ap.parse_args()
    # step07 读的是 step06 输出的 npz，不直接用 --releases；保留参数以兼容 pipeline
    if args.seq in ("seq6", "both"):
        run_one_seq("seq6")
    if args.seq in ("seq8", "both"):
        run_one_seq("seq8")


if __name__ == "__main__":
    main()