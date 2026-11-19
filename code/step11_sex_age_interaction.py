# -*- coding: utf-8 -*-
r"""
step11_sex_age_interaction.py — 实验3：Sex × Age 交互作用

科学问题
--------
MSS 随年龄的发育趋势是否因性别而异？检验交互作用。

方法
----
1. 在每个年龄组内比较 M vs F 的 MSS（置换检验）
2. 计算 sex × age 回归交互项（控制 CBCL 主效应）
3. 输出每个频带的交互 p 值与 FDR 校正

输入：results/analysis/mss_per_subject_seq{6,8}.npz
输出（results/analysis/）：
    sex_age_interaction_seq{6,8}.csv
    sex_diff_by_agegroup_seq{6,8}.csv

用法：
    python step11_sex_age_interaction.py
    python step11_sex_age_interaction.py --seq seq6
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from numpy.linalg import lstsq

from config import BAND_ORDER, CBCL_VARS, AGE_GROUPS, ANALYSIS_DIR
from utils import setup_logging, permutation_test, fdr_correction

logger = setup_logging("step11_sex_age_interaction")


def load_mss(seq_label: str) -> pd.DataFrame:
    p = ANALYSIS_DIR / f"mss_per_subject_{seq_label}.npz"
    d = np.load(p, allow_pickle=True)
    df = pd.DataFrame({"subject_id": d["subject_ids"],
                       "age": d["ages"],
                       "sex": d["sexes"]})
    mss = d["mss"]
    for b, band in enumerate(BAND_ORDER):
        df[f"mss_{band}"] = mss[:, b]
    for v in CBCL_VARS:
        if v in d.files:
            df[v] = d[v]
    return df


def sex_diff_per_agegroup(df: pd.DataFrame, seq_label: str) -> None:
    """每个年龄段内 M vs F 的差异。"""
    rows = []
    df["age_group"] = pd.cut(df["age"].fillna(-1),
                             bins=[5, 9, 13, 17, 22],
                             labels=list(AGE_GROUPS.keys()),
                             right=False)
    for g in AGE_GROUPS:
        for b, band in enumerate(BAND_ORDER):
            col = f"mss_{band}"
            sub = df[df["age_group"] == g]
            m = sub.loc[sub["sex"].astype(str) == "M", col].dropna()
            f = sub.loc[sub["sex"].astype(str) == "F", col].dropna()
            if len(m) < 5 or len(f) < 5:
                continue
            obs, p = permutation_test(m.values, f.values, statistic=np.median)
            rows.append({"age_group": g, "band": band, "n_m": int(len(m)),
                         "n_f": int(len(f)), "median_m": float(np.median(m)),
                         "median_f": float(np.median(f)),
                         "diff_median": obs, "p_value": p})
    summ = pd.DataFrame(rows)
    if not summ.empty:
        _, adj = fdr_correction(summ["p_value"].fillna(1.0).values)
        summ["p_fdr"] = adj
    summ.to_csv(ANALYSIS_DIR / f"sex_diff_by_agegroup_{seq_label}.csv", index=False)
    logger.info(f"Sex×AgeGroup → sex_diff_by_agegroup_{seq_label}.csv")


def interaction_regression(df: pd.DataFrame, seq_label: str) -> None:
    """回归：mss ~ age + sex + age*sex + cbcl_p_factor。

    重点关注交互项 age*sex 的 t 与 p。
    """
    rows = []
    cbcl_col = "p_factor" if "p_factor" in df.columns else None
    for b, band in enumerate(BAND_ORDER):
        col = f"mss_{band}"
        mask = df[[col, "age", "sex"]].notna().all(axis=1)
        if cbcl_col:
            mask &= df[cbcl_col].notna()
        if mask.sum() < 30:
            continue
        sub = df.loc[mask].copy()
        y = sub[col].values
        sex_d = (sub["sex"].astype(str) == "M").astype(float).values
        age = sub["age"].values
        interact = age * sex_d
        covars = [np.ones_like(age), age, sex_d, interact]
        if cbcl_col:
            covars.append(sub[cbcl_col].values)
        X = np.column_stack(covars)
        # OLS
        coef, res, _, _ = lstsq(X, y, rcond=None)
        y_hat = X @ coef
        resid = y - y_hat
        n = len(y)
        k = X.shape[1]
        sigma2 = np.sum(resid ** 2) / (n - k) if n > k else np.nan
        # (X'X)^{-1}
        try:
            cov = sigma2 * np.linalg.inv(X.T @ X)
            se = np.sqrt(np.diag(cov))
        except np.linalg.LinAlgError:
            se = np.full(X.shape[1], np.nan)
        i_interact = 3  # age*sex 的索引
        t = coef[i_interact] / se[i_interact] if se[i_interact] > 0 else 0
        from scipy.stats import t as tdist
        p_inter = 2 * (1 - tdist.cdf(abs(t), df=max(n - k, 1)))
        rows.append({"band": band, "n": int(n),
                     "beta_interact": float(coef[i_interact]),
                     "se_interact": float(se[i_interact]),
                     "t_interact": float(t), "p_interact": float(p_inter)})
    summ = pd.DataFrame(rows)
    if not summ.empty:
        _, adj = fdr_correction(summ["p_interact"].fillna(1.0).values)
        summ["p_interact_fdr"] = adj
    summ.to_csv(ANALYSIS_DIR / f"sex_age_interaction_{seq_label}.csv", index=False)
    logger.info(f"Interaction → sex_age_interaction_{seq_label}.csv")
    logger.info("\n" + summ.to_string(index=False))


def run_one_seq(seq_label: str) -> None:
    logger.info(f"========== {seq_label} ==========")
    p = ANALYSIS_DIR / f"mss_per_subject_{seq_label}.npz"
    if not p.exists():
        logger.warning(f"{seq_label} 跳过：{p.name} 不存在")
        return
    df = load_mss(seq_label)
    sex_diff_per_agegroup(df, seq_label)
    interaction_regression(df, seq_label)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", choices=["seq6", "seq8", "both"], default="both")
    ap.add_argument("--releases", default=None, help="（兼容参数）")
    args = ap.parse_args()
    if args.seq in ("seq6", "both"):
        run_one_seq("seq6")
    if args.seq in ("seq8", "both"):
        run_one_seq("seq8")


if __name__ == "__main__":
    main()