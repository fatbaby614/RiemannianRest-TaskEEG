# -*- coding: utf-8 -*-
r"""
step21_transform_glm.py — 意见10 补测：log 变换与 Gamma GLM(log link) 敏感性分析

统计段承诺（main.tex L190）：age 与 sex 对比在 (i) log 变换、(ii) Blom 变换、
(iii) Gamma GLM(log link) 下重跑。Blom 已由 step18 完成（transform_robustness.csv），
本脚本补齐 (i) 与 (iii)。

检验定义（每队列 × 每频段）：
  age_log_ols   : OLS  log(MSS + 1e-6) ~ age                -> age 系数 t 检验
  sex_log_ols   : OLS  log(MSS + 1e-6) ~ age + sex(M=1)     -> sex 系数 t 检验
  age_gamma_glm : Gamma GLM(log link)  MSS ~ age            -> age 系数 Wald p
  sex_gamma_glm : Gamma GLM(log link)  MSS ~ age + sex      -> sex 系数 Wald p
Gamma GLM 无法处理 0 值：MSS>0 子集（剔除行数记录 n_drop_zero）。
FDR（BH）在每队列 × 每种检验的 5 频段族内校正。

输入：results/analysis/mss_per_subject_{seq}.csv
输出：results/revision0922/transform_glm_robustness.csv
用法：python step21_transform_glm.py
"""
from __future__ import annotations
import os
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

CODE_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = Path(os.environ.get(
    "HBN_ANALYSIS_DIR", str(CODE_DIR.parent / "results" / "analysis")))
OUT_DIR = Path(os.environ.get(
    "HBN_REVISION_DIR", str(CODE_DIR.parent / "results" / "revision0922")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
EPS = 1e-6


def fdr_bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(adj, 1.0)
    return out


def fit_ols_log(y_log: np.ndarray, X: pd.DataFrame) -> tuple:
    Xc = np.asarray(sm.add_constant(X.astype(float).values))
    return sm.OLS(y_log, Xc).fit()


def fit_gamma(age: np.ndarray, sex_num: np.ndarray, y: np.ndarray,
              with_sex: bool) -> sm.genmod.generalized_linear_model.GLMResultsWrapper:
    cols = [age] + ([sex_num] if with_sex else [])
    X = sm.add_constant(np.column_stack(cols).astype(float))
    fam = sm.families.Gamma(link=sm.families.links.Log())
    return sm.GLM(y, X, family=fam).fit()


def main() -> None:
    rows = []
    for seq in ["seq6", "seq8"]:
        df = pd.read_csv(ANALYSIS_DIR / f"mss_per_subject_{seq}.csv")
        df["sex_num"] = (df["sex"] == "M").astype(float)
        for b in BANDS:
            col = f"mss_{b}"
            sub = df[["age", "sex_num", col]].dropna().copy()
            y = sub[col].values
            y_log = np.log(y + EPS)

            # (i) log-OLS age
            r_age = fit_ols_log(y_log, sub[["age"]])
            rows.append(dict(cohort=seq, band=b, test="age_log_ols", n=len(sub),
                             coef=float(np.asarray(r_age.params)[1]),
                             p=float(np.asarray(r_age.pvalues)[1]),
                             n_drop_zero=0))
            # (i) log-OLS sex
            r_sex = fit_ols_log(y_log, sub[["age", "sex_num"]])
            rows.append(dict(cohort=seq, band=b, test="sex_log_ols", n=len(sub),
                             coef=float(np.asarray(r_sex.params)[2]),
                             p=float(np.asarray(r_sex.pvalues)[2]),
                             n_drop_zero=0))
            # (iii) Gamma GLM (drop exact zeros)
            pos = sub[sub[col] > 0]
            n_drop = len(sub) - len(pos)
            if len(pos) >= 30:
                g_age = fit_gamma(pos["age"].values, None, pos[col].values, with_sex=False)
                rows.append(dict(cohort=seq, band=b, test="age_gamma_glm", n=len(pos),
                                 coef=float(np.asarray(g_age.params)[1]),
                                 p=float(np.asarray(g_age.pvalues)[1]),
                                 n_drop_zero=n_drop))
                g_sex = fit_gamma(pos["age"].values, pos["sex_num"].values,
                                  pos[col].values, with_sex=True)
                rows.append(dict(cohort=seq, band=b, test="sex_gamma_glm", n=len(pos),
                                 coef=float(np.asarray(g_sex.params)[2]),
                                 p=float(np.asarray(g_sex.pvalues)[2]),
                                 n_drop_zero=n_drop))
            else:
                rows.append(dict(cohort=seq, band=b, test="age_gamma_glm", n=len(pos),
                                 coef=np.nan, p=np.nan, n_drop_zero=n_drop))
                rows.append(dict(cohort=seq, band=b, test="sex_gamma_glm", n=len(pos),
                                 coef=np.nan, p=np.nan, n_drop_zero=n_drop))

    tab = pd.DataFrame(rows)
    tab["p_fdr"] = np.nan
    for (seq, test), idx in tab.groupby(["cohort", "test"]).groups.items():
        p = tab.loc[idx, "p"].values
        if np.all(np.isnan(p)):
            continue
        tab.loc[idx, "p_fdr"] = fdr_bh(np.nan_to_num(p, nan=1.0))
    out = OUT_DIR / "transform_glm_robustness.csv"
    tab.to_csv(out, index=False)

    pd.set_option("display.width", 200)
    print(tab.to_string(index=False), flush=True)
    print(f"\nDONE -> {out}", flush=True)


if __name__ == "__main__":
    main()
