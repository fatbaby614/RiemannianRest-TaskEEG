# -*- coding: utf-8 -*-
r"""
step17_bayes_factors.py — 阴性结果的贝叶斯量化（BF10，补充分析）

科学问题
--------
H1（年龄效应）、H2（准确率关联）、H3（CBCL 关联）的 p 值均为阴性。
用 JZS 先验近似的贝叶斯因子（BF10）量化数据对 H0 的支持强度
（BF10 < 1/3 视为中等强度支持 H0）。

口径：
    H1: Pearson r 与 Spearman rho（MSS vs age），BF10 = bayesfactor_pearson(r, n)
    H2/H3: 偏相关 r（控制 age, sex；sex M=1/F=0），
           BF10 以 bayesfactor_pearson(r_partial, n) 近似（论文中注明为近似）。

输入：
    results/analysis/mss_per_subject_seq{6,8}.csv
    results/analysis/seq_accuracy_seq{6,8}.csv

输出（results/analysis/）：
    bayes_factors_seq{6,8}.csv

用法：
    python step17_bayes_factors.py
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pingouin as pg
from scipy import stats as sp_stats

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import BAND_ORDER, ANALYSIS_DIR
from utils import setup_logging

logger = setup_logging("step17_bayes")

CBCL_VARS = ["p_factor", "attention", "internalizing", "externalizing"]


def bf10(r: float, n: int) -> float:
    """JZS 近似 BF10（pingouin）。r=0 时返回极小值下限保护。"""
    if not np.isfinite(r) or n < 4:
        return np.nan
    try:
        return float(pg.bayesfactor_pearson(abs(r), n))
    except Exception:
        return np.nan


def interpret(b: float) -> str:
    if not np.isfinite(b):
        return ""
    if b >= 100: return "extreme H1"
    if b >= 30: return "very strong H1"
    if b >= 10: return "strong H1"
    if b >= 3: return "moderate H1"
    if b > 1: return "anecdotal H1"
    if b > 1/3: return "anecdotal H0"
    if b > 1/10: return "moderate H0"
    if b > 1/30: return "strong H0"
    if b > 1/100: return "very strong H0"
    return "extreme H0"


def run_one_seq(seq_label: str) -> None:
    df = pd.read_csv(ANALYSIS_DIR / f"mss_per_subject_{seq_label}.csv")
    acc = pd.read_csv(ANALYSIS_DIR / f"seq_accuracy_{seq_label}.csv")
    df = df.merge(acc[["subject_id", "accuracy"]], on="subject_id", how="left")
    df["sex_num"] = df["sex"].astype(str).map({"M": 1, "F": 0})

    rows = []
    for band in BAND_ORDER:
        col = f"mss_{band}"
        d = df.dropna(subset=[col, "age"])
        # H1: 年龄
        r_p = sp_stats.pearsonr(d[col], d["age"])
        rho_s = sp_stats.spearmanr(d[col], d["age"])
        rows.append({"hypothesis": "H1_age", "test": "Pearson", "band": band,
                     "n": len(d), "r": round(r_p[0], 4), "p": round(r_p[1], 4),
                     "BF10": round(bf10(r_p[0], len(d)), 3)})
        rows.append({"hypothesis": "H1_age", "test": "Spearman", "band": band,
                     "n": len(d), "r": round(rho_s[0], 4), "p": round(rho_s[1], 4),
                     "BF10": round(bf10(rho_s[0], len(d)), 3)})
        # H2: accuracy（偏相关，控制 age/sex）
        d2 = df.dropna(subset=[col, "accuracy", "age", "sex_num"])
        if len(d2) > 30:
            pc = pg.partial_corr(data=d2, x=col, y="accuracy",
                                 covar=["age", "sex_num"], method="pearson")
            r = float(pc["r"].iloc[0]); p = float(pc["p_val"].iloc[0])
            rows.append({"hypothesis": "H2_accuracy", "test": "partial Pearson", "band": band,
                         "n": len(d2), "r": round(r, 4), "p": round(p, 6),
                         "BF10": round(bf10(r, len(d2)), 3)})
        # H3: CBCL ×4
        for var in CBCL_VARS:
            d3 = df.dropna(subset=[col, var, "age", "sex_num"])
            if len(d3) > 30:
                pc = pg.partial_corr(data=d3, x=col, y=var,
                                     covar=["age", "sex_num"], method="pearson")
                r = float(pc["r"].iloc[0]); p = float(pc["p_val"].iloc[0])
                rows.append({"hypothesis": f"H3_{var}", "test": "partial Pearson", "band": band,
                             "n": len(d3), "r": round(r, 4), "p": round(p, 6),
                             "BF10": round(bf10(r, len(d3)), 3)})

    out = pd.DataFrame(rows)
    out["evidence"] = out["BF10"].apply(interpret)
    out.to_csv(ANALYSIS_DIR / f"bayes_factors_{seq_label}.csv", index=False)
    logger.info(f"{seq_label} bayes factors:\n" + out.to_string(index=False))


def main() -> None:
    for seq in ("seq6", "seq8"):
        run_one_seq(seq)


if __name__ == "__main__":
    main()
