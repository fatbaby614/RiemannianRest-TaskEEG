# -*- coding: utf-8 -*-
r"""
step16_multiband_prediction.py — 多频带 MSS 组合的行为/临床预测（补充分析）

科学问题
--------
单一频带 MSS 与行为/临床无关联（H2/H3 阴性）。五频带 MSS 的多变量组合
（L1/L2 正则化逻辑回归，交叉验证）能否预测性别或 CBCL 高/低风险分组？

输入：
    results/analysis/mss_per_subject_seq{6,8}.csv
    results/analysis/seq_accuracy_seq{6,8}.csv（accuracy 合并用，本脚本不预测 accuracy）

输出（results/analysis/）：
    multiband_prediction_seq{6,8}.csv

用法：
    python step16_multiband_prediction.py
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import BAND_ORDER, ANALYSIS_DIR
from utils import setup_logging

logger = setup_logging("step16_multiband")

RNG = 42
N_PERM = 200
CBCL_VARS = ["p_factor", "attention", "internalizing", "externalizing"]


def make_model(penalty: str):
    if penalty == "l1":
        clf = LogisticRegression(penalty="l1", C=0.1, solver="liblinear", max_iter=2000)
    else:
        clf = LogisticRegression(penalty="l2", C=1.0, max_iter=2000)
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def cv_auc(X: np.ndarray, y: np.ndarray, penalty: str, n_rep: int = 10) -> float:
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_rep, random_state=RNG)
    scores = cross_val_score(make_model(penalty), X, y, cv=cv, scoring="roc_auc")
    return float(np.mean(scores))


def permutation_p(X: np.ndarray, y: np.ndarray, penalty: str, n_perm: int = N_PERM) -> tuple[float, float]:
    """观测 AUC（5 折 CV）与置换 p 值。"""
    obs = cv_auc(X, y, penalty, n_rep=5)
    rng = np.random.default_rng(RNG)
    cnt = 0
    for _ in range(n_perm):
        yp = rng.permutation(y)
        auc_p = cv_auc(X, yp, penalty, n_rep=2)
        if auc_p >= obs:
            cnt += 1
    return obs, (cnt + 1) / (n_perm + 1)


def run_one_seq(seq_label: str) -> None:
    df = pd.read_csv(ANALYSIS_DIR / f"mss_per_subject_{seq_label}.csv")
    feat_cols = [f"mss_{b}" for b in BAND_ORDER]
    base = df.dropna(subset=feat_cols).copy()
    X_all = base[feat_cols].values

    rows = []
    # ── 目标 1：性别 ──
    m = base["sex"].astype(str).isin(["M", "F"])
    X, yv = X_all[m.values], (base.loc[m, "sex"].astype(str) == "M").astype(int).values
    for pen in ("l2", "l1"):
        auc, pp = permutation_p(X, yv, pen)
        rows.append({"target": "sex(M)", "model": f"logistic-{pen}", "n": int(m.sum()),
                     "auc_cv": round(auc, 4), "perm_p": round(pp, 4)})
    # ── 目标 2：CBCL 高(>=75th) vs 低(<=25th) ──
    for var in CBCL_VARS:
        v = base[var]
        ok = v.notna()
        hi = v >= v.quantile(0.75)
        lo = v <= v.quantile(0.25)
        sel = ok & (hi | lo)
        if sel.sum() < 60:
            continue
        X2 = X_all[sel.values]
        y2 = hi[sel].astype(int).values
        for pen in ("l2", "l1"):
            auc, pp = permutation_p(X2, y2, pen)
            rows.append({"target": f"{var}_hi_vs_lo", "model": f"logistic-{pen}",
                         "n": int(sel.sum()), "auc_cv": round(auc, 4), "perm_p": round(pp, 4)})

    out = pd.DataFrame(rows)
    out.to_csv(ANALYSIS_DIR / f"multiband_prediction_{seq_label}.csv", index=False)
    logger.info(f"{seq_label}:\n" + out.to_string(index=False))


def main() -> None:
    for seq in ("seq6", "seq8"):
        run_one_seq(seq)


if __name__ == "__main__":
    main()
