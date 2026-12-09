# -*- coding: utf-8 -*-
r"""diag_roc_perm.py — 按 2.6.3 承诺重跑 ROC 的 5,000 标签置换 p 值（当前 MSS）。

背景：稿件 Results(3.5) 只报了 AUC + bootstrap CI（"全部 40 个 CI 跨 0.5，无关联"），
    但 2.6.3 承诺了"5,000 次标签置换 p 值 + FDR"。旧 results/roc_perm_5000perm/
    （10-30，对应旧 MSS）显示 seq8 internalizing 四频带 p_perm(FDR)<0.05，与稿件
    "无关联"结论相反，但该文件的生成脚本已丢失且基于 11-02 重算前的旧 MSS。
    本脚本对当前 MSS（results/analysis_v2）重跑 5,000 次标签置换，输出与旧格式
    一致的 roc_perm_seq{6,8}.csv，供裁定 internalizing 是否仍显著。

输入：results/analysis_v2/mss_per_subject_seq{6,8}.npz（当前 MSS，11-02）
输出：results/analysis_v2/roc_perm_5000perm/roc_perm_seq{6,8}.csv

用法：
    python diag_roc_perm.py
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import (BAND_ORDER, CBCL_VARS, RISK_PERCENTILE_HIGH,
                    RISK_PERCENTILE_LOW)

N_PERM = 5000
SEED = 20261120
ANALYSIS_DIR = Path(r"d:\TanHuangWork\HBN2\results\analysis_v2")
OUT = ANALYSIS_DIR / "roc_perm_5000perm"
OUT.mkdir(parents=True, exist_ok=True)


def load_mss(seq: str) -> pd.DataFrame:
    d = np.load(ANALYSIS_DIR / f"mss_per_subject_{seq}.npz", allow_pickle=True)
    df = pd.DataFrame({"subject_id": d["subject_ids"], "age": d["ages"],
                       "sex": d["sexes"]})
    mss = d["mss"]
    for b, band in enumerate(BAND_ORDER):
        df[f"mss_{band}"] = mss[:, b]
    for v in CBCL_VARS:
        if v in d.files:
            df[v] = d[v]
    return df


def run_seq(seq: str) -> pd.DataFrame:
    df = load_mss(seq)
    rng = np.random.default_rng(SEED)
    rows = []
    for v in CBCL_VARS:
        if v not in df.columns:
            continue
        for band in BAND_ORDER:
            col = f"mss_{band}"
            sub = df[[col, v]].dropna()
            thr_hi = sub[v].quantile(RISK_PERCENTILE_HIGH / 100)
            thr_lo = sub[v].quantile(RISK_PERCENTILE_LOW / 100)
            g = sub[(sub[v] >= thr_hi) | (sub[v] <= thr_lo)]
            y = (g[v] >= thr_hi).astype(int).values     # 1 = high
            x = g[col].values
            if len(np.unique(y)) < 2:
                continue
            auc = roc_auc_score(y, x)
            # 5,000 次标签置换（保持两组规模固定）
            n_ext = 0
            for _ in range(N_PERM):
                yp = rng.permutation(y)
                aucp = roc_auc_score(yp, x)
                if abs(aucp - 0.5) >= abs(auc - 0.5):
                    n_ext += 1
            p_perm = (n_ext + 1) / (N_PERM + 1)
            rows.append({"cbcl": v, "band": band,
                         "n_total": int(len(sub)), "n_hi": int((y == 1).sum()),
                         "n_lo": int((y == 0).sum()), "auc": round(auc, 4),
                         "p_perm": round(p_perm, 5)})

    summ = pd.DataFrame(rows)
    # 因子内 5 频带 FDR
    summ["p_perm_fdr_factor"] = np.nan
    for v, grp in summ.groupby("cbcl"):
        _, adj = _bh(grp["p_perm"].values)
        summ.loc[grp.index, "p_perm_fdr_factor"] = np.round(adj, 5)
    # 全局 20 格（4 因子 × 5 频带）FDR
    _, adj_all = _bh(summ["p_perm"].values)
    summ["p_perm_fdr_all"] = np.round(adj_all, 5)
    summ.to_csv(OUT / f"roc_perm_{seq}.csv", index=False)
    return summ


def _bh(pvals: np.ndarray):
    p = np.asarray(pvals, float)
    n = len(p)
    o = np.argsort(p)
    adj = p[o] * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty_like(adj)
    out[o] = np.clip(adj, 0, 1)
    return out, out


def main() -> None:
    for seq in ("seq6", "seq8"):
        s = run_seq(seq)
        print(f"── {seq} ──")
        print(s.to_string(index=False))
        sig = s[s["p_perm_fdr_factor"] < 0.05]
        if not sig.empty:
            print(f"[{seq}] factor-family FDR<0.05 cells:")
            print(sig[["cbcl", "band", "auc", "p_perm", "p_perm_fdr_factor"]].to_string(index=False))
        else:
            print(f"[{seq}] 无因子族 FDR<0.05 的 ROC 置换结果 → 与稿件“无关联”一致")


if __name__ == "__main__":
    main()