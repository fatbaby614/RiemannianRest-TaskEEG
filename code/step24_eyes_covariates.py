"""step24 — 眼动分层结果的年龄/性别稳健性（审稿 M 系列，配合 step23 使用）。

输入
    results/revision0922/eyes_stratified_mss_{seq}.csv   step23 逐被试长表（open/closed/pooled × 5 频段）
    results/analysis/mss_per_subject_{seq}.csv           主分析逐被试表（age/sex/临床量表）

分析
    1. 分条件年龄稳健性：Spearman(age, mss_cond_band)，cond ∈ {open, closed}
    2. 分条件性别稳健性：Mann-Whitney U（双侧，渐近 p）+ rank-biserial 效应量
    3. 对照列：主分析 pooled（同表内 mss_pooled_band，直接复算以便同格式报告）
    4. 多重校正：每 seq × 每协变量一族（5 频段 × 2 条件 = 10 检验，BH-FDR）

输出
    results/revision0922/eyes_covariates_summary.csv
    results/revision0922/eyes_covariates_log.txt

用法
    python step24_eyes_covariates.py
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import setup_logging  # noqa: E402
from config import ANALYSIS_DIR  # noqa: E402
from step23_eyes_open_closed import BAND_ORDER  # noqa: E402

REV_DIR = Path(os.environ.get(
    "HBN_REVISION_DIR", str(ANALYSIS_DIR.parent / "revision0922")))
SEQS = ["seq6", "seq8"]
CONDS = ["open", "closed", "pooled"]
COVS = ["age", "sex"]

logger = setup_logging("step24_eyes_cov")


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg FDR，返回校正后 q 值（与 statsmodels multipletests 一致）。"""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.clip(ranked, 0, 1)
    return q


def rank_biserial(x: np.ndarray, g: np.ndarray) -> float:
    """Mann-Whitney 的 rank-biserial 相关（= Cliff's delta）：+1 → 组 1 全大于组 0。

    修订记录（第二轮）：旧实现写成了 ``1 - 2*u/(n1*n2)``，符号与标准定义
    （``2*u/(n1*n2) - 1``）相反，导致输出符号与主分析 Cliff's delta 方向相反；
    绝对值不受影响。
    """
    n1, n2 = int((g == 1).sum()), int((g == 0).sum())
    if n1 == 0 or n2 == 0:
        return np.nan
    u = mannwhitneyu(x[g == 1], x[g == 0]).statistic
    return 2.0 * u / (n1 * n2) - 1.0


def load_merged(seq: str) -> pd.DataFrame:
    eyes = pd.read_csv(REV_DIR / f"eyes_stratified_mss_{seq}.csv")
    main = pd.read_csv(ANALYSIS_DIR / f"mss_per_subject_{seq}.csv")
    main = main[["subject_id", "age", "sex"]]
    m = eyes.merge(main, on="subject_id", how="left", validate="one_to_one")
    m["sex"] = m["sex"].astype(str).str.upper().str.strip()
    m = m[m["sex"].isin(["M", "F", "MALE", "FEMALE"])].copy()
    m["sex01"] = (m["sex"].isin(["M", "MALE"])).astype(int)
    return m


def spearman_row(m: pd.DataFrame, seq: str, cov: str, cond: str, band: str) -> dict:
    x, y = m[cov].astype(float), m[f"mss_{cond}_{band}"]
    ok = x.notna() & y.notna()
    n = int(ok.sum())
    if n < 10:
        return dict(seq=seq, covariate=cov, condition=cond, band=band, n=n,
                    stat=np.nan, p=np.nan)
    rho, p = spearmanr(x[ok], y[ok])
    return dict(seq=seq, covariate=cov, condition=cond, band=band, n=n,
                stat=float(rho), p=float(p))


def mwu_row(m: pd.DataFrame, seq: str, cov: str, cond: str, band: str) -> dict:
    x, g = m[f"mss_{cond}_{band}"], m["sex01"]
    ok = x.notna() & g.notna()
    n = int(ok.sum())
    if n < 10 or len(set(g[ok])) < 2:
        return dict(seq=seq, covariate=cov, condition=cond, band=band, n=n,
                    stat=np.nan, p=np.nan)
    r = mannwhitneyu(x[ok][g[ok] == 1], x[ok][g[ok] == 0],
                     alternative="two-sided", method="asymptotic")
    return dict(seq=seq, covariate=cov, condition=cond, band=band, n=n,
                stat=float(rank_biserial(x[ok].to_numpy(), g[ok].to_numpy())),
                p=float(r.pvalue))


def main() -> None:
    rows = []
    for seq in SEQS:
        m = load_merged(seq)
        logger.info(f"[{seq}] merged n={len(m)}  "
                    f"(M={(m.sex01 == 1).sum()}, F={(m.sex01 == 0).sum()}, "
                    f"age NaN={int(m.age.isna().sum())})")
        for cov in COVS:
            for cond in CONDS:
                for band in BAND_ORDER:
                    rows.append(spearman_row(m, seq, cov, cond, band)
                                if cov == "age" else mwu_row(m, seq, cov, cond, band))

    df = pd.DataFrame(rows)
    # BH-FDR：每 seq × 每协变量一族（5 频段 × 3 条件含 pooled 对照 = 15 检验）
    for (seq, cov), idx in df.groupby(["seq", "covariate"]).groups.items():
        df.loc[idx, "q_fdr"] = bh_fdr(df.loc[idx, "p"].to_numpy())
    df["stat_name"] = np.where(df["covariate"] == "age", "spearman_rho", "rank_biserial")
    df = df[["seq", "covariate", "condition", "band", "n",
             "stat_name", "stat", "p", "q_fdr"]]

    REV_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = REV_DIR / "eyes_covariates_summary.csv"
    df.to_csv(out_csv, index=False)
    logger.info(f"summary → {out_csv}")

    # 控制台/日志摘要：重点看 open/closed 是否复现 pooled 的方向与显著性
    with pd.option_context("display.width", 160, "display.max_rows", 200):
        print(df[df.condition != "pooled"].to_string(index=False))
    logger.info("done")


if __name__ == "__main__":
    main()
