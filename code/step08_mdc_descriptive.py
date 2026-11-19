# -*- coding: utf-8 -*-
r"""
step08_mdc_descriptive.py — MDC 描述性统计（群体级 + 年龄/性别分层）

科学问题
--------
MDC（Minimum Detectable Change）是同一被试 MSS 估计的 sd。
按年龄段/性别分层后，揭示 MDC 的发育/性别模式。

输入：results/analysis/mss_per_subject_seq{6,8}.npz
输出（results/analysis/）：
    mdc_age_groups_seq{6,8}.csv         按 4 个年龄段分层的 MDC
    mdc_by_sex_seq{6,8}.csv             按性别分层的 MDC（合并到 mdc_age_groups）

用法：
    python step08_mdc_descriptive.py
    python step08_mdc_descriptive.py --seq seq6
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import BAND_ORDER, AGE_GROUPS, ANALYSIS_DIR
from utils import setup_logging, load_participants, bootstrap_ci

logger = setup_logging("step08_mdc_descriptive")


def _mdc(values: np.ndarray) -> dict:
    """计算一个 (n,) 数组的 MDC = sd（ddof=1）+ 95% CI。"""
    v = values[~np.isnan(values)]
    if len(v) < 10:
        return {"n": int(len(v)), "mdc": np.nan, "mdc_ci_low": np.nan, "mdc_ci_high": np.nan}
    mdc, lo, hi = bootstrap_ci(v, statistic=np.std, n_boot=2000)
    return {"n": int(len(v)), "mdc": float(mdc), "mdc_ci_low": float(lo), "mdc_ci_high": float(hi)}


def load_mss_with_meta(seq_label: str) -> pd.DataFrame:
    """加载 mss npz 并合并 sex/age/release。"""
    p = ANALYSIS_DIR / f"mss_per_subject_{seq_label}.npz"
    d = np.load(p, allow_pickle=True)
    df = pd.DataFrame({"subject_id": d["subject_ids"],
                       "age": d["ages"],
                       "sex": d["sexes"]})
    if "releases" in d.files:
        df["release"] = d["releases"]
    mss = d["mss"]
    for b, band in enumerate(BAND_ORDER):
        df[f"mss_{band}"] = mss[:, b]
    return df


def assign_age_group(age: float) -> str:
    """半开区间划分。"""
    if pd.isna(age):
        return ""
    for g, (lo, hi) in AGE_GROUPS.items():
        if lo <= age < hi:
            return g
    return ""


def run_one_seq(seq_label: str) -> None:
    logger.info(f"========== {seq_label} ==========")
    p = ANALYSIS_DIR / f"mss_per_subject_{seq_label}.npz"
    if not p.exists():
        logger.warning(f"{seq_label} 跳过：{p.name} 不存在")
        return
    df = load_mss_with_meta(seq_label)
    df["age_group"] = df["age"].apply(assign_age_group)
    logger.info(f"Loaded {len(df)} subjects; age_group counts:")
    for g in AGE_GROUPS:
        n = int((df["age_group"] == g).sum())
        logger.info(f"  {g}: {n}")

    rows = []
    for b, band in enumerate(BAND_ORDER):
        col = f"mss_{band}"
        # 全群体
        mdc_all = _mdc(df[col].values)
        mdc_all.update({"band": band, "stratum": "all", "level": "all"})
        rows.append(mdc_all)
        # 年龄段
        for g in AGE_GROUPS:
            sub = df.loc[df["age_group"] == g, col].values
            mdc = _mdc(sub)
            mdc.update({"band": band, "stratum": "age_group", "level": g})
            rows.append(mdc)
        # 性别
        for s in ("M", "F"):
            sub = df.loc[df["sex"].astype(str) == s, col].values
            mdc = _mdc(sub)
            mdc.update({"band": band, "stratum": "sex", "level": s})
            rows.append(mdc)

    summ = pd.DataFrame(rows)[["band", "stratum", "level", "n", "mdc", "mdc_ci_low", "mdc_ci_high"]]
    summ.to_csv(ANALYSIS_DIR / f"mdc_age_groups_{seq_label}.csv", index=False)
    logger.info(f"MDC by group → mdc_age_groups_{seq_label}.csv")
    logger.info("\n" + summ.head(15).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", choices=["seq6", "seq8", "both"], default="both")
    ap.add_argument("--releases", default=None,
                    help="逗号分隔 release 列表；默认全部")
    args = ap.parse_args()
    # step08 读的是 step06 输出的 npz；保留 --releases 以兼容 pipeline
    if args.seq in ("seq6", "both"):
        run_one_seq("seq6")
    if args.seq in ("seq8", "both"):
        run_one_seq("seq8")


if __name__ == "__main__":
    main()