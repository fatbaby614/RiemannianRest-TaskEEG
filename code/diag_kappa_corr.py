# -*- coding: utf-8 -*-
r"""diag_kappa_corr.py — 用 corr 口径（主分析口径）重算 15 个 (task×band) 条件数 κ 分布。

背景：results/revision_v2/spd_condition_number.csv（step19 cond 模块）用了
    未转相关矩阵的原始收缩协方差 d["covmats"]，与主分析 corr 口径不一致，
    无法复现正文的 κ 区间，且 regularized 行因 clip(lmin,1e-10) 产生 1e-90 的
    物理不可能值。本脚本按 step26 的 corr 口径（to_correlation → eigvalsh →
    λmax / max(λmin,1e-300)）覆盖全部 3 task × 5 band = 15 格。

输入：data/features_nofloor/*.npz（权威口径，无绝对地板 μV²）
输出：results/analysis_v2/kappa_corr_by_band.csv
"""
from __future__ import annotations
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import BAND_ORDER, SEQ6_TASK, SEQ8_TASK, REST_TASK, ANALYSIS_DIR
from utils import apply_flavor

FEATURE_DIR = Path(os.environ.get(
    "HBN_FEATURE_DIR", r"D:\TanHuangWork\HBN2\data\features_nofloor"))
P = 128


def load_task(task: str) -> tuple[np.ndarray, np.ndarray]:
    """返回 (covmats (n,5,P,P), subject_ids (n,))。"""
    files = sorted(glob.glob(str(FEATURE_DIR / f"{task}_features_R*.npz")))
    covs, sids = [], []
    for fp in files:
        d = np.load(fp, allow_pickle=True)
        covs.append(d["covmats"])
        sids += [str(s) for s in d["subject_ids"]]
    return np.concatenate(covs, 0), np.asarray(sids)


def subset(covs, sids, want_ids):
    idx = np.array([s in want_ids for s in sids])
    return covs[idx]


def main() -> None:
    rest_c, rest_s = load_task(REST_TASK)
    sq6_c, sq6_s = load_task(SEQ6_TASK)
    sq8_c, sq8_s = load_task(SEQ8_TASK)

    rows = []
    for cohort, task_c, task_s in (("seq6", sq6_c, sq6_s),
                                   ("seq8", sq8_c, sq8_s)):
        want = set(task_s)
        # analysis-set = intersection of rest and this task
        common = np.intersect1d(rest_s, task_s)
        want = set(common)
        r_c = subset(rest_c, rest_s, want)
        t_c = subset(task_c, task_s, want)
        n = r_c.shape[0]
        for state, C in (("rest", r_c), ("task", t_c)):
            corr = apply_flavor(C, "corr")   # (n,5,P,P)
            for bi, band in enumerate(BAND_ORDER):
                ev = np.linalg.eigvalsh(corr[:, bi])
                kap = ev[:, -1] / np.maximum(ev[:, 0], 1e-300)
                rows.append({
                    "cohort": cohort, "state": state, "band": band, "n": int(n),
                    "min": float(kap.min()),
                    "p5": float(np.percentile(kap, 5)),
                    "median": float(np.median(kap)),
                    "p95": float(np.percentile(kap, 95)),
                    "max": float(kap.max()),
                    "log10_median": float(np.log10(np.median(kap))),
                })
                print(f"{cohort:5s} {state:4s} {band:6s} n={n:4d} "
                      f"med_kappa={np.median(kap):.1f}")

    df = pd.DataFrame(rows)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(ANALYSIS_DIR / "kappa_corr_by_band.csv", index=False)
    med = df["median"]
    print("\noverall median κ range: %.1f -- %.1f" % (med.min(), med.max()))
    print("min at:", df.loc[med.idxmin(), ["cohort", "state", "band"]].to_dict())
    print("max at:", df.loc[med.idxmax(), ["cohort", "state", "band"]].to_dict())


if __name__ == "__main__":
    main()