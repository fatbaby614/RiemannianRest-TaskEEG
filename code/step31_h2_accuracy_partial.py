# -*- coding: utf-8 -*-
r"""
step31_h2_accuracy_partial.py — 偏相关自由度修正后的 H2/H3 复算（执行清单 2.2）

背景：step18.partial_corr（残差法）与 utils.compute_partial_corr 的非
pingouin 回退分支此前用 scipy.pearsonr 求 p，自由度按 n-2 处理、未扣
协变量数（k=2：age、sex）。两处实现已修正（df = n - k - 2）。本脚本复算
表 S2 相关的偏相关量，输出到 revision_v3（不覆盖既有权威文件）：

  (a) H2 全样本：MSS ~ accuracy 控制 age+sex
      → revision_v3/mss_accuracy_partial_seq{6,8}.csv
      （表 S2 H2 主行 / 图 S4 B 面板数值的可溯源 CSV；此前该数值仅在
       step27 作图时现算，无输出文件）
  (b) H2 非零子样本（accuracy>0；逐行复刻 step18 §C 定义）
      → revision_v3/h2_nonzero_accuracy.csv
  (c) H3 CBCL 偏相关复算（age+sex）→ revision_v3/mss_cbcl_partial_seq{6,8}.csv，
      并与 analysis_v2 版（step07 经 pingouin 路径生成，df 应已正确）逐格比对。

用法：python step31_h2_accuracy_partial.py
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import BAND_ORDER, CBCL_VARS, ANALYSIS_DIR
from utils import setup_logging, compute_partial_corr, fdr_correction

logger = setup_logging("step31_partial_df_fix")

RESULTS = ANALYSIS_DIR.parent
R3 = RESULTS / "revision_v3"
ARCH = RESULTS / "archive_superseded_20261120" / "analysis"

K_COVAR = 2  # age + sex


def covar_matrix(df: pd.DataFrame) -> np.ndarray:
    """与 step07/step18/step27 一致的协变量编码：age + sex dummy（M=1）。"""
    sex_dummy = (df["sex"].astype(str) == "M").astype(float)
    return np.column_stack([df["age"].to_numpy(float), sex_dummy.to_numpy(float)])


def h2_full(seq: str) -> pd.DataFrame:
    """(a) H2 全样本偏相关。"""
    mss = pd.read_csv(ANALYSIS_DIR / f"mss_per_subject_{seq}.csv")
    acc = pd.read_csv(ANALYSIS_DIR / f"seq_accuracy_{seq}.csv")
    mg = mss.merge(acc[["subject_id", "accuracy", "n_trials"]], on="subject_id", how="inner")
    rows = []
    for b in BAND_ORDER:
        col = f"mss_{b}"
        ok = mg[col].notna() & mg["accuracy"].notna() & mg["age"].notna()
        m = mg[ok]
        r, p = compute_partial_corr(m[col].to_numpy(float),
                                    m["accuracy"].to_numpy(float), covar_matrix(m))
        rows.append({"cohort": seq, "band": b, "n": int(ok.sum()),
                     "df": int(ok.sum()) - K_COVAR - 2, "r_partial": r, "p_value": p})
    out = pd.DataFrame(rows)
    _, adj = fdr_correction(out["p_value"].fillna(1.0).to_numpy())
    out["p_fdr"] = adj
    return out


def h2_nonzero(seq: str) -> list[dict]:
    """(b) H2 非零子样本（复刻 step18 §C：merge inner → accuracy>0 → dropna）。"""
    mss = pd.read_csv(ANALYSIS_DIR / f"mss_per_subject_{seq}.csv")
    acc = pd.read_csv(ANALYSIS_DIR / f"seq_accuracy_{seq}.csv")
    mg = mss.merge(acc[["subject_id", "accuracy", "n_trials"]], on="subject_id", how="inner")
    sub = mg[mg["accuracy"] > 0].dropna(subset=["age", "sex"])
    sub = sub.assign(sexnum=(sub["sex"] == "M").astype(float))
    rows = []
    for b in BAND_ORDER:
        s2 = sub.dropna(subset=[f"mss_{b}"])
        if len(s2) < 30:
            rows.append({"cohort": seq, "band": b, "n_nonzero": len(s2), "df": np.nan,
                         "r_partial": np.nan, "p": np.nan})
            continue
        r, p = compute_partial_corr(s2[f"mss_{b}"].to_numpy(float),
                                    s2["accuracy"].to_numpy(float),
                                    s2[["age", "sexnum"]].to_numpy(float))
        rows.append({"cohort": seq, "band": b, "n_nonzero": len(s2),
                     "df": int(len(s2)) - K_COVAR - 2, "r_partial": r, "p": p})
    return rows


def h3_cbcl(seq: str) -> pd.DataFrame:
    """(c) H3 CBCL 偏相关（与 step07.partial_corr_analysis 同定义）。"""
    df = pd.read_csv(ANALYSIS_DIR / f"mss_per_subject_{seq}.csv")
    rows = []
    for v in CBCL_VARS:
        if v not in df.columns:
            continue
        for b in BAND_ORDER:
            col = f"mss_{b}"
            mask = df[col].notna() & df[v].notna() & df["age"].notna()
            if mask.sum() < 10:
                continue
            m = df[mask]
            r, p = compute_partial_corr(m[col].to_numpy(float), m[v].to_numpy(float),
                                        covar_matrix(m))
            rows.append({"cbcl": v, "band": b, "n": int(mask.sum()),
                         "df": int(mask.sum()) - K_COVAR - 2, "r": r, "p_value": p})
    out = pd.DataFrame(rows)
    _, adj = fdr_correction(out["p_value"].fillna(1.0).to_numpy())
    out["p_fdr"] = adj
    return out


def main() -> None:
    R3.mkdir(parents=True, exist_ok=True)

    # (b) 两个 cohort 合成一张表（与 step18 输出结构一致，含 _info 行）
    nz_rows = []
    for seq in ("seq6", "seq8"):
        nz_rows.extend(h2_nonzero(seq))
        acc = pd.read_csv(ANALYSIS_DIR / f"seq_accuracy_{seq}.csv")
        nz = acc.loc[acc["accuracy"] > 0, "accuracy"]
        nz_rows.append({"cohort": seq, "band": "_info", "n_nonzero": len(nz), "df": np.nan,
                        "r_partial": float(nz.mean()), "p": float(nz.median())})
    tab = pd.DataFrame(nz_rows)
    for seq in ("seq6", "seq8"):
        msk = (tab["cohort"] == seq) & (tab["band"] != "_info")
        _, adj = fdr_correction(tab.loc[msk, "p"].fillna(1.0).to_numpy())
        tab.loc[msk, "p_fdr"] = adj
    tab.to_csv(R3 / "h2_nonzero_accuracy.csv", index=False)
    logger.info("[b] H2 nonzero（修正 df 后）:\n" + tab.to_string(index=False))

    for seq in ("seq6", "seq8"):
        # (a) H2 full
        full = h2_full(seq)
        full.to_csv(R3 / f"mss_accuracy_partial_{seq}.csv", index=False)
        logger.info(f"[a] H2 full {seq}（修正实现复算）:\n" + full.to_string(index=False))
        old = ARCH / f"mss_accuracy_partial_{seq}.csv"
        if old.is_file():
            od = pd.read_csv(old)
            logger.info(f"    [对照] 归档旧版（仅存于归档目录，未在用）:\n" + od.to_string(index=False))

        # (c) H3 复算 + 与 analysis_v2 比对（应≈0，证明旧值 df 已正确）
        new = h3_cbcl(seq)
        new.to_csv(R3 / f"mss_cbcl_partial_{seq}.csv", index=False)
        oldv = pd.read_csv(ANALYSIS_DIR / f"mss_cbcl_partial_{seq}.csv")
        cmp = new.merge(oldv, on=["cbcl", "band"], suffixes=("_new", "_old"))
        dr = (cmp["r_new"] - cmp["r_old"]).abs().max()
        dp = (cmp["p_value_new"] - cmp["p_value_old"]).abs().max()
        logger.info(f"[c] H3 {seq}: 与 analysis_v2 比对 max|Δr|={dr:.3g}, max|Δp|={dp:.3g} "
                    f"（≈0 则说明旧值经 pingouin 路径生成、df 已正确）")

    logger.info("done → results/revision_v3/")


if __name__ == "__main__":
    main()
