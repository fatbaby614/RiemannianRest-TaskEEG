# -*- coding: utf-8 -*-
r"""step28_eyes_interaction.py — 修订计划 5.3：眼状态 × 性别交互与暴露审计

输入
    results/revision0922/eyes_stratified_mss_{seq}.csv   逐被试（open/closed/pooled × 5 频段 + 时长/块数）
                                                          全量 380/532，corr 口径（正文眼睛段权威数据源）
    results/analysis_v2/mss_per_subject_{seq}.csv       age/sex

注意
    results/revision_v2/eyes_stratified_mss_*.csv 的 open/closed 列为坏值
    （逐人两条件差 ~0，仅 dur/pooled 列可用），不得用于本分析。

分析（对应修订计划 5.3 的四条缺口）
    1. 配对 MixedLM：mss ~ condition * sex + age（random intercept per subject）
       → condition 主效应 / sex 主效应 / condition×sex 交互，每 seq × 5 频段
    2. 时长审计：dur_open、dur_closed、closed 比例 closed/(open+closed)，
       按性别 Mann-Whitney（核对正文 90/190 s、p ≥ 0.13 的口径）
    3. closed 比例 vs pooled MSS：Spearman，每 seq × 5 频段
    4. 暴露校正后的性别效应：偏相关 sex–pooled MSS，
       对照 控制 age 与 控制 age+closed 比例
       （列名 r_adj_age / r_adj_age_prop：被偏相关控制的是 age / age+比例，
        相关变量是 sex 与 pooled MSS）

输出（results/revision0922/）
    eyes_interaction_mixedlm.csv      seq, band, n_subjects, 各效应 coef/p/q
    eyes_duration_audit.csv           seq, metric, 分组中位数, MW p, BH q
    eyes_closed_prop_corr.csv         seq, band, n, rho, p, q
    eyes_sex_exposure_adjusted.csv    seq, band, n, r/p (age), r/p (age+prop), q

用法
    python step28_eyes_interaction.py
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import setup_logging, fdr_correction, compute_partial_corr  # noqa: E402

REV_DIR = Path(os.environ.get(
    "HBN_REVISION_DIR", r"D:\TanHuangWork\HBN2\results\revision0922"))
ANALYSIS_DIR = Path(os.environ.get(
    "HBN_ANALYSIS_DIR", r"D:\TanHuangWork\HBN2\results\analysis_v2"))
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
SEQS = ["seq6", "seq8"]

logger = setup_logging("step28_eyes_interaction")


def load(seq: str) -> pd.DataFrame:
    eyes = pd.read_csv(REV_DIR / f"eyes_stratified_mss_{seq}.csv")
    main = pd.read_csv(ANALYSIS_DIR / f"mss_per_subject_{seq}.csv")[["subject_id", "age", "sex"]]
    m = eyes.merge(main, on="subject_id", how="left", validate="one_to_one")
    m["sex"] = m["sex"].astype(str).str.upper().str.strip()
    m = m[m["sex"].isin(["M", "F", "MALE", "FEMALE"])].copy()
    m["sex01"] = m["sex"].isin(["M", "MALE"]).astype(int)
    m["cond01"] = 0  # open；closed 行置 1（长表在 build_long 展开）
    m["closed_prop"] = m["dur_closed_s"] / (m["dur_open_s"] + m["dur_closed_s"])
    logger.info(f"{seq}: {len(m)} subjects, sex M/F = {m.sex01.sum()}/{(1 - m.sex01).sum()}, "
                f"closed_prop median = {m.closed_prop.median():.3f}")
    return m


def build_long(m: pd.DataFrame) -> pd.DataFrame:
    """宽表 → 配对长表：每被试两行（open / closed）。"""
    parts = []
    for cond, tag in [("open", 0), ("closed", 1)]:
        cols = {"subject_id": m["subject_id"], "age": m["age"],
                "sex01": m["sex01"], "cond01": tag}
        for b in BANDS:
            cols[f"mss_{b}"] = m[f"mss_{cond}_{b}"]
        parts.append(pd.DataFrame(cols))
    return pd.concat(parts, ignore_index=True)


def mixedlm_interaction(long: pd.DataFrame, seq: str) -> pd.DataFrame:
    """mss ~ cond01 * sex01 + age，random intercept per subject。"""
    import statsmodels.formula.api as smf
    rows = []
    for b in BANDS:
        d = long[["subject_id", "age", "sex01", "cond01", f"mss_{b}"]].dropna()
        d = d.rename(columns={f"mss_{b}": "mss"})
        row = {"seq": seq, "band": b, "n_subjects": int(d["subject_id"].nunique())}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                md = smf.mixedlm("mss ~ cond01 * sex01 + age", d,
                                 groups=d["subject_id"]).fit(reml=True, method="lbfgs")
            for term, key in [("cond01", "cond"), ("sex01", "sex"), ("cond01:sex01", "int")]:
                row[f"coef_{key}"] = float(md.params[term])
                row[f"p_{key}"] = float(md.pvalues[term])
        except Exception as exc:
            logger.warning(f"{seq} {b}: MixedLM failed ({exc})")
            for key in ("cond", "sex", "int"):
                row[f"coef_{key}"] = np.nan
                row[f"p_{key}"] = np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    for key in ("cond", "sex", "int"):
        out[f"q_{key}"] = np.nan
        pv = out[f"p_{key}"].to_numpy(float)
        ok = np.isfinite(pv)
        if ok.any():
            _, adj = fdr_correction(pv[ok])
            out.loc[ok, f"q_{key}"] = adj
    return out


def duration_audit(m: pd.DataFrame, seq: str) -> pd.DataFrame:
    """open / closed / closed 比例，按性别 Mann-Whitney。"""
    rows = []
    metrics = [("dur_open_s", "dur_open_s"),
               ("dur_closed_s", "dur_closed_s"),
               ("closed_prop", "closed_prop")]
    for label, col in metrics:
        x = m.loc[m.sex01 == 1, col].dropna().to_numpy(float)
        y = m.loc[m.sex01 == 0, col].dropna().to_numpy(float)
        if len(x) < 10 or len(y) < 10:
            p = np.nan
        else:
            p = float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)
        rows.append({"seq": seq, "metric": label,
                     "n_m": len(x), "n_f": len(y),
                     "median_m": float(np.median(x)) if len(x) else np.nan,
                     "median_f": float(np.median(y)) if len(y) else np.nan,
                     "min_all": float(m[col].min()), "max_all": float(m[col].max()),
                     "p_mw": p})
    out = pd.DataFrame(rows)
    pv = out["p_mw"].to_numpy(float)
    ok = np.isfinite(pv)
    out["q_mw"] = np.nan
    if ok.any():
        _, adj = fdr_correction(pv[ok])
        out.loc[ok, "q_mw"] = adj
    return out


def closed_prop_corr(m: pd.DataFrame, seq: str) -> pd.DataFrame:
    """closed 比例 vs pooled MSS：Spearman。"""
    rows = []
    for b in BANDS:
        x = m["closed_prop"]
        y = m[f"mss_pooled_{b}"]
        ok = x.notna() & y.notna()
        n = int(ok.sum())
        if n < 10:
            rho, p = np.nan, np.nan
        else:
            rho, p = stats.spearmanr(x[ok], y[ok])
        rows.append({"seq": seq, "band": b, "n": n, "rho": rho, "p": p})
    out = pd.DataFrame(rows)
    _, adj = fdr_correction(out["p"].fillna(1.0).to_numpy(float))
    out["q"] = adj
    return out


def sex_exposure_adjusted(m: pd.DataFrame, seq: str) -> pd.DataFrame:
    """pooled MSS × sex 偏相关：控制 age（对照）vs 控制 age + closed 比例。"""
    rows = []
    for b in BANDS:
        y = m[f"mss_pooled_{b}"]
        sex = m["sex01"].astype(float)
        age = m["age"].astype(float)
        prop = m["closed_prop"].astype(float)
        ok = y.notna() & age.notna() & prop.notna()
        n = int(ok.sum())
        if n < 10:
            r_a = p_a = r_b = p_b = np.nan
        else:
            r_a, p_a = compute_partial_corr(y[ok].to_numpy(), sex[ok].to_numpy(),
                                            np.column_stack([age[ok].to_numpy()]))
            r_b, p_b = compute_partial_corr(y[ok].to_numpy(), sex[ok].to_numpy(),
                                            np.column_stack([age[ok].to_numpy(),
                                                             prop[ok].to_numpy()]))
        rows.append({"seq": seq, "band": b, "n": n,
                     "r_adj_age": r_a, "p_adj_age": p_a,
                     "r_adj_age_prop": r_b, "p_adj_age_prop": p_b})
    out = pd.DataFrame(rows)
    for col_p, col_q in [("p_adj_age", "q_adj_age"),
                         ("p_adj_age_prop", "q_adj_age_prop")]:
        _, adj = fdr_correction(out[col_p].fillna(1.0).to_numpy(float))
        out[col_q] = adj
    return out


def main() -> None:
    lm_rows, dur_rows, prop_rows, sex_rows = [], [], [], []
    for seq in SEQS:
        p = REV_DIR / f"eyes_stratified_mss_{seq}.csv"
        if not p.exists():
            logger.warning(f"{seq}: {p.name} not found, skipped")
            continue
        m = load(seq)
        long = build_long(m)
        lm = mixedlm_interaction(long, seq)
        logger.info(f"\n{seq} MixedLM:\n" + lm.to_string(index=False))
        lm_rows.append(lm)
        dur = duration_audit(m, seq)
        logger.info(f"\n{seq} duration audit:\n" + dur.to_string(index=False))
        dur_rows.append(dur)
        pr = closed_prop_corr(m, seq)
        logger.info(f"\n{seq} closed-prop vs pooled MSS:\n" + pr.to_string(index=False))
        prop_rows.append(pr)
        sx = sex_exposure_adjusted(m, seq)
        logger.info(f"\n{seq} sex effect adjusted:\n" + sx.to_string(index=False))
        sex_rows.append(sx)

    if not lm_rows:
        logger.error("no input found, nothing written")
        return
    outs = {
        "eyes_interaction_mixedlm.csv": pd.concat(lm_rows, ignore_index=True),
        "eyes_duration_audit.csv": pd.concat(dur_rows, ignore_index=True),
        "eyes_closed_prop_corr.csv": pd.concat(prop_rows, ignore_index=True),
        "eyes_sex_exposure_adjusted.csv": pd.concat(sex_rows, ignore_index=True),
    }
    for name, df in outs.items():
        fp = REV_DIR / name
        df.to_csv(fp, index=False)
        logger.info(f"saved {fp}")


if __name__ == "__main__":
    main()
