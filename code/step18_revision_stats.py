# -*- coding: utf-8 -*-
r"""
step18_revision_stats.py — 回应 2026-09-22 审稿意见的稳健性分析（CSV 级）

覆盖意见：
  - 意见4 (H2 地板效应)：accuracy>0 非零子样本的 MSS×accuracy 偏相关
  - 意见7 (性别差异稳健性)：中位数差 + bootstrap 95% CI、去极端值(IQR围栏)重跑、
    男女样本平衡性表、hemisphere×sex 交互的混合模型直接检验（regional seq6）
  - 意见10 (分布假设)：偏度/峰度、Blom 正态分数变换后重跑 GAM/性别差异/CBCL 偏相关、
    BF10 先验敏感性（rval = 0.3 / 0.5 / 0.707）

输入：results/analysis/*.csv
输出：results/revision0922/*.csv
用法：python step18_revision_stats.py
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import statsmodels.formula.api as smf
from statsmodels.gam.api import GLMGam, BSplines

from config import ANALYSIS_DIR as _CFG_ANALYSIS_DIR  # noqa: F401
ANALYSIS_DIR = _CFG_ANALYSIS_DIR  # 支持环境变量 HBN_ANALYSIS_DIR（审稿第二轮重算）
OUT_DIR = Path(os.environ.get(
    "HBN_REVISION_DIR", str(CODE_DIR.parent / "results" / "revision0922")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
CBCL = ["p_factor", "attention", "internalizing", "externalizing"]
N_PERM = 5000
N_BOOT = 2000
RS = np.random.RandomState(42)


def log(msg: str) -> None:
    print(msg, flush=True)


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


def perm_median_diff_p(a: np.ndarray, b: np.ndarray, n_perm: int = N_PERM) -> float:
    """two-sided permutation p for median(A)-median(B)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    obs = np.median(a) - np.median(b)
    pool = np.concatenate([a, b])
    na = len(a)
    cnt = 0
    rs = np.random.RandomState(42)
    for _ in range(n_perm):
        rs.shuffle(pool)
        d = np.median(pool[:na]) - np.median(pool[na:])
        if abs(d) >= abs(obs) - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def boot_median_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOT) -> tuple:
    a = np.asarray(a, float); b = np.asarray(b, float)
    rs = np.random.RandomState(43)
    ds = np.empty(n_boot)
    for k in range(n_boot):
        da = a[rs.randint(0, len(a), len(a))]
        db = b[rs.randint(0, len(b), len(b))]
        ds[k] = np.median(da) - np.median(db)
    return (np.median(a) - np.median(b),
            float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5)))


def boxcox_blom(x: np.ndarray) -> np.ndarray:
    """Blom rank-based inverse normal (van der Waerden) scores; NaN preserved."""
    x = np.asarray(x, float)
    r = sps.rankdata(x, method="average", nan_policy="omit")
    # rankdata returns ranks for finite values; recompute aligned
    ranks = np.full(len(x), np.nan)
    finite = ~np.isnan(x)
    ranks[finite] = sps.rankdata(x[finite], method="average")
    n = int(finite.sum())
    return sps.norm.ppf((ranks - 0.375) / (n + 0.25))


def partial_corr(y, x, covars: pd.DataFrame) -> tuple:
    """partial correlation of y,x controlling covars (residual method).

    p 值按偏相关自由度 t 分布：df = n - k - 2（k = 协变量数）。
    修订（2026-12-09，执行清单 2.2）：旧版直接 pearsonr（df = n-2，未扣 k）。
    """
    import statsmodels.api as sm
    Xc = sm.add_constant(covars.astype(float).values)
    ry = sm.OLS(np.asarray(y, float), Xc).fit().resid
    rx = sm.OLS(np.asarray(x, float), Xc).fit().resid
    r = float(np.corrcoef(ry, rx)[0, 1])
    dfree = len(ry) - Xc.shape[1] - 1  # n - (k+1) - 1 = n - k - 2
    if not np.isfinite(r) or dfree <= 0:
        return r, float("nan")
    t = r * np.sqrt(dfree / (1.0 - r * r))
    p = float(2.0 * sps.t.sf(abs(t), dfree))
    return r, p


# ════════════════════════════════════════════════════════════════════
# A) 性别差异稳健性（意见7）
# ════════════════════════════════════════════════════════════════════
def sex_robustness():
    rows_bal, rows = [], []
    for seq in ["seq6", "seq8"]:
        df = pd.read_csv(ANALYSIS_DIR / f"mss_per_subject_{seq}.csv")
        m = df[df["sex"] == "M"]; f = df[df["sex"] == "F"]
        t_age = sps.ttest_ind(m["age"], f["age"], equal_var=False)
        rows_bal.append({
            "cohort": seq, "n_total": len(df), "n_male": len(m), "n_female": len(f),
            "age_mean_male": m["age"].mean(), "age_sd_male": m["age"].std(),
            "age_mean_female": f["age"].mean(), "age_sd_female": f["age"].std(),
            "age_ttest_p": float(t_age.pvalue),
            "age_range_male": f"{m['age'].min():.1f}-{m['age'].max():.1f}",
            "age_range_female": f"{f['age'].min():.1f}-{f['age'].max():.1f}",
        })
        for b in BANDS:
            col = f"mss_{b}"
            a_m = m[col].dropna().values; a_f = f[col].dropna().values
            # IQR fences computed on pooled sample (band-wise)
            pool = np.concatenate([a_m, a_f])
            q1, q3 = np.percentile(pool, [25, 75]); iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            tm = a_m[(a_m >= lo) & (a_m <= hi)]; tf = a_f[(a_f >= lo) & (a_f <= hi)]
            diff, ci_lo, ci_hi = boot_median_diff_ci(a_m, a_f)
            p_perm = perm_median_diff_p(a_m, a_f)
            diff_t, ci_lo_t, ci_hi_t = boot_median_diff_ci(tm, tf)
            p_t = perm_median_diff_p(tm, tf)
            # Cliff's delta
            gt = (a_m[:, None] > a_f[None, :]).sum(); lt = (a_m[:, None] < a_f[None, :]).sum()
            cliff = (gt - lt) / (len(a_m) * len(a_f))
            rows.append({
                "cohort": seq, "band": b,
                "median_male": float(np.median(a_m)), "median_female": float(np.median(a_f)),
                "median_diff": float(diff), "boot_ci_lo": ci_lo, "boot_ci_hi": ci_hi,
                "p_perm": p_perm, "cliffs_delta": float(cliff),
                "n_excl_trim": int((len(a_m) + len(a_f)) - (len(tm) + len(tf))),
                "median_diff_trim": float(diff_t), "boot_ci_lo_trim": ci_lo_t,
                "boot_ci_hi_trim": ci_hi_t, "p_perm_trim": p_t,
            })
    bal = pd.DataFrame(rows_bal)
    bal.to_csv(OUT_DIR / "sex_balance_table.csv", index=False)
    tab = pd.DataFrame(rows)
    tab["p_fdr"] = np.nan
    for seq in ["seq6", "seq8"]:
        msk = tab["cohort"] == seq
        tab.loc[msk, "p_fdr"] = fdr_bh(tab.loc[msk, "p_perm"].values)
        msk_t = msk  # trimmed family = same 5 bands
        tab.loc[msk_t, "p_fdr_trim"] = fdr_bh(tab.loc[msk_t, "p_perm_trim"].values)
    tab.to_csv(OUT_DIR / "sex_robustness.csv", index=False)
    log("[A] sex robustness done\n" + tab[["cohort", "band", "median_diff", "boot_ci_lo",
        "boot_ci_hi", "p_perm", "p_fdr", "p_perm_trim", "p_fdr_trim"]].to_string(index=False))
    log("[A] balance table:\n" + bal.to_string(index=False))


# ════════════════════════════════════════════════════════════════════
# B) hemisphere × sex 交互（意见7，regional seq6）
# ════════════════════════════════════════════════════════════════════
def hemisphere_sex_interaction():
    df = pd.read_csv(ANALYSIS_DIR / "regional_mss_seq6.csv")
    hem = df[df["roi"].isin(["left_hemisphere", "right_hemisphere"])].copy()
    hem["ln_mss"] = np.log(hem["mss_regional"] + 1e-6)
    rows = []
    for b in BANDS:
        sub = hem[hem["band"] == b].copy()
        sub["hem"] = (sub["roi"] == "left_hemisphere").astype(int)
        sub["sexF"] = (sub["sex"] == "F").astype(int)
        try:
            md = smf.mixedlm("ln_mss ~ sexF * hem + age", sub, groups=sub["subject_id"]).fit()
            est = md.params["sexF:hem"]; p = md.pvalues["sexF:hem"]
        except Exception as e:
            est, p = np.nan, np.nan
            log(f"  mixedlm failed {b}: {e}")
        # lateralization score (ln left - ln right), sex comparison
        w = sub.pivot_table(index="subject_id", columns="hem", values="ln_mss")
        w = w.dropna()
        sexes = sub.groupby("subject_id")["sex"].first().reindex(w.index)
        lat = (w[1] - w[0]).values
        lat_m = lat[sexes.values == "M"]; lat_f = lat[sexes.values == "F"]
        U, p_lat = sps.mannwhitneyu(lat_m, lat_f, alternative="two-sided")
        rows.append({"band": b, "interaction_est": est, "interaction_p": p,
                     "lat_median_male": float(np.median(lat_m)),
                     "lat_median_female": float(np.median(lat_f)),
                     "p_lat_mwu": float(p_lat)})
    tab = pd.DataFrame(rows)
    tab["interaction_p_fdr"] = fdr_bh(tab["interaction_p"].fillna(1.0).values)
    tab.to_csv(OUT_DIR / "hemisphere_sex_interaction_seq6.csv", index=False)
    log("[B] hemisphere x sex interaction:\n" + tab.to_string(index=False))


# ════════════════════════════════════════════════════════════════════
# C) H2 非零子样本（意见4）
# ════════════════════════════════════════════════════════════════════
def h2_nonzero():
    rows = []
    for seq in ["seq6", "seq8"]:
        mss = pd.read_csv(ANALYSIS_DIR / f"mss_per_subject_{seq}.csv")
        acc = pd.read_csv(ANALYSIS_DIR / f"seq_accuracy_{seq}.csv")
        mg = mss.merge(acc[["subject_id", "accuracy", "n_trials"]], on="subject_id", how="inner")
        full_n = len(mg)
        sub = mg[mg["accuracy"] > 0].dropna(subset=["age", "sex"])
        sub = sub.assign(sexnum=(sub["sex"] == "M").astype(float))
        log(f"[C] {seq}: merged n={full_n}, nonzero-accuracy n={len(sub)} "
            f"(trials dist: {acc['n_trials'].value_counts().to_dict()})")
        for b in BANDS:
            s2 = sub.dropna(subset=[f"mss_{b}"])
            if len(s2) < 30:
                rows.append({"cohort": seq, "band": b, "n_nonzero": len(s2),
                             "r_partial": np.nan, "p": np.nan, "p_fdr": np.nan})
                continue
            r, p = partial_corr(s2[f"mss_{b}"], s2["accuracy"],
                                s2[["age", "sexnum"]].reset_index(drop=True))
            rows.append({"cohort": seq, "band": b, "n_nonzero": len(s2),
                         "r_partial": r, "p": p, "p_fdr": np.nan})
        # also report accuracy distribution info
        nz = sub["accuracy"]
        rows.append({"cohort": seq, "band": "_info", "n_nonzero": len(sub),
                     "r_partial": float(nz.mean()) if len(nz) else np.nan,
                     "p": float(nz.median()) if len(nz) else np.nan, "p_fdr": np.nan})
    tab = pd.DataFrame(rows)
    for seq in ["seq6", "seq8"]:
        msk = (tab["cohort"] == seq) & (tab["band"] != "_info")
        tab.loc[msk, "p_fdr"] = fdr_bh(tab.loc[msk, "p"].fillna(1.0).values)
    tab.to_csv(OUT_DIR / "h2_nonzero_accuracy.csv", index=False)
    log("[C] H2 nonzero:\n" + tab.to_string(index=False))


# ════════════════════════════════════════════════════════════════════
# D) 分布与转换稳健性（意见10）+ BF 先验敏感性
# ════════════════════════════════════════════════════════════════════
def gam_p_age(x_age: np.ndarray, y: np.ndarray) -> float:
    """P-value for MSS~age GAM via the SAME fit_gam() as the original pipeline (step07):
    GLMGam with BSplines(df=5, degree=3, include_intercept=True), alpha=0.05,
    y centered, joint F-test on all smooth coefficients (H0: no age effect)."""
    from utils import fit_gam
    m = ~(np.isnan(x_age) | np.isnan(y))
    _, p, _, _ = fit_gam(y[m], x_age[m])
    return float(p)


def distribution_robustness():
    import pingouin as pg
    rows_desc, rows_test, rows_bf = [], [], []
    for seq in ["seq6", "seq8"]:
        df = pd.read_csv(ANALYSIS_DIR / f"mss_per_subject_{seq}.csv")
        df["sexF"] = (df["sex"] == "F").astype(float)
        for b in BANDS:
            col = f"mss_{b}"
            ok = df[col].notna().values
            x = df.loc[ok, col].values
            age = df.loc[ok, "age"].values
            ns_all = boxcox_blom(df[col].values)   # aligned to df rows, NaN preserved
            ns = ns_all[ok]
            rows_desc.append({"cohort": seq, "band": b, "n": int(ok.sum()),
                              "skewness": float(sps.skew(x)), "kurtosis": float(sps.kurtosis(x)),
                              "zero_or_neg_frac": float((x <= 0).mean())})
            # (1) age GAM: raw vs normal-scored
            p_raw = gam_p_age(age, x)
            p_ns = gam_p_age(age, ns)
            # (2) sex median-diff permutation: raw vs ns
            m_ok = ok & (df["sex"] == "M").values
            f_ok = ok & (df["sex"] == "F").values
            p_sex_raw = perm_median_diff_p(df.loc[m_ok, col].values, df.loc[f_ok, col].values)
            p_sex_ns = perm_median_diff_p(ns_all[m_ok], ns_all[f_ok])
            # (3) CBCL partial corr: raw MSS vs normal-scored MSS
            for cb in CBCL:
                s = df[[col, cb, "age", "sexF"]].dropna()
                if len(s) < 30:
                    continue
                r1, p1 = partial_corr(s[col], s[cb], s[["age", "sexF"]])
                mss_ns = boxcox_blom(s[col].values)
                r2, p2 = partial_corr(mss_ns, s[cb].values, s[["age", "sexF"]])
                rows_test.append({"cohort": seq, "band": b, "family": f"cbcl_{cb}",
                                  "r_raw": r1, "p_raw": p1, "r_ns": r2, "p_ns": p2})
            rows_test.append({"cohort": seq, "band": b, "family": "age_gam",
                              "r_raw": np.nan, "p_raw": p_raw, "r_ns": np.nan, "p_ns": p_ns})
            rows_test.append({"cohort": seq, "band": b, "family": "sex_median_perm",
                              "r_raw": np.nan, "p_raw": p_sex_raw, "r_ns": np.nan, "p_ns": p_sex_ns})
            # (4) BF prior sensitivity for age-MSS Pearson r (H1):
            #     Wetzels & Wagenmakers Jeffreys prior + Ly stretched-Bathe with kappa in {0.5,1,2}
            r_obs = float(sps.pearsonr(age, x)[0])
            n_eff = int(len(age))
            specs = [("wetzels", np.nan), ("ly", 0.5), ("ly", 1.0), ("ly", 2.0)]
            for m_name, kappa in specs:
                try:
                    if m_name == "wetzels":
                        bf10 = pg.bayesfactor_pearson(r=r_obs, n=n_eff, method="wetzels")
                    else:
                        bf10 = pg.bayesfactor_pearson(r=r_obs, n=n_eff, method="ly", kappa=kappa)
                    rows_bf.append({"cohort": seq, "band": b, "prior_method": m_name,
                                    "kappa": kappa, "bf10": float(bf10),
                                    "pearson_r": r_obs, "n": n_eff})
                except Exception as e:
                    log(f"  BF fail {seq} {b} {m_name} {kappa}: {e}")
    desc = pd.DataFrame(rows_desc)
    desc.to_csv(OUT_DIR / "mss_distribution_summary.csv", index=False)
    tab = pd.DataFrame(rows_test)
    for fam in tab["family"].unique():
        for seq in ["seq6", "seq8"]:
            msk = (tab["family"] == fam) & (tab["cohort"] == seq)
            tab.loc[msk, "q_raw"] = fdr_bh(tab.loc[msk, "p_raw"].fillna(1.0).values)
            tab.loc[msk, "q_ns"] = fdr_bh(tab.loc[msk, "p_ns"].fillna(1.0).values)
    tab.to_csv(OUT_DIR / "transform_robustness.csv", index=False)
    bf = pd.DataFrame(rows_bf)
    bf.to_csv(OUT_DIR / "bf_prior_sensitivity_age.csv", index=False)
    log("[D] distribution summary:\n" + desc.to_string(index=False))
    log("[D] transform robustness (age & sex rows):\n" +
        tab[tab["family"].isin(["age_gam", "sex_median_perm"])].to_string(index=False))
    log("[D] BF sensitivity:\n" + bf.to_string(index=False))


if __name__ == "__main__":
    sex_robustness()
    hemisphere_sex_interaction()
    h2_nonzero()
    distribution_robustness()
    log("ALL DONE -> " + str(OUT_DIR))
