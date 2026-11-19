# -*- coding: utf-8 -*-
r"""step26_n1_diagnostics.py — 审稿第二轮 N1 诊断（谱 / 收缩 / 功率混杂 / 口径敏感性）

回答审稿 N1 的 5 项要求：
  N1.1 真实谱诊断：各频带 λmax / λmin / 中位特征值 / κ 分布，
       Ledoit–Wolf 收缩强度分布，并说明数据单位。
  N1.2 MSS 是否被总尺度驱动：分频带计算 MSS 与 |log(tr(C_task)/tr(C_rest))|
       的 Spearman 相关。
  N1.3 尺度无关敏感性：trace 归一化 / 相关矩阵下重算 MSS 与 MDC。
  N1.4 地板敏感性：地板 ∈ {1e-6, 1e-7, 1e-8}（原管线单位 V²）下
       重跑主分析的关键统计。
  N1.5 统一全文的 κ 口径。

输入：data/features_nofloor/*.npz（无地板的真实协方差，μV²）
输出：results/analysis_v2/
    n1_spectrum_by_band.csv        各口径 × 频带的 λ/κ 分布
    n1_lw_shrinkage.csv            Ledoit–Wolf 收缩强度分布
    n1_power_confound.csv          MSS ~ |log trace 比| 相关（各口径）
    n1_floor_sensitivity.csv       地板敏感性（1e-6/1e-7/1e-8 + 无地板）
    n1_flavor_comparison.csv       四口径下 α 性别差异对比
    n1_summary.json                供正文引用的关键数字

用法：
    python step26_n1_diagnostics.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import (BAND_ORDER, REST_TASK, SEQ6_TASK, SEQ8_TASK,
                    ANALYSIS_DIR, MATRIX_FLAVOR, REL_FLOOR)
from utils import (setup_logging, affine_invariant_distance,
                    affine_invariant_distance_batch, apply_flavor)

logger = setup_logging("step26_n1_diagnostics")
OUT = ANALYSIS_DIR
OUT.mkdir(parents=True, exist_ok=True)

FEATURE_DIR = Path(os.environ.get(
    "HBN_FEATURE_DIR", r"D:\TanHuangWork\HBN2\data\features_nofloor"))
P = 128


# ── 数据装载 ─────────────────────────────────────────────────────────
def load_task(task: str) -> tuple[np.ndarray, np.ndarray]:
    """合并各 release 的 covmats（μV²）与 subject_ids。"""
    import glob
    files = sorted(glob.glob(str(FEATURE_DIR / f"{task}_features_R*.npz")))
    covs, sids = [], []
    for fp in files:
        d = np.load(fp, allow_pickle=True)
        covs.append(d["covmats"])
        sids += [str(s) for s in d["subject_ids"]]
    return np.concatenate(covs, 0), np.array(sids)


def legacy_floor(cov_v2: np.ndarray, eps_v2: float) -> np.ndarray:
    """原管线地板：λmin → 恰好 2·eps（单位 V²）。cov_v2 为 V² 单位矩阵。"""
    C = 0.5 * (cov_v2 + np.swapaxes(cov_v2, -1, -2))
    e = np.linalg.eigvalsh(C)
    need = e.min(axis=-1) <= eps_v2
    shift = np.where(need, 2 * eps_v2 - e.min(axis=-1), 0.0)
    C = C + shift[..., None, None] * np.eye(C.shape[-1])
    return 0.5 * (C + np.swapaxes(C, -1, -2))


def to_corr(C: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.clip(np.diagonal(C, axis1=-2, axis2=-1), 1e-300, None))
    return 0.5 * (C / d[..., :, None] / d[..., None, :])


def to_tracenorm(C: np.ndarray) -> np.ndarray:
    t = np.trace(C, axis1=-2, axis2=-1)
    return C * (C.shape[-1] / t)[..., None, None]


def bh_fdr(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    adj = p[o] * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty_like(adj)
    out[o] = np.clip(adj, 0, 1)
    return out


# ── N1.1 谱诊断 + N1.2 功率混杂 ──────────────────────────────────────
def spectrum_and_power(rest, tasks, sex_of):
    spec_rows, power_rows = [], []
    flavors = ["legacy", "nofloor", "tracenorm", "corr"]
    for label, task in tasks.items():
        rest_c, rest_s = rest
        task_c, task_s = task
        common = np.intersect1d(rest_s, task_s)
        ir = {s: i for i, s in enumerate(rest_s)}
        it = {s: i for i, s in enumerate(task_s)}
        ridx = np.array([ir[s] for s in common])
        tidx = np.array([it[s] for s in common])
        sex = sex_of[label]

        for flavor in flavors:
            for bi, band in enumerate(BAND_ORDER):
                R = rest_c[ridx, bi]
                T = task_c[tidx, bi]
                if flavor == "legacy":
                    Rf = legacy_floor(R / 1e12, 1e-7)
                    Tf = legacy_floor(T / 1e12, 1e-7)
                elif flavor == "nofloor":
                    Rf, Tf = R, T
                elif flavor == "tracenorm":
                    Rf, Tf = to_tracenorm(R), to_tracenorm(T)
                else:
                    Rf, Tf = to_corr(R), to_corr(T)

                er = np.linalg.eigvalsh(Rf)
                et = np.linalg.eigvalsh(Tf)
                kap = er[:, -1] / np.maximum(er[:, 0], 1e-300)
                spec_rows.append({
                    "seq": label, "flavor": flavor, "band": band, "n": len(common),
                    "lmin_med": float(np.median(er[:, 0])),
                    "lmin_q1": float(np.percentile(er[:, 0], 25)),
                    "lmax_med": float(np.median(er[:, -1])),
                    "lmax_q1": float(np.percentile(er[:, -1], 25)),
                    "eig_med_med": float(np.median(np.median(er, axis=1))),
                    "kappa_med": float(np.median(kap)),
                    "kappa_q1": float(np.percentile(kap, 25)),
                    "kappa_q3": float(np.percentile(kap, 75)),
                    "kappa_max": float(kap.max()),
                    "trace_med": float(np.median(np.trace(Rf, axis1=-2, axis2=-1))),
                })

                # N1.2 功率混杂
                mss = affine_invariant_distance_batch(Rf, Tf)
                tr_r = np.trace(Rf, axis1=-2, axis2=-1)
                tr_t = np.trace(Tf, axis1=-2, axis2=-1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ltr = np.abs(np.log(np.where(tr_r > 0, tr_t, np.nan) /
                                        np.where(tr_r > 0, tr_r, np.nan)))
                ok = np.isfinite(mss) & np.isfinite(ltr)
                rho = stats.spearmanr(mss[ok], ltr[ok]).statistic if ok.sum() > 20 else np.nan
                power_rows.append({
                    "seq": label, "flavor": flavor, "band": band, "n": int(ok.sum()),
                    "mss_med": float(np.nanmedian(mss)),
                    "mss_iqr": float(np.nanpercentile(mss, 75) - np.nanpercentile(mss, 25)),
                    "abs_log_tr_ratio_med": float(np.nanmedian(ltr)),
                    "spearman_mss_vs_logtr": float(rho),
                    "power_ratio_only_mss_med": float(np.nanmedian(
                        np.sqrt(P) * ltr[ok])),
                })
    return pd.DataFrame(spec_rows), pd.DataFrame(power_rows)


# ── N1.4 地板敏感性 ──────────────────────────────────────────────────
def floor_sensitivity(rest, tasks, sex_of):
    """地板 ∈ {1e-6, 1e-7, 1e-8}（V²）+ 无地板：关键统计。"""
    rows = []
    for label, task in tasks.items():
        rest_c, rest_s = rest
        task_c, task_s = task
        common = np.intersect1d(rest_s, task_s)
        ir = {s: i for i, s in enumerate(rest_s)}
        it = {s: i for i, s in enumerate(task_s)}
        ridx = np.array([ir[s] for s in common])
        tidx = np.array([it[s] for s in common])
        sex = sex_of[label]

        for eps in (1e-6, 1e-7, 1e-8, None):
            tag = "nofloor" if eps is None else f"floor{eps:g}"
            for bi, band in enumerate(BAND_ORDER):
                R = rest_c[ridx, bi]
                T = task_c[tidx, bi]
                if eps is None:
                    Rf, Tf = R, T
                else:
                    Rf = legacy_floor(R / 1e12, eps)
                    Tf = legacy_floor(T / 1e12, eps)
                mss = affine_invariant_distance_batch(Rf, Tf)
                ltr = np.abs(np.log(
                    np.trace(Tf, axis1=-2, axis2=-1) /
                    np.trace(Rf, axis1=-2, axis2=-1)))
                m = sex == "M"
                f = sex == "F"
                xm, xf = mss[m], mss[f]
                u, p = stats.mannwhitneyu(xm, xf, alternative="two-sided")
                er = np.linalg.eigvalsh(Rf)
                rows.append({
                    "seq": label, "floor": tag, "band": band, "n": len(common),
                    "mss_med": float(np.median(mss)),
                    "kappa_med": float(np.median(er[:, -1] / np.maximum(er[:, 0], 1e-300))),
                    "spearman_mss_vs_logtr": float(stats.spearmanr(mss, ltr).statistic),
                    "sex_p": float(p),
                    "sex_cliff_delta": float(2 * u / (len(xm) * len(xf)) - 1),
                    "med_m": float(np.median(xm)), "med_f": float(np.median(xf)),
                })
    df = pd.DataFrame(rows)
    df["sex_p_fdr"] = np.nan
    for (lab, fl), grp in df.groupby(["seq", "floor"]):
        df.loc[grp.index, "sex_p_fdr"] = bh_fdr(grp["sex_p"].values)
    return df


# ── N1.3 口径对比（α 性别差异）────────────────────────────────────────
def flavor_comparison(rest, tasks, sex_of):
    rows = []
    for label, task in tasks.items():
        rest_c, rest_s = rest
        task_c, task_s = task
        common = np.intersect1d(rest_s, task_s)
        ir = {s: i for i, s in enumerate(rest_s)}
        it = {s: i for i, s in enumerate(task_s)}
        ridx = np.array([ir[s] for s in common])
        tidx = np.array([it[s] for s in common])
        sex = sex_of[label]
        for flavor in ("legacy", "nofloor", "tracenorm", "corr"):
            for bi, band in enumerate(BAND_ORDER):
                R = rest_c[ridx, bi]
                T = task_c[tidx, bi]
                if flavor == "legacy":
                    Rf = legacy_floor(R / 1e12, 1e-7)
                    Tf = legacy_floor(T / 1e12, 1e-7)
                elif flavor == "nofloor":
                    Rf, Tf = R, T
                elif flavor == "tracenorm":
                    Rf, Tf = to_tracenorm(R), to_tracenorm(T)
                else:
                    Rf, Tf = to_corr(R), to_corr(T)
                mss = affine_invariant_distance_batch(Rf, Tf)
                m, f = sex == "M", sex == "F"
                xm, xf = mss[m], mss[f]
                u, p = stats.mannwhitneyu(xm, xf, alternative="two-sided")
                # Cliff's delta + bootstrap CI
                rng = np.random.default_rng(20261102)
                deltas = []
                for _ in range(2000):
                    am = rng.choice(xm, len(xm), replace=True)
                    af = rng.choice(xf, len(xf), replace=True)
                    deltas.append(2 * stats.mannwhitneyu(am, af, alternative="two-sided").statistic
                                  / (len(am) * len(af)) - 1)
                lo, hi = np.percentile(deltas, [2.5, 97.5])
                rows.append({"seq": label, "flavor": flavor, "band": band,
                             "n_m": int(m.sum()), "n_f": int(f.sum()),
                             "mss_med": float(np.median(mss)),
                             "med_m": float(np.median(xm)), "med_f": float(np.median(xf)),
                             "sex_p": float(p),
                             "cliff_delta": float(2 * u / (len(xm) * len(xf)) - 1),
                             "cliff_ci_low": float(lo), "cliff_ci_high": float(hi)})
    df = pd.DataFrame(rows)
    df["sex_p_fdr"] = np.nan
    for (lab, fl), grp in df.groupby(["seq", "flavor"]):
        df.loc[grp.index, "sex_p_fdr"] = bh_fdr(grp["sex_p"].values)
    return df


# ── N1.1 收缩强度 ────────────────────────────────────────────────────
def main():
    t0 = time.time()
    logger.info(f"FEATURE_DIR = {FEATURE_DIR}")
    logger.info(f"输出目录 = {OUT}")

    rest_c, rest_s = load_task(REST_TASK)
    tasks = {}
    for label, task in (("seq6", SEQ6_TASK), ("seq8", SEQ8_TASK)):
        tasks[label] = load_task(task)
    logger.info(f"RestingState n={len(rest_s)}")

    # 性别（来自 features npz 的 sexes 字段）
    sex_all = {}
    import glob
    sx = []
    for fp in sorted(glob.glob(str(FEATURE_DIR / "RestingState_features_R*.npz"))):
        d = np.load(fp, allow_pickle=True)
        sx.append(d["sexes"])
    sex_all = np.array([str(s).strip().upper() for s in np.concatenate(sx, 0)])
    sex_map = {s: sex_all[i] for i, s in enumerate(rest_s)}

    sex_of = {}
    for label, (covs, sids) in tasks.items():
        common = np.intersect1d(rest_s, sids)
        sex_of[label] = np.array([sex_map[s] for s in common])

    # N1.1 谱 + N1.2 功率混杂
    spec, power = spectrum_and_power((rest_c, rest_s), tasks, sex_of)
    spec.to_csv(OUT / "n1_spectrum_by_band.csv", index=False)
    power.to_csv(OUT / "n1_power_confound.csv", index=False)
    logger.info("→ n1_spectrum_by_band.csv, n1_power_confound.csv")

    # N1.4 地板敏感性
    fl = floor_sensitivity((rest_c, rest_s), tasks, sex_of)
    fl.to_csv(OUT / "n1_floor_sensitivity.csv", index=False)
    logger.info("→ n1_floor_sensitivity.csv")

    # N1.3 口径对比
    fc = flavor_comparison((rest_c, rest_s), tasks, sex_of)
    fc.to_csv(OUT / "n1_flavor_comparison.csv", index=False)
    logger.info("→ n1_flavor_comparison.csv")

    # LW 收缩强度
    lw_rows = []
    import glob
    for task in (REST_TASK, SEQ6_TASK, SEQ8_TASK):
        vals = []
        for fp in sorted(glob.glob(str(FEATURE_DIR / f"{task}_features_R*.npz"))):
            d = np.load(fp, allow_pickle=True)
            if "lw_shrinkage" in d.files:
                vals.append(d["lw_shrinkage"])
        if not vals:
            continue
        V = np.concatenate(vals, 0)
        for bi, band in enumerate(BAND_ORDER):
            v = V[:, bi]
            lw_rows.append({"task": task, "band": band, "n": len(v),
                            "lw_median": float(np.median(v)),
                            "lw_q1": float(np.percentile(v, 25)),
                            "lw_q3": float(np.percentile(v, 75)),
                            "lw_min": float(v.min()), "lw_max": float(v.max())})
    pd.DataFrame(lw_rows).to_csv(OUT / "n1_lw_shrinkage.csv", index=False)
    logger.info("→ n1_lw_shrinkage.csv")

    # 关键数字汇总
    summary = {
        "matrix_flavor_main": MATRIX_FLAVOR,
        "rel_floor": REL_FLOOR,
        "units": "features_nofloor 为 μV²（= V² × 1e12）；legacy 地板口径按 V² 施加",
        "n_resting": int(len(rest_s)),
        "power_confound_spearman": {
            f"{r['seq']}/{r['flavor']}/{r['band']}": round(float(r["spearman_mss_vs_logtr"]), 4)
            for _, r in power.iterrows()
        },
        "alpha_sex_by_flavor": {
            f"{r['seq']}/{r['flavor']}": {"p": round(float(r["sex_p"]), 6),
                                          "q": round(float(r["sex_p_fdr"]), 6),
                                          "cliff_delta": round(float(r["cliff_delta"]), 4)}
            for _, r in fc[fc["band"] == "alpha"].iterrows()
        },
    }
    (OUT / "n1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    logger.info(f"→ n1_summary.json  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
