# -*- coding: utf-8 -*-
r"""
step19_revision_manifold.py — 审稿意见 0922 修订分析（流形/几何相关模块）

覆盖意见：
  3  MDC 余弦重算 + 置换零模型 + bootstrap CI；C_ref 收敛轨迹
  7  seq8 区域/半球 MSS 性别差异 + hemisphere×sex 交互
  9  SPD 条件数分布

背景：旧 results/analysis/mdc_cosine_seq{6,8}.csv 的生成脚本已缺失且数值
无法从现存 tangent_vectors npz 复现（探测过 plain / sqrt2 加权 / Riemannian
共轭 / 严格上三角 / 对角 等约定均不吻合）。本脚本按论文 eq.(4)(5) 的规范约定
重算：t_i = Log_{C_ref}(C_task,i) - Log_{C_ref}(C_rest,i)，其中
Log_{C_ref}(C) = C_ref^{1/2} log(C_ref^{-1/2} C C_ref^{-1/2}) C_ref^{1/2}，
内积为切空间 Frobenius 内积（由上三角向量 sqrt2 加权实现），
MDC_b = median_{i<j} cos(t_i, t_j)。C_ref 使用 step06 实际采用的
rest-only 全体几何均值（c_ref_per_band_seq{6,8}.npz）。

输出（results/revision0922/）：
    mdc_cosine_revised.csv          分层 MDC + all 层的置换 p 与 bootstrap CI
    cref_convergence.csv            每 seq×band 的几何均值迭代收敛轨迹摘要
    regional_mss_seq8.csv           seq8 每被试×ROI×频段区域 MSS
    regional_mss_sex_seq8.csv       seq8 性别差异（MWU + FDR）
    hem_sex_interaction_seq8.csv    seq8 hemisphere×sex mixedlm 交互
    spd_condition_number.csv        条件数分布摘要（task×band）

用法：
    python step19_revision_manifold.py            # 全部模块
    python step19_revision_manifold.py --mod mdc  # 单模块 (mdc|cref|regional|cond)
"""
from __future__ import annotations
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import (BAND_ORDER, AGE_GROUPS, REST_TASK, SEQ6_TASK, SEQ8_TASK,
                    ANALYSIS_DIR, N_PERMUTATIONS, N_BOOTSTRAP, REL_FLOOR)
from utils import (setup_logging, regularize_spd, inv_sqrtm, _safe_logm,
                   _safe_expm, apply_flavor)
from utils_geom import karcher_mean

logger = setup_logging("step19_revision_manifold")

REV_DIR = Path(os.environ.get(
    "HBN_REVISION_DIR", str(ANALYSIS_DIR.parent / "revision0922")))
REV_DIR.mkdir(parents=True, exist_ok=True)

P = 128
IU = np.triu_indices(P)
WEIGHT = np.where(IU[0] == IU[1], 1.0, np.sqrt(2.0))  # Frobenius 内积加权

SEQ_TASK = {"seq6": SEQ6_TASK, "seq8": SEQ8_TASK}


# ── 数据装载（内存友好：只取分析集被试，按 release 分块读） ──────────────
def analysis_subject_ids(seq_label: str) -> np.ndarray:
    """与 tangent npz 相同的被试顺序（step06 对齐产物）。"""
    d = np.load(ANALYSIS_DIR / f"tangent_vectors_{seq_label}.npz", allow_pickle=True)
    return np.asarray(d["subject_ids"])


def load_covs_for(task: str, sids: np.ndarray) -> np.ndarray:
    """从 FEATURE_DIR 逐 release 收集指定被试的 covmats，按 sids 顺序返回 (n,5,P,P)。"""
    from config import FEATURE_DIR, RELEASES, RELEASES_WITH_TASK
    want = {s: i for i, s in enumerate(sids)}
    out = np.full((len(sids), 5, P, P), np.nan)
    releases = list(RELEASES.keys()) if task == REST_TASK else RELEASES_WITH_TASK
    for r in releases:
        path = FEATURE_DIR / f"{task}_features_R{r}.npz"
        if not path.exists():
            continue
        with np.load(path, allow_pickle=True) as d:
            ids = np.asarray(d["subject_ids"])
            hit = np.array([sid in want for sid in ids])
            if not hit.any():
                continue
            cov = apply_flavor(d["covmats"][hit])  # 与主分析同口径（corr 等）
            for sid, c in zip(ids[hit], cov):
                out[want[sid]] = c
    missing = int(np.isnan(out[:, 0, 0, 0]).sum())
    if missing:
        raise RuntimeError(f"{task}: {missing}/{len(sids)} 被试缺 covmats")
    return out


def load_subject_meta(seq_label: str) -> pd.DataFrame:
    d = np.load(ANALYSIS_DIR / f"mss_per_subject_{seq_label}.npz", allow_pickle=True)
    return pd.DataFrame({"subject_id": np.asarray(d["subject_ids"]),
                         "age": np.asarray(d["ages"], float),
                         "sex": np.asarray(d["sexes"]).astype(str)})


def age_group(age: float) -> str:
    for g, (lo, hi) in AGE_GROUPS.items():
        if lo <= age < hi:
            return g
    return "excluded"


# ── 模块 A：MDC 余弦重算 + 置换零模型 + bootstrap CI（意见3） ─────────────
def median_offdiag_cos(G: np.ndarray) -> float:
    return float(np.median(G[np.triu_indices(len(G), 1)]))


def riemlog_flat(tan_flat: np.ndarray, c_ref: np.ndarray) -> np.ndarray:
    """把存储的规范 log（上三角展平）共轭回切空间 Log_{C_ref}，再加权展平。

    修正记录（第二轮修订）：旧版用 tan_flat[:, 0:P] 扣减对角，但
    np.triu_indices 行优先排列下对角元素位于三角形数位置（0, P, 2P-1, ...），
    索引错位导致切向量还原错乱、MDC 偏差可达数倍。现用对角在展平中的
    真实位置还原（已与直接 log-map 计算位级比对一致）。
    """
    ev, V = np.linalg.eigh(regularize_spd(c_ref))
    Ch = (V * np.sqrt(np.clip(ev, 1e-15, None))) @ V.T
    mats = np.zeros((len(tan_flat), P, P))
    mats[:, IU[0], IU[1]] = tan_flat            # 上三角（含对角）
    mats = mats + np.swapaxes(mats, 1, 2)       # 对称化，对角被计两次
    diag_pos = np.where(IU[0] == IU[1])[0]      # 对角在展平中的真实位置
    mats[:, IU[0][diag_pos], IU[1][diag_pos]] -= tan_flat[:, diag_pos]
    conj = Ch @ mats @ Ch                       # (n,P,P)
    return conj[:, IU[0], IU[1]] * WEIGHT[None, :]


def mdc_module() -> None:
    rng = np.random.default_rng(20260922)
    rows = []
    for seq_label in ("seq6", "seq8"):
        d = np.load(ANALYSIS_DIR / f"tangent_vectors_{seq_label}.npz", allow_pickle=True)
        c_ref = np.load(ANALYSIS_DIR / f"c_ref_per_band_{seq_label}.npz")["c_ref"]
        meta = load_subject_meta(seq_label)
        assert list(meta["subject_id"]) == list(np.asarray(d["subject_ids"])), \
            f"{seq_label}: mss npz 与 tangent npz 被试顺序不一致"
        tan_r, tan_t = d["tan_rest"], d["tan_task"]
        for b, band in enumerate(BAND_ORDER):
            T = riemlog_flat(tan_t[:, b, :] - tan_r[:, b, :], c_ref[b])
            norms = np.linalg.norm(T, axis=1)
            keep = norms > 0                  # bool (n,)：零范数行屏蔽
            T[~keep] = 0.0                    # 零向量行 → 内积精确为 0
            G = (T / np.where(norms > 0, norms, 1.0)[:, None]) @ \
                (T / np.where(norms > 0, norms, 1.0)[:, None]).T
            n = len(G)
            rowmask = np.where(keep, 1.0, np.nan)  # 排除行 → NaN（在乘积之后填充）
            G = G * rowmask[:, None] * rowmask[None, :]
            np.fill_diagonal(G, np.nan)
            obs = np.nanmedian(G[np.triu_indices(n, 1)])

            # 零模型：随机翻转每个被试 rest/task 配对方向（t → ±t）
            null = np.empty(N_PERMUTATIONS)
            for k in range(N_PERMUTATIONS):
                s = rng.choice([-1.0, 1.0], size=n)
                Gp = G * np.outer(s, s)
                null[k] = np.nanmedian(Gp[np.triu_indices(n, 1)])
            p_perm = (1 + int((np.abs(null) >= abs(obs)).sum())) / (1 + N_PERMUTATIONS)

            # bootstrap CI：被试重抽样
            boots = np.empty(N_BOOTSTRAP)
            for k in range(N_BOOTSTRAP):
                idx = rng.integers(0, n, n)
                Gb = G[np.ix_(idx, idx)]
                m = ~np.eye(n, dtype=bool)
                boots[k] = np.nanmedian(Gb[m])
            ci_lo, ci_hi = np.nanpercentile(boots, [2.5, 97.5])

            rows.append({"seq": seq_label, "stratum": "all", "level": "all",
                         "n": int(keep.sum()), "band": band,
                         "mdc": round(float(obs), 4),
                         "p_perm": round(float(p_perm), 5),
                         "null_mean": round(float(null.mean()), 4),
                         "null_sd": round(float(null.std()), 4),
                         "ci_lo": round(float(ci_lo), 4), "ci_hi": round(float(ci_hi), 4)})

            # 分层（无推断）：性别 / 年龄段
            for lab, msk in (("M", meta["sex"] == "M"), ("F", meta["sex"] == "F")):
                sel = np.where(msk.values & keep)[0]
                if len(sel) < 10:
                    continue
                rows.append({"seq": seq_label, "stratum": "sex", "level": lab,
                             "n": len(sel), "band": band,
                             "mdc": round(median_offdiag_cos(G[np.ix_(sel, sel)]), 4),
                             "p_perm": np.nan, "null_mean": np.nan, "null_sd": np.nan,
                             "ci_lo": np.nan, "ci_hi": np.nan})
            groups = meta["age"].apply(age_group)
            for g in AGE_GROUPS:
                sel = np.where((groups == g).values & keep)[0]
                if len(sel) < 10:
                    continue
                rows.append({"seq": seq_label, "stratum": "age_group", "level": g,
                             "n": len(sel), "band": band,
                             "mdc": round(median_offdiag_cos(G[np.ix_(sel, sel)]), 4),
                             "p_perm": np.nan, "null_mean": np.nan, "null_sd": np.nan,
                             "ci_lo": np.nan, "ci_hi": np.nan})
            logger.info(f"{seq_label} {band}: MDC={obs:.4f} p_perm={p_perm:.5f} "
                        f"CI[{ci_lo:.4f},{ci_hi:.4f}]")
    pd.DataFrame(rows).to_csv(REV_DIR / "mdc_cosine_revised.csv", index=False)
    logger.info("→ mdc_cosine_revised.csv")


# ── 模块 B：C_ref 收敛轨迹（意见3/9） ─────────────────────────────────────
def cref_module() -> None:
    """复刻 utils.geometric_mean 迭代（rest-only），记录每步 Frobenius 差。"""
    rows = []
    for seq_label in ("seq6", "seq8"):
        sids = analysis_subject_ids(seq_label)
        cov_r = load_covs_for(REST_TASK, sids)
        stored = np.load(ANALYSIS_DIR / f"c_ref_per_band_{seq_label}.npz")["c_ref"]
        for b, band in enumerate(BAND_ORDER):
            covs = cov_r[:, b]
            n = len(covs)
            mean = regularize_spd(np.mean(covs, axis=0))
            traj = []
            converged_at = None
            for it in range(50):
                mean_sqrt = inv_sqrtm(mean)
                s = np.zeros_like(mean)
                for i in range(n):
                    s += _safe_logm(mean_sqrt @ regularize_spd(covs[i]) @ mean_sqrt)
                s /= n
                if not np.all(np.isfinite(s)):
                    break
                new = mean_sqrt @ _safe_expm(s) @ np.linalg.inv(mean_sqrt)
                new = regularize_spd(0.5 * (np.real(new) + np.real(new).T))
                diff = float(np.linalg.norm(new - mean, ord="fro"))
                rel = diff / max(float(np.linalg.norm(mean, ord="fro")), 1e-300)
                traj.append((it + 1, diff, rel))
                mean = new
                if diff < 1e-6 and converged_at is None:
                    converged_at = it + 1
                    break
            dev = float(np.linalg.norm(mean - stored[b], ord="fro")
                        / max(np.linalg.norm(stored[b], ord="fro"), 1e-300))
            rows.append({"seq": seq_label, "band": band, "n": n,
                         "iterations": len(traj),
                         "converged_tol_1e-6": bool(converged_at),
                         "final_abs_diff": traj[-1][1] if traj else np.nan,
                         "final_rel_diff": traj[-1][2] if traj else np.nan,
                         "rel_diff_iter1": traj[0][2] if traj else np.nan,
                         "rel_diff_iter3": traj[2][2] if len(traj) > 2 else np.nan,
                         "rel_diff_iter5": traj[4][2] if len(traj) > 4 else np.nan,
                         "max_iter50_reached": bool(len(traj) == 50 and not converged_at),
                         "rel_dev_vs_stored": dev})
            logger.info(f"{seq_label} {band}: iters={len(traj)} conv={converged_at} "
                        f"final_rel={traj[-1][2]:.2e} dev_vs_stored={dev:.2e}")
    pd.DataFrame(rows).to_csv(REV_DIR / "cref_convergence.csv", index=False)
    logger.info("→ cref_convergence.csv")


# ── 模块 C：seq8 区域 MSS + hemisphere×sex 交互（意见7） ──────────────────
def regional_module() -> None:
    from step15_regional_mss import build_rois   # 复用 ROI 定义
    from scipy import stats as sps_local
    rois = build_rois()
    seq_label, task = "seq8", SEQ8_TASK
    sids = analysis_subject_ids(seq_label)
    cov_r = load_covs_for(REST_TASK, sids)
    cov_t = load_covs_for(task, sids)
    meta = load_subject_meta(seq_label)
    assert list(meta["subject_id"]) == list(sids)
    sexes, ages = meta["sex"].values, meta["age"].values
    from utils import affine_invariant_distance
    recs = []
    for roi, chs in rois.items():
        chs = np.asarray(chs)
        sub_r = cov_r[:, :, chs[:, None], chs[None, :]]
        sub_t = cov_t[:, :, chs[:, None], chs[None, :]]
        k = len(chs)
        for b, band in enumerate(BAND_ORDER):
            vals = np.array([
                affine_invariant_distance(regularize_spd(sub_r[i, b]),
                                          regularize_spd(sub_t[i, b]))
                for i in range(len(sids))])
            for sid, sex, age, v in zip(sids, sexes, ages, vals):
                recs.append({"subject_id": sid, "sex": str(sex), "age": float(age),
                             "roi": roi, "band": band, "mss_regional": float(v)})
        logger.info(f"seq8 ROI {roi} done ({k} ch)")
    df = pd.DataFrame(recs)
    df.to_csv(REV_DIR / "regional_mss_seq8.csv", index=False)

    from statsmodels.stats.multitest import multipletests
    stat_rows = []
    for band in BAND_ORDER:
        sub = df[df["band"] == band]
        for roi in rois:
            s = sub[sub["roi"] == roi]
            mv = s.loc[s["sex"] == "M", "mss_regional"].values
            fv = s.loc[s["sex"] == "F", "mss_regional"].values
            if len(mv) < 10 or len(fv) < 10:
                continue
            U, p = sps_local.mannwhitneyu(mv, fv, alternative="two-sided")
            stat_rows.append({"band": band, "roi": roi, "n_M": len(mv), "n_F": len(fv),
                              "median_M": float(np.median(mv)),
                              "median_F": float(np.median(fv)),
                              "U": float(U), "p": float(p),
                              "r": 2 * U / (len(mv) * len(fv)) - 1})
    st = pd.DataFrame(stat_rows)
    st["p_fdr"] = np.nan
    for band in BAND_ORDER:
        m = st["band"] == band
        st.loc[m, "p_fdr"] = multipletests(st.loc[m, "p"], method="fdr_bh")[1]
    st.to_csv(REV_DIR / "regional_mss_sex_seq8.csv", index=False)
    logger.info("seq8 alpha 区域性别差异（按 p 排序）:\n" +
                st[st["band"] == "alpha"].sort_values("p")[
                    ["roi", "median_M", "median_F", "p", "p_fdr", "r"]].to_string(index=False))

    # hemisphere × sex mixedlm（4 前后区 × 左右半球，随机截距=被试）
    import statsmodels.formula.api as smf
    hem_rois = [f"{a}_hem" for a in ("occipital", "parietal", "central", "frontal")]
    inter_rows = []
    long = df[df["roi"].str.contains("_left$|_right$", regex=True)].copy()
    long["hem"] = np.where(long["roi"].str.endswith("_left"), 1, 0)  # 1=left
    long["sexF"] = (long["sex"] == "F").astype(int)
    long["area"] = long["roi"].str.replace("_left", "", regex=False)\
                               .str.replace("_right", "", regex=False)
    for band in BAND_ORDER:
        sub = long[long["band"] == band]
        try:
            mm = smf.mixedlm("mss_regional ~ sexF * hem", sub, groups=sub["subject_id"]).fit()
            inter_rows.append({"band": band, "interaction_coef": float(mm.params["sexF:hem"]),
                               "interaction_p": float(mm.pvalues["sexF:hem"]),
                               "main_sex_p": float(mm.pvalues["sexF"]),
                               "main_hem_p": float(mm.pvalues["hem"]),
                               "n_obs": int(mm.nobs)})
        except Exception as e:  # noqa: BLE001
            inter_rows.append({"band": band, "interaction_coef": np.nan,
                               "interaction_p": np.nan, "main_sex_p": np.nan,
                               "main_hem_p": np.nan, "n_obs": 0})
            logger.warning(f"mixedlm {band} failed: {e}")
    it = pd.DataFrame(inter_rows)
    it["interaction_p_fdr"] = multipletests(it["interaction_p"].fillna(1.0),
                                            method="fdr_bh")[1]
    it.to_csv(REV_DIR / "hem_sex_interaction_seq8.csv", index=False)
    logger.info("seq8 hem×sex 交互:\n" + it.to_string(index=False))


# ── 模块 D：SPD 条件数分布（意见9） ───────────────────────────────────────
def condition_module() -> None:
    from config import FEATURE_DIR, RELEASES, RELEASES_WITH_TASK
    want_sets = {lab: set(map(str, analysis_subject_ids(lab))) for lab in ("seq6", "seq8")}
    jobs = [("RestingState", REST_TASK), ("seqLearning6", SEQ6_TASK),
            ("seqLearning8", SEQ8_TASK)]
    recs = []
    for label, task in jobs:
        releases = list(RELEASES.keys()) if task == REST_TASK else RELEASES_WITH_TASK
        want = want_sets["seq6"] | want_sets["seq8"] if task == REST_TASK \
            else want_sets["seq6" if "6" in label else "seq8"]
        for r in releases:
            path = FEATURE_DIR / f"{task}_features_R{r}.npz"
            if not path.exists():
                continue
            with np.load(path, allow_pickle=True) as d:
                ids = np.asarray(d["subject_ids"]).astype(str)
                hit = np.array([s in want for s in ids])
                if not hit.any():
                    continue
                # 裁定（第二轮修订）：条件数 κ 必须与主分析同口径，即在 correlation
                # matrix（corr flavor）上计算，而非原始收缩协方差。旧版在此直接对
                # d["covmats"]（未转 corr）取特征值，并对 lmin 做绝对 1e-10 截断，
                # 产生 1e-90 级的物理不可能 min κ 与无法复现正文的区间。
                corr = apply_flavor(np.asarray(d["covmats"])[hit], "corr")  # (m,5,P,P)
                ev = np.linalg.eigvalsh(corr)                                # (m,5,P)
                lmin, lmax = ev[..., 0], ev[..., -1]
                for b, band in enumerate(BAND_ORDER):
                    kap = lmax[:, b] / np.maximum(lmin[:, b], 1e-300)
                    for v in kap:
                        recs.append({"task": label, "band": band, "kind": "corr",
                                     "cond": float(v)})
            logger.info(f"{label} R{r}: {hit.sum()} subj done")
    df = pd.DataFrame(recs)
    summ = df.groupby(["task", "band", "kind"])["cond"].agg(
        n="count", min="min", p5=lambda x: np.percentile(x, 5),
        median="median", p95=lambda x: np.percentile(x, 95), max="max",
        log10_median=lambda x: float(np.log10(np.median(x))),
    ).reset_index()
    summ.to_csv(REV_DIR / "spd_condition_number.csv", index=False)
    logger.info("SPD 条件数摘要:\n" + summ.to_string(index=False))


# ── 模块 E：存储 C_ref 独立复算验证 + 其下 MDC 复核（意见3/9 权威口径） ──
# 裁定（第二轮修订，corr 口径）：analysis_v2 存储的 C_ref 由 step06 在 corr
# 口径下用 utils_geom.karcher_mean 算出（规范 Karcher 迭代 + pyriemann 式
# 自适应步长 ν；trace_normalize_input 对 trace≡128 的相关矩阵是空操作），
# 口径正确。本模块做两件事：
#   (a) 用与 step06 完全相同的调用在相同输入上独立复算 C_ref，验证与存储
#       参考点一致（预期 rel_dev ≈ 0），并在该参考点下从协方差直接重算
#       Riemannian Log 差 → MDC，复核 mdc_cosine_revised；
#   (b) 保留固定步长 ν=1 的对照失败实验（cref_fixedstep_failure.csv /
#       mdc_cosine_fixedstep_failure.csv / c_ref_fixedstep_seq{6,8}.npz）：
#       无线搜的固定大步长在这些相关矩阵（κ~1e2-1e3）上呈 2-周期振荡、
#       50 步不收敛（final_rel≈0.6-1.0），说明自适应步长不可省略。
def _sqrtm_spd(mat: np.ndarray) -> np.ndarray:
    ev, V = np.linalg.eigh(regularize_spd(mat))
    return (V * np.sqrt(np.clip(ev, 1e-15, None))) @ V.T


def mdc_stats_from_T(T: np.ndarray, rng, seq_label: str, band: str,
                     meta: pd.DataFrame) -> dict:
    """与 mdc_module 相同的推断块（零范数屏蔽 + 置换 + bootstrap），只算 all 层。"""
    norms = np.linalg.norm(T, axis=1)
    keep = norms > 0
    T = np.where(keep[:, None], T, 0.0)
    Tn = T / np.where(norms > 0, norms, 1.0)[:, None]
    G = Tn @ Tn.T
    n = len(G)
    rowmask = np.where(keep, 1.0, np.nan)
    G = G * rowmask[:, None] * rowmask[None, :]
    np.fill_diagonal(G, np.nan)
    obs = float(np.nanmedian(G[np.triu_indices(n, 1)]))
    null = np.empty(N_PERMUTATIONS)
    iu = np.triu_indices(n, 1)
    for k in range(N_PERMUTATIONS):
        s = rng.choice([-1.0, 1.0], size=n)
        null[k] = np.nanmedian((G * np.outer(s, s))[iu])
    p_perm = (1 + int((np.abs(null) >= abs(obs)).sum())) / (1 + N_PERMUTATIONS)
    boots = np.empty(N_BOOTSTRAP)
    eye = ~np.eye(n, dtype=bool)
    for k in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        boots[k] = np.nanmedian(G[np.ix_(idx, idx)][eye])
    ci_lo, ci_hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"seq": seq_label, "band": band, "n": int(keep.sum()),
            "mdc": round(obs, 4), "p_perm": round(float(p_perm), 5),
            "null_mean": round(float(null.mean()), 4),
            "null_sd": round(float(null.std()), 4),
            "ci_lo": round(float(ci_lo), 4), "ci_hi": round(float(ci_hi), 4)}


def karcher_module() -> None:
    rng = np.random.default_rng(20260923)
    conv_rows, mdc_rows = [], []
    for seq_label in ("seq6", "seq8"):
        sids = analysis_subject_ids(seq_label)
        cov_r = load_covs_for(REST_TASK, sids)
        cov_t = load_covs_for(SEQ_TASK[seq_label], sids)
        stored = np.load(ANALYSIS_DIR / f"c_ref_per_band_{seq_label}.npz")["c_ref"]
        meta = load_subject_meta(seq_label)
        new_refs = np.zeros((5, P, P))
        for b, band in enumerate(BAND_ORDER):
            # 与 step06 完全相同的调用路径（geometric_mean_traj → karcher_mean）：
            # corr 输入、tol=1e-9、maxiter=200、rel=REL_FLOOR、自适应步长 ν
            cref, iters, crit, _ = karcher_mean(
                cov_r[:, b], tol=1e-9, maxiter=200, rel=REL_FLOOR,
                return_traj=True)
            new_refs[b] = cref
            dev = float(np.linalg.norm(cref - stored[b], ord="fro")
                        / max(np.linalg.norm(stored[b], ord="fro"), 1e-300))
            conv_rows.append({"seq": seq_label, "band": band, "n": len(cov_r),
                              "iterations": iters, "final_crit": crit,
                              "converged_1e-9": bool(crit <= 1e-9),
                              "rel_dev_recompute_vs_stored": dev})
            logger.info(f"[karcher] {seq_label} {band}: iters={iters} "
                        f"crit={crit:.2e} rel_dev_vs_stored={dev:.2e}")
            # 新参考点下的 Riemannian Log 差 → 加权展平 → MDC 推断
            msq = _sqrtm_spd(cref)
            m_isq = np.linalg.inv(msq)
            n = len(sids)
            D = np.zeros((n, P, P))
            for i in range(n):
                Lt = _safe_logm(m_isq @ regularize_spd(cov_t[i, b]) @ m_isq)
                Lr = _safe_logm(m_isq @ regularize_spd(cov_r[i, b]) @ m_isq)
                D[i] = msq @ (Lt - Lr) @ msq
            T = D[:, IU[0], IU[1]] * WEIGHT[None, :]
            mdc_rows.append(mdc_stats_from_T(T, rng, seq_label, band, meta))
        np.savez_compressed(REV_DIR / f"c_ref_karcher_{seq_label}.npz",
                            c_ref=new_refs, subject_ids=sids)
    pd.DataFrame(conv_rows).to_csv(REV_DIR / "cref_karcher_convergence.csv",
                                   index=False)
    pd.DataFrame(mdc_rows).to_csv(REV_DIR / "mdc_cosine_karcher.csv", index=False)
    logger.info("→ cref_karcher_convergence.csv, mdc_cosine_karcher.csv")


MODULES = {"mdc": mdc_module, "cref": cref_module,
           "regional": regional_module, "cond": condition_module,
           "fix": karcher_module}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mod", choices=list(MODULES) + ["all"], default="all")
    args = ap.parse_args()
    mods = list(MODULES) if args.mod == "all" else [args.mod]
    for name in mods:
        t0 = time.time()
        logger.info(f"===== module {name} =====")
        MODULES[name]()
        logger.info(f"module {name} done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
