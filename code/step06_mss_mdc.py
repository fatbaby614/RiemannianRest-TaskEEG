# -*- coding: utf-8 -*-
r"""
step06_mss_mdc.py — 计算 MSS / MDC / C_ref / 切向量

科学问题
--------
给定每个被试每个频带的 SPD 协方差矩阵 C_task ∈ R^{128×128}，
计算任务态相对于 RestingState 的黎曼位移 MSS = AIRD(C_rest, C_task)。

切向量：在每个频带的参考点 C_ref（群体几何均值）处切空间投影，
得到每个被试的 (5 × 128×129/2) 维切空间表示，
用于后续 MDC（minimum detectable change）分析。

输入：
    data/features/RestingState_features_R{1..10}.npz
    data/features/seqLearning6target_features_R{1..9}.npz
    data/features/seqLearning8target_features_R{1..9}.npz

输出（results/analysis/）：
    mss_per_subject_seq6.csv       / seq8.csv
    mss_per_subject_seq6.npz       / seq8.npz（更紧凑）
    mdc_per_band_seq6.csv          / seq8.csv
    c_ref_per_band_seq6.npz        / seq8.npz（参考协方差矩阵）
    tangent_vectors_seq6.npz       / seq8.npz

用法：
    python step06_mss_mdc.py
    python step06_mss_mdc.py --seq both
    python step06_mss_mdc.py --seq seq6
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    BAND_ORDER, REST_TASK, SEQ6_TASK, SEQ8_TASK, ANALYSIS_DIR,
    MSS_PERCENTILE_ZSCORE, RANDOM_STATE, MATRIX_FLAVOR, REL_FLOOR,
)
from utils import (
    setup_logging, load_merged_features, load_participants,
    align_to_participants, bootstrap_ci,
    affine_invariant_distance, affine_invariant_distance_batch, apply_flavor,
    geometric_mean, geometric_mean_traj, tangent_space_mapping,
)

logger = setup_logging("step06_mss_mdc")


def _filter_band(covmats: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """按 mask 选择被试。"""
    return covmats[mask]


def _zscore_per_band(arr: np.ndarray) -> np.ndarray:
    """对每个频带内部做 z-score。arr: (n, n_bands)"""
    if not MSS_PERCENTILE_ZSCORE:
        return arr
    out = np.empty_like(arr, dtype=float)
    for b in range(arr.shape[1]):
        col = arr[:, b].astype(float)
        m = np.nanmean(col)
        s = np.nanstd(col)
        if s == 0 or np.isnan(s):
            out[:, b] = 0.0
        else:
            out[:, b] = (col - m) / s
    return out


def compute_mss(cov_rest: np.ndarray, cov_task: np.ndarray) -> np.ndarray:
    """(n, n_bands) MSS。cov_* 已按 MATRIX_FLAVOR 变换。"""
    n, n_bands = cov_rest.shape[:2]
    out = np.full((n, n_bands), np.nan)
    for b in range(n_bands):
        try:
            out[:, b] = affine_invariant_distance_batch(cov_rest[:, b], cov_task[:, b])
        except Exception:
            pass
    return out


def run_one_seq(seq_label: str, task_name: str, releases: set[int] | None = None) -> None:
    logger.info(f"========== {seq_label} ==========")
    release_list = sorted(releases) if releases else None
    feat_rest = load_merged_features(REST_TASK, releases=release_list)
    feat_task = load_merged_features(task_name, releases=release_list)
    participants = load_participants()
    feat_rest = align_to_participants(feat_rest, participants)
    feat_task = align_to_participants(feat_task, participants)

    # 三向对齐
    common = np.intersect1d(feat_rest["subject_ids"], feat_task["subject_ids"])
    if len(common) < 30:
        logger.warning(
            f"{seq_label}: common subjects = {len(common)} < 30（数据现实），跳过本 seq 但继续后续 seq"
        )
        return
    keep_r = np.isin(feat_rest["subject_ids"], common)
    keep_t = np.isin(feat_task["subject_ids"], common)
    cov_r = feat_rest["covmats"][keep_r]
    cov_t = feat_task["covmats"][keep_t]
    sids = feat_rest["subject_ids"][keep_r]
    # 按 subject_id 排序
    order = np.argsort(sids)
    cov_r = cov_r[order]
    cov_t = cov_t[order]
    sids = sids[order]
    # 元数据
    ages = feat_rest["ages"][keep_r][order]
    sexes = feat_rest["sexes"][keep_r][order]
    rels = feat_rest["releases"][keep_r][order] if "releases" in feat_rest else np.full(len(sids), np.nan)
    cbcl = {v: feat_rest[v][keep_r][order] for v in ("p_factor", "attention", "internalizing", "externalizing")}

    logger.info(f"Common subjects (Rest ∩ {seq_label}): {len(sids)}")
    logger.info(f"Matrix flavor: {MATRIX_FLAVOR}  rel_floor: {REL_FLOOR}")

    # ── 口径变换（审稿第二轮 N1）────────────────────────────────────
    # corr：相关矩阵，逐通道去尺度（主分析）；tracenorm：trace 归一化；
    # nofloor：原协方差 + 相对地板；legacy：原管线绝对地板（仅对照）。
    cov_r = apply_flavor(cov_r)
    cov_t = apply_flavor(cov_t)

    # MSS
    mss = compute_mss(cov_r, cov_t)
    mss_z = _zscore_per_band(mss)
    # 保存
    df = pd.DataFrame({
        "subject_id": sids, "age": ages, "sex": sexes, "release": rels,
        **cbcl,
    })
    for b, band in enumerate(BAND_ORDER):
        df[f"mss_{band}"] = mss[:, b]
        df[f"mss_z_{band}"] = mss_z[:, b]
    df.to_csv(ANALYSIS_DIR / f"mss_per_subject_{seq_label}.csv", index=False)
    np.savez_compressed(ANALYSIS_DIR / f"mss_per_subject_{seq_label}.npz",
                        subject_ids=sids, mss=mss, mss_z=mss_z,
                        ages=ages, sexes=sexes, releases=rels,
                        band_names=np.array(BAND_ORDER), **cbcl)
    logger.info(f"Per-subject → mss_per_subject_{seq_label}.csv")

    # MDC（最小可检测变化）：同一被试 MSS 估计的 CV/sd
    rows = []
    for b, band in enumerate(BAND_ORDER):
        col = mss[:, b]
        col = col[~np.isnan(col)]
        if len(col) < 10:
            continue
        med = float(np.median(col))
        sd = float(np.std(col, ddof=1))
        cv = sd / med if med != 0 else np.nan
        # 95% bootstrap CI on CV（用 sd/median 作为统计量）
        try:
            cv_pt, cv_lo, cv_hi = bootstrap_ci(col, statistic=lambda x: np.std(x, ddof=1) / np.median(x),
                                               n_boot=2000)
        except Exception:
            cv_pt, cv_lo, cv_hi = cv, np.nan, np.nan
        rows.append({"band": band, "n": int(len(col)),
                     "median": med, "sd": sd, "cv": cv,
                     "cv_ci_low": float(cv_lo) if cv_lo is not None else np.nan,
                     "cv_ci_high": float(cv_hi) if cv_hi is not None else np.nan})
    pd.DataFrame(rows).to_csv(ANALYSIS_DIR / f"mdc_per_band_{seq_label}.csv", index=False)
    logger.info(f"MDC → mdc_per_band_{seq_label}.csv")

    # C_ref：每个频带的群体黎曼均值（Karcher mean）
    # 修正记录（审稿第二轮）：旧实现夹心顺序错误导致 50 轮不收敛、
    # C_ref 出现负特征值 → MDC 不可用。现用修正迭代并记录收敛诊断。
    n_sub, n_bands, p_dim, _ = cov_r.shape
    c_ref_per_band = np.zeros((n_bands, p_dim, p_dim))
    conv_rows = []
    for b in range(n_bands):
        try:
            m, iters, crit, _ = geometric_mean_traj(cov_r[:, b, :, :])
            e = np.linalg.eigvalsh(m)
            c_ref_per_band[b] = m
            conv_rows.append({"seq": seq_label, "band": BAND_ORDER[b], "n": len(sids),
                              "iterations": iters, "final_crit": float(crit),
                              "converged": bool(crit <= 1e-9),
                              "min_eig": float(e.min()), "max_eig": float(e.max()),
                              "cond": float(e.max() / max(e.min(), 1e-300)),
                              "trace": float(np.trace(m))})
            logger.info(f"  C_ref {BAND_ORDER[b]}: iters={iters} crit={crit:.2e} "
                        f"min_eig={e.min():.4e} cond={e.max()/max(e.min(),1e-300):.3e}")
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"geometric_mean band {BAND_ORDER[b]} failed: {exc}")
            c_ref_per_band[b] = np.mean(cov_r[:, b, :, :], axis=0)
            conv_rows.append({"seq": seq_label, "band": BAND_ORDER[b], "n": len(sids),
                              "iterations": -1, "final_crit": np.nan, "converged": False,
                              "min_eig": np.nan, "max_eig": np.nan, "cond": np.nan,
                              "trace": np.nan})
    np.savez_compressed(ANALYSIS_DIR / f"c_ref_per_band_{seq_label}.npz",
                        c_ref=c_ref_per_band, band_names=np.array(BAND_ORDER))
    pd.DataFrame(conv_rows).to_csv(
        ANALYSIS_DIR / f"c_ref_convergence_{seq_label}.csv", index=False)
    logger.info(f"C_ref → c_ref_per_band_{seq_label}.npz")

    # 切向量：每个被试在每频带 C_ref[b] 处的切空间表示（逐频带独立）
    n, p, _ = cov_r.shape[1], cov_r.shape[2], cov_r.shape[2]
    p_dim = cov_r.shape[-1]
    n_sub = cov_r.shape[0]
    triu = np.triu_indices(p_dim)
    tan_rest = np.zeros((n_sub, len(BAND_ORDER), len(triu[0])))
    tan_task = np.zeros_like(tan_rest)
    for b in range(len(BAND_ORDER)):
        ref = c_ref_per_band[b]
        tan_rest[:, b, :] = tangent_space_mapping(cov_r[:, b, :, :], ref)
        tan_task[:, b, :] = tangent_space_mapping(cov_t[:, b, :, :], ref)
    np.savez_compressed(ANALYSIS_DIR / f"tangent_vectors_{seq_label}.npz",
                        subject_ids=sids, tan_rest=tan_rest, tan_task=tan_task,
                        band_names=np.array(BAND_ORDER))
    logger.info(f"Tangent vectors → tangent_vectors_{seq_label}.npz")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", choices=["seq6", "seq8", "both"], default="both")
    ap.add_argument("--releases", default=None,
                    help="逗号分隔 release 列表，如 '1,2,3'；'all' 或空表示全部")
    args = ap.parse_args()
    from config import RELEASES_WITH_TASK
    if args.releases is None or args.releases.strip().lower() == "all":
        rel_set = None
    else:
        releases = [int(r) for r in args.releases.split(",") if r.strip().isdigit()]
        rel_set = set(releases) & set(RELEASES_WITH_TASK)
        if not rel_set:
            logger.warning(f"--releases={args.releases} 与有任务的 release 无交集，"
                           f"将处理全部 ({sorted(RELEASES_WITH_TASK)})")
            rel_set = None
    if args.seq in ("seq6", "both"):
        run_one_seq("seq6", SEQ6_TASK, rel_set)
    if args.seq in ("seq8", "both"):
        run_one_seq("seq8", SEQ8_TASK, rel_set)


if __name__ == "__main__":
    main()