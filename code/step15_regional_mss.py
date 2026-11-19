# -*- coding: utf-8 -*-
r"""
step15_regional_mss.py — 性别差异的空间溯源：区域/半球 MSS

科学问题
--------
全脑 128 通道标量 MSS 的 alpha 频带性别差异（男>女）来自哪些头皮区域？
将协方差矩阵按 GSN-HydroCel-128 电极坐标分为额/中央/顶/枕（前后，按 Y 坐标四分位）
与左/右半球（X 坐标），对每区域子协方差计算 AIRD(rest_sub, task_sub)，
再用 Mann-Whitney 检验性别差异（FDR 校正）。

输入：
    data/features/RestingState_features_R{1..9}.npz
    data/features/seqLearning6target_features_R{1..9}.npz

输出（results/analysis/）：
    regional_mss_seq6.csv            每被试 × ROI × 频带的区域 MSS
    regional_mss_sex_seq6.csv        ROI × 频带的性别差异统计（Mann-Whitney + FDR）
    regional_roi_definition.csv      ROI 电极归属（可核查）

用法：
    python step15_regional_mss.py
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import BAND_ORDER, REST_TASK, SEQ6_TASK, ANALYSIS_DIR, CHANNEL_NAMES, MONTAGE
from utils import (setup_logging, load_merged_features, load_participants,
                   align_to_participants, affine_invariant_distance,
                   regularize_spd)

logger = setup_logging("step15_regional_mss")

# ── ROI 定义 ────────────────────────────────────────────────────────
def build_rois() -> dict[str, list[int]]:
    """GSN-HydroCel-128 坐标 → ROI 通道索引（基于 CHANNEL_NAMES 顺序 E1..E128）。

    MNE 头坐标系：X+ 指向受试者左侧，Y+ 指向前方（额侧），Z+ 向上。
    前后分区：按 Y 坐标排序后四等分 → frontal / central / parietal / occipital。
    半球：X > +0.02 → left；X < -0.02 → right；|X| <= 0.02 视为中线，不进半球 ROI。
    """
    import mne
    montage = mne.channels.make_standard_montage(MONTAGE)
    pos = montage.get_positions()["ch_pos"]
    idx = {ch: i for i, ch in enumerate(CHANNEL_NAMES)}  # covmats 的通道顺序
    xyz = np.array([pos[ch] * 1000 for ch in CHANNEL_NAMES])  # mm

    order = np.argsort(xyz[:, 1])          # Y 从后到前
    q = len(order) // 4
    ap = {
        "occipital": order[:q],
        "parietal": order[q:2 * q],
        "central": order[2 * q:3 * q],
        "frontal": order[3 * q:],
    }
    left = np.where(xyz[:, 0] > 20)[0]
    right = np.where(xyz[:, 0] < -20)[0]

    rois: dict[str, list[int]] = {}
    for name, chs in ap.items():
        rois[name] = sorted(chs.tolist())
    rois["left_hemisphere"] = sorted(left.tolist())
    rois["right_hemisphere"] = sorted(right.tolist())
    for name, chs in ap.items():
        rois[f"{name}_left"] = sorted(set(chs) & set(left.tolist()))
        rois[f"{name}_right"] = sorted(set(chs) & set(right.tolist()))
    return rois


def main() -> None:
    rois = build_rois()
    # ROI 电极归属存档（可核查）
    rows_def = [{"roi": r, "n_channels": len(v), "channels": " ".join(CHANNEL_NAMES[i] for i in v)}
                for r, v in rois.items()]
    pd.DataFrame(rows_def).to_csv(ANALYSIS_DIR / "regional_roi_definition.csv", index=False)

    # ── 数据对齐（与 step06 完全一致） ──
    feat_rest = load_merged_features(REST_TASK)
    feat_task = load_merged_features(SEQ6_TASK)
    participants = load_participants()
    feat_rest = align_to_participants(feat_rest, participants)
    feat_task = align_to_participants(feat_task, participants)
    common = np.intersect1d(feat_rest["subject_ids"], feat_task["subject_ids"])
    kr = np.isin(feat_rest["subject_ids"], common)
    kt = np.isin(feat_task["subject_ids"], common)
    cov_r = feat_rest["covmats"][kr]
    cov_t = feat_task["covmats"][kt]
    sids = feat_rest["subject_ids"][kr]
    order = np.argsort(sids)
    cov_r, cov_t, sids = cov_r[order], cov_t[order], sids[order]
    sexes = feat_rest["sexes"][kr][order]
    ages = feat_rest["ages"][kr][order]
    logger.info(f"seq6 regional analysis: n = {len(sids)}")

    # ── 区域 MSS ──
    recs = []
    for roi, chs in rois.items():
        chs = np.array(chs)
        sub_r = cov_r[:, :, chs[:, None], chs[None, :]]   # (n, 5, |roi|, |roi|)
        sub_t = cov_t[:, :, chs[:, None], chs[None, :]]
        for b, band in enumerate(BAND_ORDER):
            vals = np.array([
                affine_invariant_distance(regularize_spd(sub_r[i, b]),
                                          regularize_spd(sub_t[i, b]))
                for i in range(len(sids))
            ])
            for sid, sex, age, v in zip(sids, sexes, ages, vals):
                recs.append({"subject_id": sid, "sex": str(sex), "age": float(age),
                             "roi": roi, "band": band, "mss_regional": float(v)})
        logger.info(f"ROI {roi} done ({len(chs)} ch)")
    df = pd.DataFrame(recs)
    df.to_csv(ANALYSIS_DIR / "regional_mss_seq6.csv", index=False)

    # ── 性别差异检验（每 ROI × band，FDR 在 ROI 维度内 per band） ──
    stat_rows = []
    for band in BAND_ORDER:
        sub = df[df["band"] == band]
        for roi in rois:
            s = sub[sub["roi"] == roi]
            mv = s.loc[s["sex"] == "M", "mss_regional"].values
            fv = s.loc[s["sex"] == "F", "mss_regional"].values
            if len(mv) < 10 or len(fv) < 10:
                continue
            U, p = sp_stats.mannwhitneyu(mv, fv, alternative="two-sided")
            r = 2 * U / (len(mv) * len(fv)) - 1  # rank-biserial（M-F 方向）
            stat_rows.append({"band": band, "roi": roi, "n_M": len(mv), "n_F": len(fv),
                              "median_M": float(np.median(mv)),
                              "median_F": float(np.median(fv)),
                              "U": float(U), "p": float(p), "r": float(r)})
    st = pd.DataFrame(stat_rows)
    from statsmodels.stats.multitest import multipletests
    st["p_fdr"] = np.nan
    for band in BAND_ORDER:
        m = st["band"] == band
        st.loc[m, "p_fdr"] = multipletests(st.loc[m, "p"], method="fdr_bh")[1]
    st.to_csv(ANALYSIS_DIR / "regional_mss_sex_seq6.csv", index=False)

    alpha_tab = st[st["band"] == "alpha"].sort_values("p")
    logger.info("alpha-band regional sex differences (sorted by p):\n"
                + alpha_tab[["roi", "n_M", "n_F", "median_M", "median_F", "p", "p_fdr", "r"]]
                .to_string(index=False))


if __name__ == "__main__":
    main()
