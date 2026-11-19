# -*- coding: utf-8 -*-
r"""
step23_eyes_open_closed.py — 审稿意见2：眼开/眼闭条件分层重分析

科学问题
--------
主分析将 RestingState 的 eyes-open 与 eyes-closed 段 pooled 后估计静息协方差。
审稿人指出：α 频段的 rest-to-task 位移可能反映唤醒（arousal）差异而非任务特异
重构。本脚本利用 HBN BIDS 逐被试 events.tsv 的语音提示标注

    instructed_toOpenEyes  (event_code=20)
    instructed_toCloseEyes (event_code=30)

把 RestingState 切分为 OPEN / CLOSED 两组连续段，分别估计协方差，重算
MSS_OPEN = AIRD(C_open,  C_task) 与 MSS_CLOSED = AIRD(C_closed, C_task)，
与 pooled 主分析值对比，并做配对统计。

两种运行模式
------------
1) 工作站模式（默认）：从已预处理的 clean.fif 切段（时间轴与原始 events.tsv
   对齐——step01 对 RestingState 保留整段、不重采样）。
   样本 = mss_per_subject_{seq}.csv 的分析样本；task 协方差取自
   data/features/{seq}*_features_R*.npz（与主分析同一文件）。

2) 本地试点模式（--from-raw）：无 clean.fif 时，从原始 BIDS .set 开始按
   step01 同一流程预处理（坏通道/重参考/滤波/ICA），再切段。用于管线验证。

方法学要点
----------
- 数据溯源（第二轮修订核验，重要）：主分析特征 npz 的 RestingState 协方差
  并非「整段 pooled」，而是**仅闭眼段拼接**——上游预处理脚本
  HBN/code/step01_preprocess.py 的 extract_resting_eyesclosed() 对 RestingState
  只保留 [instructed_toCloseEyes, 下一 instructed_toOpenEyes] 并拼接；
  task 侧同理只取 5 个 learning block。实测证据（corr 口径，α 频段）：
  npz_rest 与本地重算的闭眼段 AIRD = 0.99/4.53/3.51，与整段差 14.96；
  npz_task 与本地重算的 learning block AIRD = 0.07，与整段差 11.14。
  因此主分析的 MSS 实为「闭眼静息 → 任务」距离，本脚本的「closed」条件
  与主分析口径一致（可作交叉验证），「open」条件为其真正的对照。
- 特征口径：task 协方差必须取自 features_nofloor（无绝对地板）+ corr，
  与主分析一致；若误用 data/features（legacy 绝对地板，κ≈1.0），task 侧
  退化为近各向同性矩阵，得到的「距离」不再是 rest→task 位移。
- 切段策略：open 段 = [onset_open+buffer, 下一 close-buffer]；
  closed 段 = [onset_close+buffer, 下一 open-buffer]；
  未标注的头部（resting_start→首个提示）不使用；短于 MIN_BLOCK_S 的段丢弃。
- 滤波：与主分析一致，对整段数据做 butter(4) sosfiltfilt 零相位滤波，
  再按时间索引截取各条件段并拼接 → 单次 Ledoit-Wolf 收缩估计。
  （拼接只影响段边界的 2 个样本点/段，对二阶统计影响可忽略。）
- 协方差：pyriemann Covariances(estimator="lwf") + utils.regularize_spd(eps=1e-14)
  （特征层轻量正则，eps 在 LW 收缩下通常不触发）；MSS 用
  utils.affine_invariant_distance（内部对 A、B 再次 regularize_spd(eps=1e-10)
  guard）——与主分析共用 utils 同一实现，数值路径完全一致。
- 统计：每频段配对 Wilcoxon signed-rank（CLOSED vs OPEN）+ 配合 Cohen's dz
  + median(diff) 的 2000 次 bootstrap 95% CI + BH-FDR（5 频段族）；
  并报告 Spearman(MSS_OPEN, MSS_pooled) 与 Spearman(MSS_CLOSED, MSS_pooled)，
  用于判断 pooled 个体差异主要由哪个条件驱动。

用法
----
工作站（全量）：
    python step23_eyes_open_closed.py --seq both --jobs 8
本地试点（从原始数据，R1 前 8 人）：
    python step23_eyes_open_closed.py --seq seq8 --from-raw --release 1 --limit 8 --jobs 6

环境变量（与 config.py 同约定）：
    HBN_DATA_ROOT   原始 BIDS 根目录（默认见 config.py）
    HBN_FIF_ROOT    clean.fif 目录（工作站模式；默认 config.PREPROC_DIR）
    HBN_FEATURE_DIR 特征 npz 目录（默认 config.FEATURE_DIR）

输出（results/revision0922/）：
    eyes_stratified_mss_{seq}.csv     每被试每频段 OPEN/CLOSED/POOLED MSS + 时长
    eyes_stratified_summary_{seq}.csv 每频段配对统计汇总
    日志 → results/logs/step23_eyes_*.log
"""
from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    DATA_ROOT, PREPROC_DIR, FEATURE_DIR, ANALYSIS_DIR, LOG_DIR,
    RESULTS_DIR, RELEASES, BANDS, BAND_ORDER,
    REST_TASK, SEQ6_TASK, SEQ8_TASK,
    SFREQ, REREFERENCE, MONTAGE, CHANNEL_NAMES, EOG_PROXY_CHANNELS,
    BANDPASS_LOW, BANDPASS_HIGH, NOTCH_FREQ,
    ICA_N_COMPONENTS, ICA_METHOD, ICA_RANDOM_STATE, ICA_MAX_VARIANCE_LOSS,
    BAD_CH_STD_FACTOR, BAD_CH_CORR_THRESHOLD, MAX_BAD_CH_RATIO,
)
from utils import affine_invariant_distance, apply_flavor, regularize_spd, setup_logging

# 修订输出目录（审稿意见回应产物；默认 results/revision0922/，可用 HBN_REVISION_DIR 覆盖）
REV_DIR = Path(os.environ.get("HBN_REVISION_DIR", str(RESULTS_DIR / "revision0922")))

import mne
mne.set_log_level("ERROR")

# ── 可调参数 ────────────────────────────────────────────────────────────────
MIN_BLOCK_S = 5.0      # 单个 open/closed 块最短时长（s）
MIN_COND_S = 60.0      # 单条件（OPEN 或 CLOSED）最短累计时长（s），否则排除
CUE_GAP_S = 2.0        # 提示 onset 之后至少隔这么久才算有效配对
BUFFER_S = 1.0         # 段两端各收缩 buffer 秒，避开语音提示听觉反应
REG_EPS_REL = 1e-8      # 条件协方差相对地板：eps = REG_EPS_REL × mean(diag)。
                        # 修订记录（第二轮）：旧版用绝对地板 REG_EPS=1e-7，系按
                        # 上一课题 µV² 尺度特征 npz（min eig≈2e-7 µV²）设计；但
                        # clean.fif 经 get_data() 为 volts，LWF 协方差 min eig
                        # ~1e-12 V²，绝对 1e-7 地板把全部特征值 clip 至地板 →
                        # κ≈1.002（近各向同性），MSS_OPEN≈MSS_CLOSED 位级一致、
                        # 数值仅为「C_task 到各向同性球距离」的伪影（实测被试
                        # NDARAA948VFH α：47.91 vs pooled 23.60，AIRD(oc,cc)=2e-4）。
                        # 改相对地板后 κ 恢复 3.5e5–5.6e5，MSS 恢复真实量级
                        # （α open 23.58），AIRD(open,closed)=10.5–19.9°。
                        # corr 口径尺度无关，地板只需守 SPD 正定性。
N_BOOT = 2000
RANDOM_STATE = 42

logger = None  # 由 setup() 初始化


def setup_logger() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    return setup_logging("step23_eyes")


# ── 事件解析 ───────────────────────────────────────────────────────────────
def eye_segments_from_events(events_tsv: Path) -> tuple[list, list, str]:
    """解析 events.tsv，返回 (open_segs, closed_segs, note)。

    每个段为 (t0_s, t1_s)。onset 为相对 .set 起点的秒（BIDS 规范）。
    """
    if not events_tsv.exists():
        return [], [], "events.tsv missing"
    df = pd.read_csv(events_tsv, sep="\t", na_values=["n/a"])
    if "value" not in df.columns or "onset" not in df.columns:
        return [], [], "events.tsv lacks value/onset columns"
    opens = sorted(float(t) for t in
                   df.loc[df["value"] == "instructed_toOpenEyes", "onset"].dropna())
    closes = sorted(float(t) for t in
                    df.loc[df["value"] == "instructed_toCloseEyes", "onset"].dropna())
    if not opens or not closes:
        return [], [], "no eye instruction markers"

    def segs_between(a_list, b_list):
        segs = []
        for i, t in enumerate(a_list):
            nxt_b = next((b for b in b_list if b > t + CUE_GAP_S), None)
            if nxt_b is None:
                continue
            nxt_a = a_list[i + 1] if i + 1 < len(a_list) else np.inf
            end = min(nxt_b, nxt_a) - BUFFER_S
            start = t + BUFFER_S
            if end - start >= MIN_BLOCK_S:
                segs.append((start, end))
        return segs

    open_segs = segs_between(opens, closes)
    closed_segs = segs_between(closes, opens)
    note = "ok"
    return open_segs, closed_segs, note


def condition_durations(segs) -> float:
    return float(sum(t1 - t0 for t0, t1 in segs))


# ── 特征提取（与主分析一致） ───────────────────────────────────────────────
def bandpass_filter(data: np.ndarray, sfreq: float, l_freq: float, h_freq: float) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [l_freq, h_freq], btype="bandpass", fs=sfreq, output="sos")
    return sosfiltfilt(sos, data, axis=1)


def lwf_cov_from_segments(filtered: np.ndarray, segs, sfreq: float) -> np.ndarray | None:
    """从已滤波整段数据中按时间索引截取条件段并拼接 → 单次 LW 协方差。

    边界保护：当 events.tsv 的 onset 超出实际数据时长时（HBN 部分记录可能被
    截断），将采样点端点裁剪到数据范围内，并跳过裁剪后为空的段；若全部段均
    越界则返回 None，避免空数组进入 Ledoit-Wolf 估计。正常数据（端点均在
    范围内）的判定与数值路径保持不变。
    """
    from pyriemann.estimation import Covariances
    n_samples = filtered.shape[1]
    cols = []
    for t0, t1 in segs:
        i0 = max(0, min(int(round(t0 * sfreq)), n_samples))
        i1 = max(0, min(int(round(t1 * sfreq)), n_samples))
        if i1 <= i0:
            continue
        cols.append(filtered[:, i0:i1])
    if not cols:
        return None
    cat = np.concatenate(cols, axis=1)
    data3d = cat[np.newaxis, ...]
    cov = Covariances(estimator="lwf").fit_transform(data3d)[0]
    return regularize_spd(cov, eps=REG_EPS_REL * float(np.mean(np.diag(cov))))


def compute_condition_covs(data: np.ndarray, sfreq: float,
                           open_segs, closed_segs, full_segs=None) -> tuple:
    """返回 (open_covs, closed_covs, full_covs)，各 (5, 128, 128)；失败返回 None。

    full_covs = 整段记录（闭眼+睁眼+未标注）的协方差，作为「数据长度」对照：
    条件分段后每条件数据量减少，用 full 作参照可把「眼状态效应」与
    「样本量/方差膨胀效应」分开。
    """
    open_covs = np.zeros((len(BAND_ORDER), data.shape[0], data.shape[0]))
    closed_covs = np.zeros_like(open_covs)
    full_covs = np.zeros_like(open_covs)
    for b, band in enumerate(BAND_ORDER):
        l, h = BANDS[band]
        filtered = bandpass_filter(data, sfreq, l, h)
        open_covs[b] = lwf_cov_from_segments(filtered, open_segs, sfreq)
        closed_covs[b] = lwf_cov_from_segments(filtered, closed_segs, sfreq)
        if full_segs is not None:
            full_covs[b] = lwf_cov_from_segments(filtered, full_segs, sfreq)
        del filtered
    # 与主分析同口径（MATRIX_FLAVOR，默认 corr）：任务协方差与条件协方差
    # 都变换到同一流形后再算 AIRD，MSS 才可比
    open_covs = apply_flavor(open_covs)
    closed_covs = apply_flavor(closed_covs)
    if full_segs is not None:
        full_covs = apply_flavor(full_covs)
    bad_open = np.any(~np.isfinite(open_covs))
    bad_closed = np.any(~np.isfinite(closed_covs))
    if bad_open:
        open_covs = None
    if bad_closed:
        closed_covs = None
    if full_segs is not None and np.any(~np.isfinite(full_covs)):
        full_covs = None
    return open_covs, closed_covs, full_covs


# ── 本地试点：从原始 .set 走 step01 同一流程 ───────────────────────────────
def preprocess_from_raw(set_path: Path) -> mne.io.BaseRaw | None:
    """与 code/step01_preprocess.py 完全同参的预处理，不切段（保留整段时间轴）。"""
    from step01_preprocess import detect_bad_channels, add_eog_proxy, apply_ica

    raw = mne.io.read_raw_eeglab(str(set_path), preload=True, verbose=False)
    if "Cz" in raw.ch_names:
        raw.drop_channels(["Cz"])
    extra = [ch for ch in raw.ch_names if ch not in set(CHANNEL_NAMES)]
    if extra:
        raw.drop_channels(extra)
    raw.set_montage(mne.channels.make_standard_montage(MONTAGE), verbose=False)
    bad_chs, bad_ratio = detect_bad_channels(raw)
    if bad_ratio > MAX_BAD_CH_RATIO:
        return None
    if bad_chs:
        raw.info["bads"] = bad_chs
        raw.interpolate_bads(verbose=False)
    raw.set_eeg_reference(REREFERENCE, verbose=False)
    raw.filter(l_freq=BANDPASS_LOW, h_freq=BANDPASS_HIGH,
               method="fir", phase="zero", verbose=False)
    raw.notch_filter(freqs=NOTCH_FREQ, method="fir", verbose=False)
    raw = add_eog_proxy(raw)
    raw, n_excl, var_lost = apply_ica(raw)
    if "EOG" in raw.ch_names:
        raw.drop_channels(["EOG"])
    if var_lost > ICA_MAX_VARIANCE_LOSS:
        return None
    return raw


def bids_root_for_release(release: int) -> Path:
    return DATA_ROOT / f"HBN-Release{release}-{RELEASES[release]['dataset']}"


# ── 任务协方差与样本对齐 ───────────────────────────────────────────────────
def load_task_covs(task: str) -> tuple[np.ndarray, np.ndarray]:
    """跨 release 合并 task 特征 npz → (subject_ids, covmats)。

    防退化断言：若载入的协方差谱被绝对地板压平（特征值上界仍停留在地板量级
    2e-7 V² 量级、且谱几乎退化），说明误用了 legacy data/features（绝对地板
    1e-7 V²，κ≈1.0）；此时 task 侧退化为近各向同性矩阵，算出的「距离」不再是
    rest→task 位移，必须报错而非静默继续。
    注意：nofloor npz 存的是 μV² 原始协方差，λmin 可略为负（未正定化，正定化
    在 utils.affine_invariant_distance 内部的 rel_floor 中完成），故不能用 κ 或
    λmin 符号做判据；改用**特征值上界**判定：legacy 版的 λmax ≈ 2.3e-7（被地板
    钉住），nofloor 版 λmax 在 1e1--1e3 量级。
    """
    releases = sorted(RELEASES.keys())
    covs, sids = [], []
    lmax_all = []
    for r in releases:
        p = FEATURE_DIR / f"{task}_features_R{r}.npz"
        if not p.exists():
            continue
        d = np.load(p, allow_pickle=True)
        raw_ev = np.linalg.eigvalsh(d["covmats"][: min(50, len(d["covmats"]))])
        lmax_all.append(float(np.median(raw_ev[:, -1])))
        covs.append(apply_flavor(d["covmats"]))  # 与主分析同口径（corr 等）
        sids.append(d["subject_ids"].astype(str))
    if not covs:
        raise RuntimeError(f"No feature npz found for {task} under {FEATURE_DIR}")
    lmax = float(np.median(lmax_all))
    if lmax < 1e-3:
        raise RuntimeError(
            f"task 协方差谱退化（λmax 中位 = {lmax:.3e}，仍钉在绝对地板量级）："
            f"FEATURE_DIR={FEATURE_DIR} 疑为 legacy 绝对地板版（data/features，"
            f"特征值被 clip 至 ~2e-7、κ≈1.0）。主分析口径应为 features_nofloor"
            f"（无地板，μV²）。请设置 HBN_FEATURE_DIR 指向 features_nofloor 后重跑。"
        )
    if logger is not None:
        logger.info(f"task covs from {FEATURE_DIR} | λmax 中位 = {lmax:.3e}（未退化）")
    else:
        print(f"[step23] task covs from {FEATURE_DIR} | λmax 中位 = {lmax:.3e}（未退化）")
    return np.concatenate(sids), np.concatenate(covs, axis=0)


def fif_root() -> Path:
    env = os.environ.get("HBN_FIF_ROOT")
    if env:
        return Path(env)
    return PREPROC_DIR


# ── 单被试处理 ─────────────────────────────────────────────────────────────
_G = {}


def _init_worker(fif_root_or_none, from_raw):
    _G["fif_root"] = fif_root_or_none
    _G["from_raw"] = from_raw


def process_one(item):
    sid, release, task, task_cov, pooled_row = item
    t_start = time.time()
    try:
        if _G["from_raw"]:
            rel_root = bids_root_for_release(release)
            set_path, evt_path = None, None
            eeg_dir = rel_root / sid / "eeg"
            if eeg_dir.is_dir():
                set_files = list(eeg_dir.glob(f"{sid}_task-RestingState*eeg.set"))
                evt_files = list(eeg_dir.glob(f"{sid}_task-RestingState*events.tsv"))
                set_path = set_files[0] if set_files else None
                evt_path = evt_files[0] if evt_files else None
            if set_path is None:
                return sid, None, "raw .set not found"
            raw = preprocess_from_raw(set_path)
            if raw is None:
                return sid, None, "QC excluded in pilot preprocessing"
            data = raw.get_data()
            sfreq = float(raw.info["sfreq"])
        else:
            rel_root = bids_root_for_release(release)
            evt_path = rel_root / sid / "eeg" / f"{sid}_task-RestingState_events.tsv"
            if not evt_path.exists():
                # 兜底：极少数 BIDS 变体可能带 run 中缀，glob 匹配
                evt_dir = rel_root / sid / "eeg"
                cands = sorted(evt_dir.glob(f"{sid}_task-RestingState*events.tsv")) \
                    if evt_dir.is_dir() else []
                if cands:
                    evt_path = cands[0]
            fif = _G["fif_root"] / f"{sid}_task-RestingState_clean.fif"
            if not fif.exists():
                return sid, None, "clean.fif not found"
            raw = mne.io.read_raw_fif(str(fif), preload=True, verbose=False)
            data = raw.get_data()
            sfreq = float(raw.info["sfreq"])

        if not np.all(np.isfinite(data)):
            data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

        open_segs, closed_segs, note = eye_segments_from_events(evt_path)
        dur_open = condition_durations(open_segs)
        dur_closed = condition_durations(closed_segs)
        if note != "ok":
            return sid, None, note
        if dur_open < MIN_COND_S or dur_closed < MIN_COND_S:
            return sid, None, f"insufficient duration (open {dur_open:.0f}s / closed {dur_closed:.0f}s)"

        # 整段记录（数据长度对照）：闭眼+睁眼+未标注
        full_segs = [(0.0, data.shape[1] / sfreq)]
        open_covs, closed_covs, full_covs = compute_condition_covs(
            data, sfreq, open_segs, closed_segs, full_segs)
        if open_covs is None or closed_covs is None:
            return sid, None, "covariance estimation failed"

        row = {
            "subject_id": sid, "release": release,
            "dur_open_s": round(dur_open, 1), "dur_closed_s": round(dur_closed, 1),
            "dur_full_s": round(data.shape[1] / sfreq, 1),
            "n_open_blocks": len(open_segs), "n_closed_blocks": len(closed_segs),
        }
        for b, band in enumerate(BAND_ORDER):
            row[f"mss_open_{band}"] = affine_invariant_distance(open_covs[b], task_cov[b])
            row[f"mss_closed_{band}"] = affine_invariant_distance(closed_covs[b], task_cov[b])
            if full_covs is not None:
                row[f"mss_full_{band}"] = affine_invariant_distance(full_covs[b], task_cov[b])
            if pooled_row is not None:
                row[f"mss_pooled_{band}"] = pooled_row[b]
        row["elapsed_s"] = round(time.time() - t_start, 1)
        return sid, row, "ok"
    except Exception as exc:
        return sid, None, f"ERROR: {exc}"


# ── 统计 ───────────────────────────────────────────────────────────────────
def bh_fdr(pvals):
    """BH-FDR。NaN/Inf 的 p 不参与校正，对应输出 NaN（不污染其他频段）。"""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    out = np.full(n, np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return out
    pv = p[valid]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * m / (np.arange(m) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    tmp = np.empty(m)
    tmp[order] = np.clip(ranked, 0, 1)
    out[valid] = tmp
    return out


def paired_stats(diff: np.ndarray) -> dict:
    """diff = mss_closed - mss_open（正 → closed 位移更大）。"""
    from scipy.stats import wilcoxon, spearmanr
    d = diff[~np.isnan(diff)]
    out = {"n": int(len(d)),
           "median_diff": float(np.median(d)) if len(d) else np.nan,
           "dz": float(np.mean(d) / np.std(d, ddof=1)) if len(d) > 2 and np.std(d, ddof=1) > 0 else np.nan}
    if len(d) >= 10:
        try:
            out["p_wilcoxon"] = float(wilcoxon(d).pvalue)
        except Exception:
            out["p_wilcoxon"] = np.nan
    else:
        out["p_wilcoxon"] = np.nan
    # bootstrap CI on median(diff)
    if len(d) >= 10:
        rng = np.random.default_rng(RANDOM_STATE)
        boots = np.median(rng.choice(d, size=(N_BOOT, len(d)), replace=True), axis=1)
        out["ci_lo"], out["ci_hi"] = (float(np.percentile(boots, 2.5)),
                                      float(np.percentile(boots, 97.5)))
    else:
        out["ci_lo"] = out["ci_hi"] = np.nan
    return out


def rho_with_pooled(df: pd.DataFrame, cond: str, band: str) -> float:
    from scipy.stats import spearmanr
    x = df[f"mss_{cond}_{band}"]
    y = df[f"mss_pooled_{band}"] if f"mss_pooled_{band}" in df else None
    if y is None:
        return np.nan
    ok = x.notna() & y.notna()
    if ok.sum() < 10:
        return np.nan
    return float(spearmanr(x[ok], y[ok]).statistic)


# ── 主流程 ─────────────────────────────────────────────────────────────────
def run_seq(seq_label: str, task: str, from_raw: bool, release: int | None,
            limit: int | None, jobs: int) -> None:
    # 优先读取 corr 修正版（analysis_v2），legacy analysis 仅作兜底
    _root = ANALYSIS_DIR.parent
    mss_csv = _root / "analysis_v2" / f"mss_per_subject_{seq_label}.csv"
    if not mss_csv.exists():
        mss_csv = ANALYSIS_DIR / f"mss_per_subject_{seq_label}.csv"
    if not mss_csv.exists():
        logger.warning(f"[{seq_label}] mss_per_subject_{seq_label}.csv missing — skip")
        return
    logger.info(f"[{seq_label}] using MSS pooled reference: {mss_csv}")
    mss_df = pd.read_csv(mss_csv)
    sids = mss_df["subject_id"].astype(str).tolist()
    rels = mss_df["release"].tolist() if "release" in mss_df else [np.nan] * len(sids)

    if from_raw:
        # 本地试点：限定 release，从 participants.tsv 取 RestingState 可用者
        target_rel = release if release else 1
        rel_root = bids_root_for_release(target_rel)
        pt = pd.read_csv(rel_root / "participants.tsv", sep="\t")
        avail = set(pt.loc[pt["RestingState"].astype(str).str.lower() == "available",
                           "participant_id"].astype(str))
        cand = [(i, s, r) for i, (s, r) in enumerate(zip(sids, rels))
                if s in avail and (pd.isna(r) or int(r) == target_rel)]
        if release:
            cand = [(i, s, r) for i, s, r in cand if int(r if not pd.isna(r) else target_rel) == target_rel]
        # 需要补 release= target_rel
        items = []
        for i, s, r in cand:
            r_eff = target_rel if pd.isna(r) else int(r)
            tk_sids, tk_covs = run_seq._task_cache[task]
            pos = np.where(tk_sids == s)[0]
            if len(pos) == 0:
                continue
            pooled_row = np.array([mss_df.iloc[i][f"mss_{b}"] for b in BAND_ORDER]) \
                if f"mss_{BAND_ORDER[0]}" in mss_df.columns else None
            items.append((s, r_eff, task, tk_covs[pos[0]], pooled_row))
            if limit and len(items) >= limit:
                break
    else:
        tk_sids, tk_covs = run_seq._task_cache[task]
        pos_map = {s: np.where(tk_sids == s)[0] for s in set(sids)}
        items = []
        for i, (s, r) in enumerate(zip(sids, rels)):
            pos = pos_map.get(s)
            if pos is None or len(pos) == 0:
                continue
            r_eff = int(r) if not pd.isna(r) else None
            if r_eff is None:
                continue
            pooled_row = np.array([mss_df.iloc[i][f"mss_{b}"] for b in BAND_ORDER]) \
                if f"mss_{BAND_ORDER[0]}" in mss_df.columns else None
            items.append((s, r_eff, task, tk_covs[pos[0]], pooled_row))
        if limit:
            items = items[:limit]

    logger.info(f"[{seq_label}] {len(items)} subjects queued (from_raw={from_raw}, jobs={jobs})")

    rows, fails = [], {}
    if jobs <= 1:
        _init_worker(None if from_raw else fif_root(), from_raw)  # 单进程也需初始化 _G
        for it in items:
            sid, row, note = process_one(it)
            if row:
                rows.append(row)
            else:
                fails[note] = fails.get(note, 0) + 1
    else:
        with mp.Pool(processes=jobs, initializer=_init_worker,
                     initargs=(None if from_raw else fif_root(), from_raw)) as pool:
            for sid, row, note in pool.imap_unordered(process_one, items, chunksize=1):
                if row:
                    rows.append(row)
                else:
                    fails[note] = fails.get(note, 0) + 1

    logger.info(f"[{seq_label}] ok={len(rows)}  fails={fails}")
    if not rows:
        logger.warning(f"[{seq_label}] no usable subjects — no output")
        return

    df = pd.DataFrame(rows).sort_values("subject_id").reset_index(drop=True)
    out_csv = REV_DIR / f"eyes_stratified_mss_{seq_label}.csv"
    REV_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    logger.info(f"[{seq_label}] per-subject → {out_csv}")

    # 汇总统计
    srows = []
    pvals = []
    for band in BAND_ORDER:
        diff = df[f"mss_closed_{band}"] - df[f"mss_open_{band}"]
        st = paired_stats(diff.values)
        pvals.append(st["p_wilcoxon"])
        srows.append({
            "band": band,
            "median_open": float(df[f"mss_open_{band}"].median()),
            "median_closed": float(df[f"mss_closed_{band}"].median()),
            **st,
            "rho_open_pooled": rho_with_pooled(df, "open", band),
            "rho_closed_pooled": rho_with_pooled(df, "closed", band),
        })
    p_fdr = bh_fdr(pvals)
    for r, pf in zip(srows, p_fdr):
        r["p_fdr"] = float(pf)
    summ = pd.DataFrame(srows)
    out_sum = REV_DIR / f"eyes_stratified_summary_{seq_label}.csv"
    summ.to_csv(out_sum, index=False)
    logger.info(f"[{seq_label}] summary → {out_sum}")
    logger.info(f"\n{summ.to_string(index=False)}")


def main() -> None:
    global logger
    logger = setup_logger()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seq", choices=["seq6", "seq8", "both"], default="both")
    ap.add_argument("--from-raw", action="store_true",
                    help="本地试点：从原始 BIDS .set 完整预处理（慢）")
    ap.add_argument("--release", type=int, default=None,
                    help="from-raw 模式的 release（默认 1）")
    ap.add_argument("--limit", type=int, default=None, help="仅处理前 N 个被试")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()

    seqs = {"seq6": SEQ6_TASK, "seq8": SEQ8_TASK}
    wanted = list(seqs.keys()) if args.seq == "both" else [args.seq]
    run_seq._task_cache = {seqs[t]: load_task_covs(seqs[t]) for t in wanted}

    for t in wanted:
        run_seq(t, seqs[t], args.from_raw, args.release,
                args.limit, args.jobs)


if __name__ == "__main__":
    main()
