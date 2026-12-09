# -*- coding: utf-8 -*-
r"""
step28_split_half_reliability.py — MSS 分半（split-half）信度 / 噪声基线

审稿 P0-3.7：MSS = AIRD(C_rest, C_task) 缺少噪声/信度基线。若某状态下
「同一记录前、后半段之间的 AIRD」已接近或超过 rest→task 的 MSS，则 MSS
所测的差异无法与测量噪声/非平稳性区分；反之若 within-state 分半 AIRD
远小于 rest→task MSS，则 MSS 反映的是真实的、可复现的状态差异。

口径（与主分析严格一致，见 config.MATRIX_FLAVOR = "corr"）：
    Ledoit-Wolf 收缩协方差 (pyriemann, estimator="lwf")
      → 相关矩阵 D^{-1/2} C D^{-1/2} (apply_flavor "corr")
      → AIRD。
    每个被试计算三组量：
      mss_raw      = AIRD(C_rest_full, C_task_full)   原始数据上的 MSS（对拍基准）
      rest_split   = AIRD(C_rest_h1,  C_rest_h2)      within-rest 分半噪声
      task_split   = AIRD(C_task_h1,  C_task_h2)      within-task 分半噪声

数据源：原始 BIDS `.set`（本机无清理后 `.fif`，见 step01 说明）。
为与主分析可比，仅做最小通道处理（drop Cz、保留 E1–E128、平均重参考），
**不做** ICA / 坏道剔除 / FIR 广带滤波（保守：原始数据噪声更大 → 分半 AIRD
是噪声上界，若即便如此仍 << MSS，则结论稳健）。

用法：
    python step28_split_half_reliability.py --seq 6 --limit 3 --jobs 1   # 试点
    python step28_split_half_reliability.py --seq 6 --jobs 8             # 全量
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pyriemann.estimation import Covariances
from scipy.signal import butter, sosfiltfilt

import mne
mne.set_log_level("ERROR")

from config import (
    BANDS, BAND_ORDER, DATA_ROOT, RELEASES, CHANNEL_NAMES,
    REST_TASK, SEQ6_TASK, SEQ8_TASK, ANALYSIS_DIR, PREPROC_DIR,
)
from utils import setup_logging, apply_flavor, affine_invariant_distance

logger = setup_logging("step28_split_half_reliability", to_file=False)

N_CHAN = len(CHANNEL_NAMES)  # 128


def bandpass_filter(data: np.ndarray, sfreq: float, l_freq: float, h_freq: float) -> np.ndarray:
    """Butterworth order=4 band-pass（与 step12 一致）。"""
    sos = butter(4, [l_freq, h_freq], btype="bandpass", fs=sfreq, output="sos")
    return sosfiltfilt(sos, data, axis=1)


def load_raw_set(set_path: Path):
    """加载原始 .set，drop Cz + 非 E1–E128，平均重参考。返回 (data, sfreq)。"""
    raw = mne.io.read_raw_eeglab(str(set_path), preload=True, verbose=False)
    if "Cz" in raw.ch_names:
        raw.drop_channels(["Cz"])
    extra = [ch for ch in raw.ch_names if ch not in set(CHANNEL_NAMES)]
    if extra:
        raw.drop_channels(extra)
    raw.set_eeg_reference("average", verbose=False)
    data = raw.get_data()
    sfreq = raw.info["sfreq"]
    if not np.all(np.isfinite(data)):
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    return data, sfreq


def load_clean_fif(fif_path: Path):
    """加载 step01 清理后的 .fif（已是 128 通道、平均重参考、FIR+notch、ICA）。"""
    raw = mne.io.read_raw_fif(str(fif_path), preload=True, verbose=False)
    data = raw.get_data()
    sfreq = raw.info["sfreq"]
    if not np.all(np.isfinite(data)):
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    return data, sfreq


def cov_to_corr(data: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf → corr 矩阵。"""
    cov = Covariances(estimator="lwf").fit_transform(data[np.newaxis, ...])[0]
    return apply_flavor(cov, "corr")


def one_band_metrics(data_rest, data_task, sfreq, band):
    """返回 (mss_raw, rest_split, task_split)。data 均为 bandpass 后的 2D。"""
    l, h = BANDS[band]
    fr = bandpass_filter(data_rest, sfreq, l, h)
    ft = bandpass_filter(data_task, sfreq, l, h)

    n_r, n_t = fr.shape[1], ft.shape[1]
    hr, ht = n_r // 2, n_t // 2
    if hr < N_CHAN * 10 or ht < N_CHAN * 10:
        return np.nan, np.nan, np.nan

    # full MSS（原始数据）
    mss_raw = affine_invariant_distance(cov_to_corr(fr), cov_to_corr(ft))
    # within-rest split-half
    r1, r2 = fr[:, :hr], fr[:, hr:2 * hr]
    rest_split = affine_invariant_distance(cov_to_corr(r1), cov_to_corr(r2))
    # within-task split-half
    t1, t2 = ft[:, :ht], ft[:, ht:2 * ht]
    task_split = affine_invariant_distance(cov_to_corr(t1), cov_to_corr(t2))
    return mss_raw, rest_split, task_split


def find_set_path(release: int, sid: str, task: str) -> Path | None:
    rel_dir = DATA_ROOT / f"HBN-Release{release}-{RELEASES[release]['dataset']}"
    eeg_dir = rel_dir / sid / "eeg"
    if not eeg_dir.is_dir():
        return None
    cands = sorted(eeg_dir.glob(f"{sid}_task-{task}*_eeg.set"))
    return cands[0] if cands else None


def find_clean_fif(sid: str, task: str) -> Path | None:
    p = PREPROC_DIR / f"{sid}_task-{task}_clean.fif"
    return p if p.is_file() else None


def subject_list(seq: str) -> list[tuple[str, int]]:
    d = np.load(ANALYSIS_DIR / f"mss_per_subject_seq{seq}.npz", allow_pickle=True)
    sids = d["subject_ids"]
    rels = d["releases"].astype(int)
    return [(str(s), int(r)) for s, r in zip(sids, rels)]


def process_one(sid: str, release: int, task: str, source: str = "raw") -> dict | None:
    if source == "clean":
        tpath = find_clean_fif(sid, task)
        rpath = find_clean_fif(sid, REST_TASK)
        loader = load_clean_fif
    else:
        tpath = find_set_path(release, sid, task)
        rpath = find_set_path(release, sid, REST_TASK)
        loader = load_raw_set
    if tpath is None or rpath is None:
        return None
    try:
        d_task, sfreq_t = loader(tpath)
        d_rest, sfreq_r = loader(rpath)
    except Exception as exc:
        logger.warning("%s load fail: %s", sid, exc)
        return None
    if d_task.shape[0] != N_CHAN or d_rest.shape[0] != N_CHAN:
        return None
    assert abs(sfreq_t - sfreq_r) < 1e-9
    sfreq = sfreq_t

    row = {"subject_id": sid, "release": release,
           "dur_rest_s": d_rest.shape[1] / sfreq,
           "dur_task_s": d_task.shape[1] / sfreq}
    for band in BAND_ORDER:
        try:
            mss_raw, rest_split, task_split = one_band_metrics(d_rest, d_task, sfreq, band)
        except Exception:
            mss_raw = rest_split = task_split = np.nan
        row[f"mss_raw_{band}"] = mss_raw
        row[f"rest_split_{band}"] = rest_split
        row[f"task_split_{band}"] = task_split
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", choices=["6", "8"], default="6")
    ap.add_argument("--source", choices=["raw", "clean"], default="raw")
    ap.add_argument("--limit", type=int, default=None, help="仅前 N 个被试（试点）")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()

    task = SEQ6_TASK if args.seq == "6" else SEQ8_TASK
    subs = subject_list(args.seq)
    if args.limit:
        subs = subs[: args.limit]
    logger.info("seq%s: %d subjects, task=%s, source=%s",
                args.seq, len(subs), task, args.source)

    tag = "clean" if args.source == "clean" else "raw"
    out_csv = ANALYSIS_DIR / f"split_half_{tag}_seq{args.seq}.csv"
    summ_csv = ANALYSIS_DIR / f"split_half_{tag}_summary_seq{args.seq}.csv"

    def worker(item):
        sid, rel = item
        return process_one(sid, rel, task, args.source)

    rows = []
    if args.jobs > 1:
        from multiprocessing import Pool
        with Pool(args.jobs) as pool:
            for r in pool.imap_unordered(worker, subs):
                if r is not None:
                    rows.append(r)
    else:
        for it in subs:
            r = worker(it)
            if r is not None:
                rows.append(r)
            if len(rows) and len(rows) % 10 == 0:
                logger.info("  done %d subjects", len(rows))

    if not rows:
        logger.error("no valid subjects")
        sys.exit(1)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    logger.info("saved %s (%d rows)", out_csv, len(df))

    summ = []
    for b in BAND_ORDER:
        for metric in ("mss_raw", "rest_split", "task_split"):
            col = f"{metric}_{b}"
            v = df[col].dropna()
            summ.append({
                "band": b, "metric": metric, "n": int(len(v)),
                "median": float(v.median()) if len(v) else np.nan,
                "iqr_low": float(v.quantile(0.25)) if len(v) else np.nan,
                "iqr_high": float(v.quantile(0.75)) if len(v) else np.nan,
            })
    summ_df = pd.DataFrame(summ)
    summ_df.to_csv(summ_csv, index=False)
    logger.info("\n" + summ_df.to_string(index=False))
    print("\nDone.")


if __name__ == "__main__":
    main()