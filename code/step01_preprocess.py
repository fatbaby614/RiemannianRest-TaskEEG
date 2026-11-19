# -*- coding: utf-8 -*-
r"""
step01_preprocess.py — HBN-课题2 全任务预处理（2026-08-25 完全重写版）

输入：HBN 原始 BIDS 数据（DATA_ROOT/HBN-Release{N}-ds{...}/sub-XXX/eeg/）
输出：PREPROC_DIR/sub-XXX_task-<task>[_run-N]_clean.fif

覆盖任务：
  RestingState          — 单 run
  seqLearning6target    — 单 run
  seqLearning8target    — 单 run
  symbolSearch          — 单 run（从 symbolSearch_start onset 到数据尾）
  surroundSupp          — 重复 2 run（ICC 实验1 所需）

每个被试每个任务独立处理，多进程并发。

用法：
    python step01_preprocess.py --task RestingState --jobs 12 --overwrite
    python step01_preprocess.py --task all --jobs 12
    python step01_preprocess.py --task all --releases 1,2,3 --jobs 12

环境变量：
    HBN_DATA_ROOT     数据根目录（默认：Windows=E:\datasets\HBN, Linux=...）
    HBN_PREPROC_DIR   输出目录（默认：<DATA_ROOT>/results/preprocessed）
"""
from __future__ import annotations
import argparse
import logging
import multiprocessing as mp
import os
import re
import sys
import time
from datetime import datetime as _dt
from pathlib import Path

import numpy as np
import pandas as pd

# ── 全部路径/常量从 config 导入（避免硬编码） ─────────────────────────────
from config import (
    DATA_ROOT, PREPROC_DIR, RELEASES, RELEASES_TO_PROCESS,
    SFREQ, N_CHANNELS, REREFERENCE, MONTAGE, CHANNEL_NAMES,
    EOG_PROXY_CHANNELS, BANDPASS_LOW, BANDPASS_HIGH, NOTCH_FREQ,
    ICA_N_COMPONENTS, ICA_METHOD, ICA_RANDOM_STATE, ICA_MAX_VARIANCE_LOSS,
    BAD_CH_STD_FACTOR, BAD_CH_CORR_THRESHOLD, MAX_BAD_CH_RATIO,
    REST_TASK, SEQ6_TASK, SEQ8_TASK, SYMBOL_TASK, SURROUND_TASK,
    LOG_DIR,
)

import mne
mne.set_log_level("WARNING")

# ── 任务配置表 ────────────────────────────────────────────────────────────
TASKS = {
    REST_TASK:    {"run": None, "marker": None, "segment": "full"},
    SEQ6_TASK:    {"run": None, "marker": None, "segment": "full"},
    SEQ8_TASK:    {"run": None, "marker": None, "segment": "full"},
    SYMBOL_TASK:  {"run": None, "marker": "symbolSearch_start",
                   "segment": "from_marker_to_end"},
    SURROUND_TASK: {"run": [1, 2], "marker": "surroundSuppB1_start",
                    "segment": "from_marker_to_end"},
}

# ── 先确保目录存在（Logger 初始化需要） ───────────────────────────────────
LOG_DIR.mkdir(parents=True, exist_ok=True)
PREPROC_DIR.mkdir(parents=True, exist_ok=True)

# ── Logger ────────────────────────────────────────────────────────────────
logger = logging.getLogger("step01_preprocess")
logger.setLevel(logging.DEBUG)
logger.handlers.clear()
fh = logging.FileHandler(LOG_DIR / f"step01_preprocess_{_dt.now():%Y%m%d_%H%M%S}.log",
                         encoding="utf-8")
fh.setLevel(logging.DEBUG)
fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                                  datefmt="%Y-%m-%d %H:%M:%S"))
logger.addHandler(fh)
ch = logging.StreamHandler(sys.stdout)
ch.setLevel(logging.INFO)
ch.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                                  datefmt="%Y-%m-%d %H:%M:%S"))
logger.addHandler(ch)
logger.info(f"Log file: {fh.baseFilename}")
logger.info(f"DATA_ROOT   = {DATA_ROOT}")
logger.info(f"PREPROC_DIR = {PREPROC_DIR}")


# ── 预处理核心函数（与 HBN/code/step01_preprocess.py 行为一致） ──────────

def detect_bad_channels(raw) -> tuple[list[str], float]:
    """两遍统计坏通道检测：std + 相关性。返回 (bad_names, ratio)。"""
    from scipy.stats import pearsonr
    data = raw.get_data()
    stds = np.std(data, axis=1)
    med_std = np.median(stds)
    bad = set()
    for i, s in enumerate(stds):
        if s > BAD_CH_STD_FACTOR * med_std or s < 0.1 * med_std:
            bad.add(raw.ch_names[i])
    good_idx = [i for i in range(data.shape[0]) if raw.ch_names[i] not in bad]
    if len(good_idx) < 10:
        return list(bad), len(bad) / raw.info["nchan"]
    global_mean = np.mean(data[good_idx, :], axis=0)
    for i in good_idx:
        try:
            r, _ = pearsonr(data[i], global_mean)
            if abs(r) < BAD_CH_CORR_THRESHOLD:
                bad.add(raw.ch_names[i])
        except Exception:
            bad.add(raw.ch_names[i])
    return list(bad), len(bad) / raw.info["nchan"]


def add_eog_proxy(raw):
    """从额叶电极合成 EOG 代理通道。"""
    avail = [ch for ch in EOG_PROXY_CHANNELS if ch in raw.ch_names]
    if not avail:
        logger.warning("  No EOG proxy channels found, skipping EOG detection")
        return raw
    eog_data = raw.copy().pick(avail).get_data()
    eog_avg = eog_data.mean(axis=0, keepdims=True)
    eog_info = mne.create_info(["EOG"], raw.info["sfreq"], ch_types=["eog"])
    eog_raw = mne.io.RawArray(eog_avg, eog_info, verbose=False)
    raw.add_channels([eog_raw], force_update_info=True)
    return raw


def apply_ica(raw) -> tuple[object, int, float]:
    """FastICA + EOG 检测；失败时返回原 raw。"""
    raw_ica = raw.copy().filter(l_freq=1.0, h_freq=None, verbose=False)
    data = raw_ica.get_data()
    if not np.all(np.isfinite(data)):
        n_bad = int(np.sum(~np.isfinite(data)))
        logger.warning("  ICA: replacing %d non-finite values with 0", n_bad)
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        raw_ica._data = data

    ica = mne.preprocessing.ICA(
        n_components=min(ICA_N_COMPONENTS, raw_ica.info["nchan"] - 1),
        method=ICA_METHOD, random_state=ICA_RANDOM_STATE, max_iter=500,
    )
    try:
        ica.fit(raw_ica)
    except Exception as exc:
        logger.warning("  ICA fit failed (%s), skipping ICA", exc)
        return raw, 0, 0.0

    eog_indices, _ = ica.find_bads_eog(raw_ica, ch_name="EOG")
    ica.exclude = eog_indices

    var_explained = ica.pca_explained_variance_
    total_var = var_explained.sum()
    excluded_var = var_explained[eog_indices].sum() if eog_indices else 0.0
    variance_lost = excluded_var / total_var if total_var > 0 else 0.0

    # 优先用 mne_icalabel 解释方差（项目原设计）
    try:
        from mne_icalabel import label_components
        ica_explained = ica.get_explained_variance_ratio(
            raw, components=eog_indices) if eog_indices else []
        variance_lost = float(np.sum(ica_explained)) if ica_explained else variance_lost
    except Exception:
        pass  # 自动 fallback 到 PCA 估计

    ica.apply(raw)
    return raw, len(eog_indices), variance_lost


def extract_task_segment(raw, events_tsv: Path, marker: str | None):
    """从 marker onset 到数据尾；marker=None 时返回整个 raw。"""
    if marker is None:
        return raw.copy()
    df = pd.read_csv(events_tsv, sep="\t", na_values=["n/a"])
    onsets = df.loc[df["value"] == marker, "onset"].dropna().values
    if len(onsets) == 0:
        return None
    tmin = onsets[0]
    raw_max = raw.times[-1]
    if tmin >= raw_max:
        return None
    return raw.copy().crop(tmin=tmin, tmax=raw_max)


def find_data_files(rel_root: Path, sid: str, task: str, run: int | None) -> tuple[Path | None, Path | None]:
    """根据被试/任务/run 找 .set 与 events.tsv。"""
    eeg_dir = rel_root / sid / "eeg"
    if not eeg_dir.is_dir():
        return None, None
    pat = f"{sid}_task-{task}"
    if run is not None:
        pat += f"_run-{run}"
    set_files = list(eeg_dir.glob(pat + "*eeg.set"))
    evt_files = list(eeg_dir.glob(pat + "*events.tsv"))
    set_path = set_files[0] if set_files else None
    evt_path = evt_files[0] if evt_files else None
    return set_path, evt_path


def preprocess_one(sid: str, task: str, run: int | None,
                   rel_root: Path, out_fif: Path, overwrite: bool) -> bool:
    """单个被试预处理。返回是否成功。"""
    if out_fif.exists() and not overwrite:
        logger.debug("  %s / %s run%s — exists, skip",
                     sid, task, run if run else "")
        return True

    set_path, evt_path = find_data_files(rel_root, sid, task, run)
    if set_path is None:
        logger.warning("  %s — .set not found (task=%s run=%s)",
                       sid, task, run if run else "")
        return False
    if evt_path is None:
        logger.warning("  %s — events.tsv not found", sid)
        return False

    try:
        # 1. 加载
        raw = mne.io.read_raw_eeglab(str(set_path), preload=True, verbose=False)
        if "Cz" in raw.ch_names:
            raw.drop_channels(["Cz"])
        extra = [ch for ch in raw.ch_names if ch not in set(CHANNEL_NAMES)]
        if extra:
            raw.drop_channels(extra)
        # 2. montage
        raw.set_montage(mne.channels.make_standard_montage(MONTAGE), verbose=False)
        # 3. 坏通道
        bad_chs, bad_ratio = detect_bad_channels(raw)
        if bad_ratio > MAX_BAD_CH_RATIO:
            logger.warning("  %s — bad ratio %.0f%%, EXCLUDED",
                           sid, bad_ratio * 100)
            return False
        if bad_chs:
            raw.info["bads"] = bad_chs
            raw.interpolate_bads(verbose=False)
        # 4. 重参考
        raw.set_eeg_reference(REREFERENCE, verbose=False)
        # 5. 滤波 + notch
        raw.filter(l_freq=BANDPASS_LOW, h_freq=BANDPASS_HIGH,
                   method="fir", phase="zero", verbose=False)
        raw.notch_filter(freqs=NOTCH_FREQ, method="fir", verbose=False)
        # 6. ICA
        raw = add_eog_proxy(raw)
        raw, n_excl, var_lost = apply_ica(raw)
        if "EOG" in raw.ch_names:
            raw.drop_channels(["EOG"])
        if var_lost > ICA_MAX_VARIANCE_LOSS:
            logger.warning("  %s — ICA var loss %.1f%%, EXCLUDED",
                           sid, var_lost * 100)
            return False
        # 7. 分段
        cfg = TASKS[task]
        marker = cfg["marker"] if cfg["segment"] == "from_marker_to_end" else None
        cleaned = extract_task_segment(raw, evt_path, marker)
        if cleaned is None or cleaned.n_times < 50_000:
            logger.warning("  %s — insufficient segment data", sid)
            return False
        # 8. 保存
        cleaned.save(str(out_fif), overwrite=True, verbose=False)
        logger.info("  %s / %s run%s — OK (%.1f s)",
                    sid, task, run if run else "", cleaned.times[-1])
        return True
    except Exception as exc:
        logger.error("  %s / %s run%s — ERROR: %s",
                     sid, task, run if run else "", exc)
        return False


# ── 并发 worker ────────────────────────────────────────────────────────────
_g_overwrite = False


def _init_worker(overwrite: bool) -> None:
    global _g_overwrite
    _g_overwrite = overwrite


def _worker(args) -> tuple[str, str, int | None, bool]:
    sid, task, run, rel_root = args
    run_tag = f"_run-{run}" if run is not None else ""
    out_fif = PREPROC_DIR / f"{sid}_task-{task}{run_tag}_clean.fif"
    ok = preprocess_one(sid, task, run, rel_root, out_fif, _g_overwrite)
    return sid, task, run, ok


# ── 被试收集 ──────────────────────────────────────────────────────────────
def collect_subjects(task: str, releases: list[int]) -> list[tuple[str, int | None, Path]]:
    """返回 [(subject_id, run, release_root), ...]。

    白名单：
      1. participants.tsv 中 task 列 = 'available'
      2. 实际存在 .set 与 events.tsv 文件
    """
    cfg = TASKS[task]
    runs = cfg["run"] if cfg["run"] else [None]
    col_map = {
        REST_TASK: "RestingState",
        SEQ6_TASK: "seqLearning6target",
        SEQ8_TASK: "seqLearning8target",
        SYMBOL_TASK: "symbolSearch",
        SURROUND_TASK: "surroundSupp",  # surroundSupp_1 / surroundSupp_2 分别列
    }

    rows = []
    for r in releases:
        rel = DATA_ROOT / f"HBN-Release{r}-{RELEASES[r]['dataset']}"
        pt = rel / "participants.tsv"
        if not pt.exists():
            logger.warning("R%d: missing participants.tsv, skip", r)
            continue
        df = pd.read_csv(pt, sep="\t")
        sid_col = "participant_id"
        for _, row in df.iterrows():
            sid = row[sid_col]
            # 任务可用性检查
            if task == SURROUND_TASK:
                for run in (1, 2):
                    col = f"surroundSupp_{run}"
                    if col in df.columns and str(row.get(col, "")).lower() == "available":
                        set_p, evt_p = find_data_files(rel, sid, task, run)
                        if set_p and evt_p:
                            rows.append((sid, run, rel))
            else:
                col = col_map.get(task, task)
                if col in df.columns and str(row.get(col, "")).lower() == "available":
                    set_p, evt_p = find_data_files(rel, sid, task, None)
                    if set_p and evt_p:
                        rows.append((sid, None, rel))
    return rows


# ── main ──────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", default="all",
                    choices=["all"] + list(TASKS.keys()),
                    help="要处理的任务（默认 all 处理全部5 个任务）")
    ap.add_argument("--releases", default="all",
                    help="逗号分隔的 release 编号，如 '1,2,3'；默认 all")
    ap.add_argument("--jobs", type=int, default=1,
                    help="并行进程数（默认 1 = 串行）")
    ap.add_argument("--limit", type=int, default=None,
                    help="仅处理前 N 个被试（调试用）")
    ap.add_argument("--overwrite", action="store_true",
                    help="覆盖已存在的 fif 文件")
    args = ap.parse_args()

    if args.releases == "all":
        releases = RELEASES_TO_PROCESS
    else:
        releases = [int(x) for x in args.releases.split(",")]

    tasks = list(TASKS.keys()) if args.task == "all" else [args.task]

    total_ok = total_fail = 0
    t_start = time.time()
    for task in tasks:
        subs = collect_subjects(task, releases)
        if args.limit:
            subs = subs[:args.limit]
        logger.info("=== Task %s: %d (sub,run) pairs, jobs=%d ===",
                    task, len(subs), args.jobs)
        n_ok = n_fail = 0
        args_tuple = [(sid, task, run, rel) for sid, run, rel in subs]
        if args.jobs <= 1:
            for a in args_tuple:
                _, _, _, ok = _worker(a)
                if ok:
                    n_ok += 1
                else:
                    n_fail += 1
        else:
            pool = mp.Pool(processes=args.jobs, initializer=_init_worker,
                           initargs=(args.overwrite,))
            try:
                for _, _, _, ok in pool.imap_unordered(_worker, args_tuple, chunksize=1):
                    if ok:
                        n_ok += 1
                    else:
                        n_fail += 1
            finally:
                pool.close()
                pool.join()
        logger.info("Task %s done: %d ok, %d failed (%.1f min)",
                    task, n_ok, n_fail, (time.time() - t_start) / 60)
        total_ok += n_ok
        total_fail += n_fail

    logger.info("==== ALL DONE ====")
    logger.info("Total: %d ok, %d failed (%.1f min)",
                total_ok, total_fail, (time.time() - t_start) / 60)


if __name__ == "__main__":
    main()