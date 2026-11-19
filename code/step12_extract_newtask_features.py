# -*- coding: utf-8 -*-
r"""
step12_extract_newtask_features.py — 为 symbolSearch / surroundSupp 生成特征 npz。

输入：PREPROC_DIR/sub-XXX_task-<task>[_run-N]_clean.fif（step01 输出）
输出（FEATURE_DIR/）：
    symbolSearch_features_all.npz       —— 实验2 Task Gradient 所需
    surroundSupp_features_run-1.npz     —— 实验1 ICC 稳定性所需
    surroundSupp_features_run-2.npz

特征计算：5 频段 Ledoit-Wolf 协方差矩阵（与主分析一致 eps=1e-10）

用法：
    python step12_extract_newtask_features.py --task symbolSearch
    python step12_extract_newtask_features.py --task surroundSupp
    python step12_extract_newtask_features.py --task both
"""
from __future__ import annotations
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from pyriemann.estimation import Covariances
except ImportError:
    print("[FATAL] pyriemann not installed. pip install pyriemann", file=sys.stderr)
    sys.exit(1)

import mne
mne.set_log_level("ERROR")

from config import (
    BANDS, BAND_ORDER, PREPROC_DIR, FEATURE_DIR, DATA_ROOT,
    RELEASES, RELEASES_TO_PROCESS, CBCL_VARS,
)
from utils import setup_logging, regularize_spd

logger = setup_logging("step12_extract_newtask_features")


def bandpass_filter(data: np.ndarray, sfreq: float, l_freq: float, h_freq: float) -> np.ndarray:
    """Butterworth band-pass（与主分析一致：order=4, ftype='butter'）。"""
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [l_freq, h_freq], btype="bandpass", fs=sfreq, output="sos")
    return sosfiltfilt(sos, data, axis=1)


def compute_covariance(data_2d: np.ndarray, sfreq: float) -> np.ndarray:
    """Ledoit-Wolf shrinkage + 轻量正则化。"""
    data_3d = data_2d[np.newaxis, ...]
    cov = Covariances(estimator="lwf").fit_transform(data_3d)
    return regularize_spd(cov[0], eps=1e-10)


def load_metadata() -> pd.DataFrame:
    """跨 release 合并 participants.tsv。"""
    rows = []
    for r in RELEASES_TO_PROCESS:
        rel = DATA_ROOT / f"HBN-Release{r}-{RELEASES[r]['dataset']}"
        pt = rel / "participants.tsv"
        if not pt.exists():
            continue
        df = pd.read_csv(pt, sep="\t")
        df["source_release"] = r
        rows.append(df)
    if not rows:
        raise RuntimeError(f"No participants.tsv found under {DATA_ROOT}")
    df = pd.concat(rows, ignore_index=True)
    df["participant_id"] = df["participant_id"].astype(str)
    return df


def compute_one_fif(fif: Path) -> np.ndarray | None:
    """返回 (5, 128, 128) 协方差矩阵。失败返回 None。"""
    try:
        raw = mne.io.read_raw_fif(str(fif), preload=True, verbose=False)
        data = raw.get_data()
        sfreq = raw.info["sfreq"]
        if not np.all(np.isfinite(data)):
            data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        covmats = np.zeros((5, 128, 128))
        for b, band in enumerate(BAND_ORDER):
            l, h = BANDS[band]
            filtered = bandpass_filter(data, sfreq, l, h)
            covmats[b] = compute_covariance(filtered, sfreq)
        return covmats
    except Exception as exc:
        logger.warning(f"{fif.name}: {exc}")
        return None


def collect_fifs(task: str) -> list[tuple[str, str | None, Path]]:
    """返回 [(subject_id, run_or_None, fif_path), ...]"""
    out = []
    if task == "symbolSearch":
        for f in sorted(PREPROC_DIR.glob("*_task-symbolSearch_clean.fif")):
            sid = f.name.split("_task-")[0]
            out.append((sid, None, f))
    else:  # surroundSupp
        for f in sorted(PREPROC_DIR.glob("*_task-surroundSupp_run-*_clean.fif")):
            sid = f.name.split("_task-")[0]
            m = re.search(r"_run-(\d)", f.name)
            run = m.group(1) if m else None
            out.append((sid, run, f))
    return out


def build_feature_npz(fif_list, meta: pd.DataFrame, run_filter: str | None = None) -> dict | None:
    """对 fif_list（可按 run 过滤）计算特征并合并元数据。"""
    meta_map = meta.set_index("participant_id")
    sids, covs = [], []
    for sid, run, fif in fif_list:
        if run_filter and run != run_filter:
            continue
        cov = compute_one_fif(fif)
        if cov is None:
            continue
        sids.append(sid)
        covs.append(cov)
    if not sids:
        return None
    sids = np.array(sids)
    covs = np.stack(covs)

    ages = np.full(len(sids), np.nan, dtype=float)
    sexes = np.array(["n/a"] * len(sids), dtype=object)
    rels = np.full(len(sids), np.nan, dtype=float)
    cbcl = {v: np.full(len(sids), np.nan, dtype=float) for v in CBCL_VARS}
    for i, sid in enumerate(sids):
        if sid not in meta_map.index:
            continue
        row = meta_map.loc[sid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        for col, target in [("age", ages), ("sex", sexes), ("source_release", rels)]:
            if col in row.index:
                v = row[col]
                if target is ages or target is rels:
                    try:
                        target[i] = float(v)
                    except (TypeError, ValueError):
                        pass
                else:
                    if isinstance(v, str) and v:
                        target[i] = v
                    elif not pd.isna(v):
                        target[i] = str(v)
        for v in CBCL_VARS:
            if v in row.index:
                try:
                    cbcl[v][i] = float(row[v])
                except (TypeError, ValueError):
                    pass
    return {
        "covmats": covs,
        "subject_ids": sids,
        "ages": ages,
        "sexes": sexes,
        "releases": rels,
        "band_names": np.array(BAND_ORDER),
        **cbcl,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["symbolSearch", "surroundSupp", "both"],
                    default="both")
    ap.add_argument("--releases", default=None,
                    help="逗号分隔 release 列表；默认全部")
    args = ap.parse_args()

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    meta = load_metadata()
    # 可选 release 过滤（支持 'all' 表示全部）
    if args.releases and args.releases.strip().lower() != "all":
        wanted = {int(r) for r in args.releases.split(",") if r.strip().isdigit()}
        if wanted:
            meta = meta[meta["source_release"].isin(wanted)]
            logger.info(f"Filtered to releases {sorted(wanted)}: {len(meta)} participants")
        else:
            logger.warning(f"--releases={args.releases} 解析为空，处理全部")
    tasks = ["symbolSearch", "surroundSupp"] if args.task == "both" else [args.task]

    for task in tasks:
        fif_list = collect_fifs(task)
        logger.info(f"{task}: {len(fif_list)} fif files")
        if task == "symbolSearch":
            d = build_feature_npz(fif_list, meta)
            if d:
                path = FEATURE_DIR / "symbolSearch_features_all.npz"
                np.savez_compressed(path, **d)
                logger.info(f"saved {path} ({len(d['subject_ids'])} subjects, "
                            f"covmats {d['covmats'].shape})")
            else:
                logger.warning("no subjects for symbolSearch")
        else:
            for run in ("1", "2"):
                d = build_feature_npz(fif_list, meta, run_filter=run)
                if d:
                    path = FEATURE_DIR / f"surroundSupp_features_run-{run}.npz"
                    np.savez_compressed(path, **d)
                    logger.info(f"saved {path} ({len(d['subject_ids'])} subjects, "
                                f"covmats {d['covmats'].shape})")
                else:
                    logger.warning(f"no subjects for surroundSupp run-{run}")
    print("\nDone.")


if __name__ == "__main__":
    main()