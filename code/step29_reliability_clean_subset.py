# -*- coding: utf-8 -*-
r"""
step29_reliability_clean_subset.py — 为分半信度基线在本地对原始 .set 跑完整清理

与主分析 step01 完全一致的清理口径（ICA + 坏道 + FIR 滤波 + notch + 平均重参考），
但对齐 mss_per_subject_seq{6,8} 的前 N 名被试，rest 与 seq 任务成对处理，
输出到 PREPROC_DIR（可被 step28 用 --source clean 读取）。

用法：
    python step29_reliability_clean_subset.py --seq 6 --limit 20 --jobs 4
"""
from __future__ import annotations
import argparse
import time

import numpy as np

import step01_preprocess as s01
from config import ANALYSIS_DIR, PREPROC_DIR, RELEASES, REST_TASK, SEQ6_TASK, SEQ8_TASK

from utils import setup_logging

logger = setup_logging("step29_clean_subset", to_file=False)


def subject_list(seq: str) -> list[tuple[str, int]]:
    d = np.load(ANALYSIS_DIR / f"mss_per_subject_seq{seq}.npz", allow_pickle=True)
    return [(str(s), int(r)) for s, r in zip(d["subject_ids"], d["releases"].astype(int))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", choices=["6", "8"], default="6")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    task = SEQ6_TASK if args.seq == "6" else SEQ8_TASK
    subs = subject_list(args.seq)[: args.limit]

    t0 = time.time()
    n_ok = n_fail = 0

    def work(item):
        sid, rel = item
        rel_root = s01.DATA_ROOT / f"HBN-Release{rel}-{RELEASES[rel]['dataset']}"
        out_dir = PREPROC_DIR
        ok_r = s01.preprocess_one(sid, REST_TASK, None, rel_root,
                                  out_dir / f"{sid}_task-{REST_TASK}_clean.fif",
                                  args.overwrite)
        ok_t = s01.preprocess_one(sid, task, None, rel_root,
                                  out_dir / f"{sid}_task-{task}_clean.fif",
                                  args.overwrite)
        return sid, ok_r, ok_t

    if args.jobs > 1:
        from multiprocessing import Pool
        with Pool(args.jobs) as pool:
            for sid, ok_r, ok_t in pool.imap_unordered(work, subs):
                n_ok += (1 if ok_r else 0) + (1 if ok_t else 0)
                n_fail += (0 if ok_r else 1) + (0 if ok_t else 1)
                logger.info("  %s: rest=%s task=%s", sid, ok_r, ok_t)
    else:
        for item in subs:
            sid, ok_r, ok_t = work(item)
            n_ok += (1 if ok_r else 0) + (1 if ok_t else 0)
            n_fail += (0 if ok_r else 1) + (0 if ok_t else 1)
            logger.info("  %s: rest=%s task=%s (%.1f min)", sid, ok_r, ok_t,
                        (time.time() - t0) / 60)

    logger.info("DONE seq%s: %d ok, %d fail (%.1f min)",
                args.seq, n_ok, n_fail, (time.time() - t0) / 60)


if __name__ == "__main__":
    main()