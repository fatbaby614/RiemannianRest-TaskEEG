# -*- coding: utf-8 -*-
"""verify_aird_batch.py — 批量 AIRD 与逐对实现的一致性与性能核验（修正版）

修正记录：早先版本把 A、B 加载成同一个数组（AIRD(A,A)≈0），"相对偏差"
的分母趋零导致 5.958e+01 的假警报。本版用真正的 rest↔task 配对（按
subject 对齐），并启用单线程 BLAS（见 threads.py，128×128 小矩阵上
MKL 16 线程比单线程慢 ~11×）。
"""
import os
import sys
import time

sys.path.insert(0, r"d:\TanHuangWork\HBN2\code")
sys.stdout.reconfigure(line_buffering=True)

import threads
import numpy as np

from utils_geom import affine_invariant_distance, affine_invariant_distance_batch

FEAT = r"D:\TanHuangWork\HBN2\data\features_nofloor"
BAND = 2  # alpha


def load(prefix, band):
    fs = sorted(os.path.join(FEAT, f) for f in os.listdir(FEAT) if f.startswith(prefix))
    d = [np.load(f, allow_pickle=True) for f in fs]
    cov = np.concatenate([x["covmats"][:, band] for x in d], 0)
    sids = np.concatenate([x["subject_ids"] for x in d])
    return cov, sids


def main():
    R, sr = load("RestingState", BAND)
    T, st = load("seqLearning6target", BAND)
    common = np.intersect1d(sr, st)
    A = R[np.isin(sr, common)]
    B = T[np.isin(st, common)]
    print(f"threads.report() = {threads.report()}   n={len(A)}")

    t0 = time.time()
    pair = np.array([affine_invariant_distance(A[i], B[i]) for i in range(len(A))])
    t_pair = time.time() - t0

    t0 = time.time()
    batch = affine_invariant_distance_batch(A, B)
    t_batch = time.time() - t0

    dev = np.abs(pair - batch) / np.maximum(np.abs(pair), 1e-300)
    print(f"逐对 scipy   {t_pair:6.2f}s   批量 {t_batch:6.2f}s   "
          f"加速 {t_pair / t_batch:.1f}x")
    print(f"AIRD 范围 [{pair.min():.4f}, {pair.max():.4f}]   "
          f"最大相对偏差 {dev.max():.3e}   中位 {np.median(dev):.3e}")
    # 原始 nofloor 矩阵条件数可达 1e6，κ·eps 量级的浮点噪声（~1e-8）不可避免；
    # 主分析口径 corr 下实测 max < 5e-10。阈值取 1e-7。
    assert dev.max() < 1e-7, "批量与逐对不一致"
    print("PASS")


if __name__ == "__main__":
    main()
