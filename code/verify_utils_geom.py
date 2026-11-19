# -*- coding: utf-8 -*-
"""verify_utils_geom.py — utils_geom 的正确性验证

V1 Karcher 均值 vs pyriemann.mean_riemann（小规模，逐元素比对）
V2 AIRD 三实现一致性（广义特征值 / 白化 / logm）
V3 AIRD 尺度不变性
V4 相对地板的单位无关性
V5 真实数据上的收敛性与耗时
"""
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, r"d:\TanHuangWork\HBN2\code")
sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings("ignore")

from utils_geom import (rel_floor, karcher_mean, affine_invariant_distance,
                        trace_normalize)

FEAT = r"D:\TanHuangWork\HBN2\data\features_nofloor"


def load_rest():
    import glob
    files = sorted(glob.glob(os.path.join(FEAT, "RestingState_features_R*.npz")))
    return np.concatenate([np.load(f, allow_pickle=True)["covmats"] for f in files], 0)


def v1():
    print("=" * 70)
    print("V1 — Karcher 均值 vs pyriemann.mean_riemann")
    from pyriemann.geometry.mean import mean_riemann
    rest = load_rest()
    X = np.stack([rel_floor(C) for C in rest[:25, 2]])
    Xt = trace_normalize(X)
    M_pyr = mean_riemann(Xt, tol=1e-9, maxiter=500)
    t0 = time.time()
    M_our, it, crit = karcher_mean(X, tol=1e-9, maxiter=500)
    dt = time.time() - t0
    dev = np.linalg.norm(M_our - M_pyr, "fro") / np.linalg.norm(M_pyr, "fro")
    print(f"  pyriemann min_eig={np.linalg.eigvalsh(M_pyr).min():.6e}")
    print(f"  ours  it={it} crit={crit:.2e} min_eig={np.linalg.eigvalsh(M_our).min():.6e} ({dt:.2f}s)")
    print(f"  相对偏差 = {dev:.3e}  {'PASS' if dev < 1e-6 else 'FAIL'}")
    return dev < 1e-6


def v2():
    print("=" * 70)
    print("V2 — AIRD 三实现一致性（真实数据）")
    from scipy.linalg import logm as sp_logm
    rest = load_rest()
    A, B = rest[0, 2], rest[5, 2]

    def whitened(A, B):
        A = rel_floor(A); B = rel_floor(B)
        w, V = np.linalg.eigh(A)
        Ais = (V * (1.0 / np.sqrt(np.clip(w, 1e-300, None)))) @ V.T
        T = Ais @ B @ Ais
        M = 0.5 * (T + T.T)
        e = np.clip(np.linalg.eigvalsh(M), 1e-300, None)
        return float(np.sqrt(np.sum(np.log(e) ** 2)))

    def via_logm(A, B):
        A = rel_floor(A); B = rel_floor(B)
        w, V = np.linalg.eigh(A)
        Ais = (V * (1.0 / np.sqrt(np.clip(w, 1e-300, None)))) @ V.T
        M = np.real(sp_logm(Ais @ B @ Ais))
        return float(np.sqrt(np.sum(M ** 2)))

    v_gen = affine_invariant_distance(A, B)
    v_w = whitened(A, B)
    v_l = via_logm(A, B)
    print(f"  广义特征值 = {v_gen:.12f}")
    print(f"  白化 eigh  = {v_w:.12f}   rel dev = {abs(v_gen-v_w)/v_gen:.2e}")
    print(f"  scipy.logm = {v_l:.12f}   rel dev = {abs(v_gen-v_l)/v_gen:.2e}")
    ok = abs(v_gen - v_w) / v_gen < 1e-10 and abs(v_gen - v_l) / v_gen < 1e-8
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok


def v3():
    print("=" * 70)
    print("V3 — AIRD 尺度不变性（真实数据）")
    rest = load_rest()
    A, B = rest[0, 2], rest[5, 2]
    vals = [affine_invariant_distance(A * c, B * c) for c in (1e-6, 1.0, 1e6)]
    print(f"  c=1e-6,1,1e6 → {vals[0]:.10f} {vals[1]:.10f} {vals[2]:.10f} "
          f"spread={max(vals)-min(vals):.2e}")
    ok = (max(vals) - min(vals)) / vals[1] < 1e-9
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok


def v4():
    print("=" * 70)
    print("V4 — 相对地板的单位无关性")
    rest = load_rest()
    A = rest[0, 2]
    A_v2 = A * 1e-12
    r1 = rel_floor(A, 1e-10)
    r2 = rel_floor(A_v2, 1e-10)
    off1 = np.linalg.eigvalsh(r1).min() - np.linalg.eigvalsh(A).min()
    off2 = np.linalg.eigvalsh(r2).min() - np.linalg.eigvalsh(A_v2).min()
    ratio = off1 / off2 if off2 != 0 else np.nan
    print(f"  地板偏移(μV²) = {off1:.6e}；地板偏移(V²) = {off2:.6e}；比值 = {ratio:.6e} (应=1e12)")
    ok = abs(ratio / 1e12 - 1) < 1e-6
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok


def v5():
    print("=" * 70)
    print("V5 — 真实数据 n=380：收敛 / SPD / 耗时")
    rest = load_rest()
    for bi, band in enumerate(["delta", "theta", "alpha", "beta", "gamma"]):
        t0 = time.time()
        M, it, crit = karcher_mean(rest[:380, bi], tol=1e-9, maxiter=200)
        dt = time.time() - t0
        e = np.linalg.eigvalsh(M)
        print(f"  {band:6s} it={it:3d} crit={crit:.2e} min_eig={e.min():.4e} "
              f"cond={e.max()/max(e.min(),1e-300):.3e} trace={np.trace(M):.2f} ({dt:.1f}s)",
              flush=True)


if __name__ == "__main__":
    res = [v1(), v2(), v3(), v4()]
    v5()
    print("=" * 70)
    print("V1-V4 全部 PASS" if all(res) else "存在 FAIL")
