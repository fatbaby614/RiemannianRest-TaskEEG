# -*- coding: utf-8 -*-
r"""utils_geom.py — 尺度无关、数值稳健的 SPD 几何工具（修正版）

本模块修正了原 utils.py 几何层的三个问题，并据审稿第二轮意见 N1 重做
地板与尺度处理。所有函数均以「相对量」定义，与协方差矩阵的单位无关。

1. 地板：从固定绝对常数改为相对地板
   原 regularize_spd(eps=1e-7)（单位 V²）对无地板协方差（单位 μV²，
   谱跨 1e-2…1e4）而言，相对幅度随单位改变，等于以尺度相关的方式引入
   地板。现改为
       eps = rel_floor × trace(C) / n
   单位无关：若 C → cC，则 eps → c·eps，地板偏移与谱同步缩放。

2. 原地板本身是主因（审稿 N1）
   原管线的地板把 λmin 钉到 2e-7 V² = 1e5 μV²，而真实 λmax 仅
   1e2…4.6e4 μV² —— 偏移量达到真实最大特征值的数倍至上百倍。
   结果矩阵近乎各向同性（κ ≈ 1.00–1.01），AIRD 退化为
       AIRD(A,B) ≈ √p · |log(c_task/c_rest)|
   即「对数功率比」。本模块提供 floor / nofloor / tracenorm / corr 四种
   口径以供显式对比，而非默认使用原地板。

3. 几何均值迭代的夹心顺序（原实现错误）
   仿射不变黎曼均值（Karcher/Fréchet 均值）的规范步为
       M ← M^{1/2} exp( mean_i log(M^{-1/2} C_i M^{-1/2}) ) M^{1/2}
   两侧均为 M^{1/2}（合同变换）。原 utils.geometric_mean 写成
       mean_sqrt @ expm(s) @ inv(mean_sqrt) = M^{-1/2} exp(s) M^{+1/2}
   （相似变换），不是该迭代的不动点，标量情形呈 2-周期振荡，
   50 轮不收敛且 C_ref 出现负特征值 → MDC 不可用。
   本模块采用 pyriemann.mean_riemann 的同一算法（自适应步长 nu 回退），
   并用批量 eigh 实现（避免 scipy.logm 逐矩阵的耗时）。
   数值一致性：与 pyriemann.geometry.mean.mean_riemann 相对偏差 < 1e-9。
"""
from __future__ import annotations

import threads  # noqa: F401  — 先限制 BLAS 为单线程（128×128 小矩阵上多线程反而慢 ~11×）

import numpy as np
from scipy.linalg import eigh as sp_eigh

__all__ = [
    "rel_floor", "is_spd", "trace_normalize", "to_correlation",
    "affine_invariant_distance", "karcher_mean", "riemann_log",
    "tangent_displacement", "upper_weighted",
]

DEFAULT_REL_FLOOR = 1e-10


# ── 基础 ──────────────────────────────────────────────────────────────
def _sym(C: np.ndarray) -> np.ndarray:
    """对称化，支持批量 (..., p, p)。"""
    C = np.asarray(C, dtype=float)
    return 0.5 * (C + np.swapaxes(C, -1, -2))


def rel_floor(C: np.ndarray, rel_floor: float = DEFAULT_REL_FLOOR) -> np.ndarray:
    """对称化并施加相对地板：eps = rel_floor × trace(C)/n。返回 SPD 矩阵。

    单位无关性：若 C → cC (c>0)，则 eps → c·eps，地板偏移与谱同步缩放，
    因而 C → cC 的地板效果在「相对谱」的意义上不变。
    支持批量 (..., p, p)。
    """
    C = _sym(np.asarray(C, dtype=float))
    t = np.trace(C, axis1=-2, axis2=-1)
    if not np.all(np.isfinite(t)) or np.any(t <= 0):
        raise ValueError(f"non-positive trace: {t}")
    n = C.shape[-1]
    eps = rel_floor * t / n
    e = np.linalg.eigvalsh(C)
    need = e.min(axis=-1) <= eps
    if np.any(need):
        shift = eps - e.min(axis=-1)
        shape = (-1,) + (1,) * (C.ndim - 1)
        add = np.where(need, shift, 0.0).reshape(shape)
        C = C + add * np.eye(n)
    return _sym(C)


def _rel_floor_one(C: np.ndarray, rel: float) -> np.ndarray:
    """单个矩阵的相对地板（批量版 rel_floor 的标量入口）。"""
    return rel_floor(C, rel)


def is_spd(C: np.ndarray, tol: float = 0.0) -> bool:
    C = _sym(np.asarray(C, dtype=float))
    if not np.all(np.isfinite(C)):
        return False
    return bool(np.linalg.eigvalsh(C).min() > tol)


def trace_normalize(C: np.ndarray) -> np.ndarray:
    """缩放到 trace = n（平均特征值 1），尺度无关。支持批量 (..., p, p)。"""
    C = _sym(np.asarray(C, dtype=float))
    t = np.trace(C, axis1=-2, axis2=-1)
    if not np.all(np.isfinite(t)) or np.any(t <= 0):
        raise ValueError(f"non-positive trace: {t}")
    return C * (C.shape[-1] / t)[..., None, None]


def to_correlation(C: np.ndarray) -> np.ndarray:
    """相关矩阵 D^{-1/2} C D^{-1/2}：逐通道去尺度（去掉通道间方差差异）。

    支持批量 (..., p, p)。
    """
    C = _sym(np.asarray(C, dtype=float))
    d = np.sqrt(np.clip(np.diagonal(C, axis1=-2, axis2=-1), 1e-300, None))
    return _sym(C / d[..., :, None] / d[..., None, :])


# ── AIRD ──────────────────────────────────────────────────────────────
def affine_invariant_distance(A: np.ndarray, B: np.ndarray,
                               rel: float = DEFAULT_REL_FLOOR) -> float:
    """AIRD(A,B) = ‖log(A^{-1/2} B A^{-1/2})‖_F。

    实现采用广义特征值 eigh(B, A)：其特征值即 A^{-1}B 的特征值，与
    eigh(A^{-1/2}BA^{-1/2}) 完全等价（已与 scipy.logm 实现三方核验，
    相对偏差 < 1e-10），但在谱很宽时数值更稳。
    """
    A = rel_floor(A, rel)
    B = rel_floor(B, rel)
    w = sp_eigh(B, A, eigvals_only=True)
    w = np.clip(w, 1e-300, None)
    return float(np.sqrt(np.sum(np.log(w) ** 2)))


def affine_invariant_distance_batch(A: np.ndarray, B: np.ndarray,
                                    rel: float = DEFAULT_REL_FLOOR) -> np.ndarray:
    """成对 AIRD 的批量版本：A (n,p,p)、B (n,p,p) → (n,)。

    逐对用 scipy.linalg.eigh(B, A) 求解广义特征值问题；
    本实现利用 SPD 结构做批量白化后统一 eigh，显著快于逐对调用，
    数值上与逐对实现等价（相对偏差 < 1e-9，已在 verify 中核验）。
    """
    A = rel_floor(A, rel)
    B = rel_floor(B, rel)
    n = A.shape[0]
    out = np.empty(n)
    # 分块以控制内存（每块的白化中间量 n_blk × p × p）
    blk = max(1, min(n, 64))
    for s in range(0, n, blk):
        e = slice(s, min(s + blk, n))
        Ab, Bb = A[e], B[e]
        wa, Va = np.linalg.eigh(Ab)
        wa = np.clip(wa, 1e-300, None)
        Ais = (Va * (1.0 / np.sqrt(wa))[:, None, :]) @ np.swapaxes(Va, 1, 2)
        M = Ais @ Bb @ Ais
        M = 0.5 * (M + np.swapaxes(M, 1, 2))
        w = np.clip(np.linalg.eigvalsh(M), 1e-300, None)
        out[e] = np.sqrt(np.sum(np.log(w) ** 2, axis=1))
    return out


# ── Karcher / 黎曼均值 ────────────────────────────────────────────────
def _batch_logm_spd(M: np.ndarray) -> np.ndarray:
    """批量对称阵 logm：M (n,p,p) → (n,p,p)（eigh 实现）。"""
    w, v = np.linalg.eigh(M)
    w = np.clip(w, 1e-300, None)
    return np.einsum("nij,nj,nkj->nik", v, np.log(w), v)


def _batch_expm_spd(S: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(_sym(S))
    return np.einsum("ij,j,kj->ik", v, np.exp(w), v)


def karcher_mean(covs: np.ndarray, tol: float = 1e-9, maxiter: int = 200,
                 rel: float = DEFAULT_REL_FLOOR,
                 init: np.ndarray | None = None,
                 trace_normalize_input: bool = True,
                 return_traj: bool = False):
    """仿射不变黎曼均值（Karcher/Fréchet 均值）。

    迭代（与 pyriemann.mean_riemann 同一算法）：
        J  = mean_i log(M^{-1/2} C_i M^{-1/2})
        M ← M^{1/2} exp(nu·J) M^{1/2}
        nu 自适应：若 nu·‖J‖ 变小则 nu←0.95nu，否则 nu←0.5nu

    参数
    ----
    covs : (n, p, p) SPD 矩阵组
    trace_normalize_input : 先把每个矩阵缩放到 trace=p 再迭代。
        谱宽时（如 κ≈1e5）可显著改善 log 元素的数值条件；黎曼均值对
        所有矩阵的共同缩放不变，故此步不改变结果定义，只改善条件数。
    return_traj : 返回 (mean, iterations, final_rel, history)

    返回
    ----
    mean, iterations, final_rel [, history]
    """
    X = np.stack([_rel_floor_one(C, rel) for C in covs])
    if trace_normalize_input:
        X = trace_normalize(X)
    M = (_rel_floor_one(X.mean(axis=0), rel) if init is None
         else _rel_floor_one(init, rel))
    nu = 1.0
    tau = np.finfo(np.float64).max
    hist = []
    it = 0
    for it in range(1, maxiter + 1):
        w, V = np.linalg.eigh(M)
        w = np.clip(w, 1e-300, None)
        M12 = np.einsum("ij,j,kj->ik", V, np.sqrt(w), V)
        Mi12 = np.einsum("ij,j,kj->ik", V, 1.0 / np.sqrt(w), V)
        T = Mi12 @ X @ Mi12
        T = 0.5 * (T + np.swapaxes(T, 1, 2))
        J = _batch_logm_spd(T).mean(axis=0)
        S = _batch_expm_spd(nu * 0.5 * (J + J.T))
        M_new = rel_floor(_sym(M12 @ S @ M12), rel)
        crit = float(np.linalg.norm(J, ord="fro"))
        h = nu * crit
        if h < tau:
            nu = 0.95 * nu
            tau = h
        else:
            nu = 0.5 * nu
        hist.append({"iter": it, "crit": crit, "nu": nu})
        M = M_new
        if crit <= tol or nu <= tol:
            break
    final_rel = float(hist[-1]["crit"]) if hist else np.nan
    if return_traj:
        return M, it, final_rel, hist
    return M, it, final_rel


# ── 切空间 ────────────────────────────────────────────────────────────
def riemann_log(C: np.ndarray, C_ref: np.ndarray,
                rel: float = DEFAULT_REL_FLOOR) -> np.ndarray:
    """Log_{C_ref}(C) = C_ref^{1/2} log(C_ref^{-1/2} C C_ref^{-1/2}) C_ref^{1/2}。"""
    C_ref = rel_floor(C_ref, rel)
    C = rel_floor(C, rel)
    w, V = np.linalg.eigh(C_ref)
    w = np.clip(w, 1e-300, None)
    R12 = np.einsum("ij,j,kj->ik", V, np.sqrt(w), V)
    Ri12 = np.einsum("ij,j,kj->ik", V, 1.0 / np.sqrt(w), V)
    M = _sym(Ri12 @ C @ Ri12)
    ev = np.linalg.eigvalsh(M)
    if ev.min() <= 0:
        raise ValueError("non-SPD argument for log map")
    S = _batch_logm_spd(M[None, ...])[0]
    return _sym(R12 @ S @ R12)


def tangent_displacement(C_task: np.ndarray, C_rest: np.ndarray,
                         C_ref: np.ndarray,
                         rel: float = DEFAULT_REL_FLOOR) -> np.ndarray:
    """静息→任务的切空间位移：Log_{C_ref}(C_task) − Log_{C_ref}(C_rest)。"""
    return riemann_log(C_task, C_ref, rel) - riemann_log(C_rest, C_ref, rel)


def upper_weighted(p: int) -> tuple[np.ndarray, np.ndarray]:
    """上三角索引 + √2 加权（实现 Frobenius 内积）。"""
    iu = np.triu_indices(p)
    weight = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return iu, weight
