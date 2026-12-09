# -*- coding: utf-8 -*-
r"""
utils.py — HBN-课题2 通用工具函数

模块：
    setup_logging       — 统一日志（控制台 + 文件）
    load_participants   — 跨 release 合并 participants.tsv
    load_merged_features — 跨 release 合并 <task>_features_R*.npz
    align_to_participants — 按 participants 过滤并（年龄/任务可用性等）
    regularize_spd      — SPD 矩阵轻量正则化（防 eigvalsh ≤ 0）
    affine_invariant_distance — AIRD 黎曼距离
    tangent_space_mapping   — SPD → tangent space（Fisher-Geodesic）
    compute_partial_corr    — 偏相关（pingouin 优先 / 自实现 fallback）
    fdr_correction     — Benjamini-Hochberg FDR
    bootstrap_ci       — 自助法置信区间
    permutation_test   — 简单置换检验
    compute_auc_ci     — ROC AUC 的 bootstrap CI
"""
from __future__ import annotations
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import eigvalsh, sqrtm, logm, expm

from config import (
    BAND_ORDER, CBCL_VARS, DATA_ROOT, FEATURE_DIR, REST_TASK, SEQ6_TASK,
    SEQ8_TASK, RELEASES, RELEASES_WITH_TASK, LOG_DIR, ANALYSIS_DIR,
    MATRIX_FLAVOR, REL_FLOOR,
)

# ── Logging ─────────────────────────────────────────────────────────────────

def setup_logging(name: str = "hbn2", to_file: bool = True) -> logging.Logger:
    """统一 logger：控制台 INFO，文件 DEBUG，按日期/时间戳。"""
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if to_file:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fh = logging.FileHandler(LOG_DIR / f"{name}_{stamp}.log", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.info(f"Log file: {fh.baseFilename}")

    return logger


# ── Participants ─────────────────────────────────────────────────────────────

def load_participants() -> pd.DataFrame:
    """跨 release 合并 participants.tsv。

    每行 = 一个被试。包含：participant_id, age, sex, release, source_release,
    RestingState, seqLearning6target, seqLearning8target, surroundSupp_1/2,
    symbolSearch, p_factor, attention, internalizing, externalizing 等。
    """
    rows = []
    for r, info in RELEASES.items():
        rel = DATA_ROOT / f"HBN-Release{r}-{info['dataset']}"
        pt = rel / "participants.tsv"
        if not pt.exists():
            continue
        df = pd.read_csv(pt, sep="\t")
        df["source_release"] = r
        rows.append(df)
    if not rows:
        raise RuntimeError(
            f"No participants.tsv found under {DATA_ROOT}. "
            f"检查 DATA_ROOT 是否正确，或确认每个 HBN-ReleaseN-ds*/ 下有 participants.tsv。"
        )
    df = pd.concat(rows, ignore_index=True)
    df["participant_id"] = df["participant_id"].astype(str)
    return df


def _availability_ok(row: pd.Series, task_col: str) -> bool:
    """检查任务列值是否为 'available'。"""
    if task_col not in row.index:
        return False
    v = row[task_col]
    if isinstance(v, str):
        return v.strip().lower() == "available"
    return False


def align_to_participants(feat: dict, participants: pd.DataFrame,
                          task: str | None = None,
                          require_task: bool = False) -> dict:
    """把特征 dict 与 participants 对齐：保留有完整元数据/CBCL 的被试。

    参数：
        feat:           npz 加载后的 dict，含 subject_ids/covmats/ages/sexes/...
        participants:   load_participants() 的输出
        task:           任务名（如 'RestingState'），用于 require_task 过滤
        require_task:   是否要求被试的 participants.tsv 里 task 列 = 'available'

    返回：
        新的 dict，covmats/subject_ids/ages/sexes/releases/CBCL 均同步过滤
    """
    meta = participants.set_index("participant_id")
    sids = feat["subject_ids"]
    keep_mask = np.array([sid in meta.index for sid in sids])

    if require_task and task is not None:
        col_map = {
            REST_TASK: "RestingState",
            SEQ6_TASK: "seqLearning6target",
            SEQ8_TASK: "seqLearning8target",
            "symbolSearch": "symbolSearch",
            "surroundSupp_run-1": "surroundSupp_1",
            "surroundSupp_run-2": "surroundSupp_2",
        }
        col = col_map.get(task, task)
        if col in meta.columns:
            avail = meta[col].astype(str).str.strip().str.lower() == "available"
            avail_set = set(avail[avail].index)
            extra_mask = np.array([sid in avail_set for sid in sids])
            keep_mask &= extra_mask

    n_sub = len(sids)
    new = {}
    for k, v in feat.items():
        if isinstance(v, np.ndarray) and v.shape[0] == n_sub:
            new[k] = v[keep_mask]
        else:
            new[k] = v

    # 从 participants 同步 CBCL 与 release
    if "p_factor" not in new:
        for v in CBCL_VARS:
            new[v] = np.full(keep_mask.sum(), np.nan)
    new_sids = new["subject_ids"]
    for i, sid in enumerate(new_sids):
        if sid not in meta.index:
            continue
        row = meta.loc[sid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        for col in CBCL_VARS:
            if col in row.index:
                try:
                    new[col][i] = float(row[col])
                except (TypeError, ValueError):
                    pass
        if "ages" in new and "age" in row.index:
            try:
                new["ages"][i] = float(row["age"])
            except (TypeError, ValueError):
                pass
    return new


# ── Feature loading ────────────────────────────────────────────────────────

def load_merged_features(task: str, releases: list[int] | None = None) -> dict:
    """加载 <task>_features_R*.npz 并合并。

    输入文件命名约定：<task>_features_R1.npz, ..., <task>_features_R10.npz
    每个文件含 covmats/subject_ids/ages/sexes/band_names，可选 CBCL。
    """
    if releases is None:
        releases = RELEASES_WITH_TASK if task in (SEQ6_TASK, SEQ8_TASK) else list(RELEASES.keys())
    rows_cov, rows_sid, rows_age, rows_sex, rows_rel = [], [], [], [], []
    cbcl_data = {v: [] for v in CBCL_VARS}

    for r in releases:
        path = FEATURE_DIR / f"{task}_features_R{r}.npz"
        if not path.exists():
            continue
        d = np.load(path, allow_pickle=True)
        files = d.files
        n = len(d["subject_ids"])
        rows_cov.append(d["covmats"])
        rows_sid.append(d["subject_ids"])
        if "ages" in files:
            rows_age.append(d["ages"])
        else:
            rows_age.append(np.full(n, np.nan))
        if "sexes" in files:
            rows_sex.append(d["sexes"])
        else:
            rows_sex.append(np.array(["n/a"] * n, dtype=object))
        rel = np.full(n, float(r))
        rows_rel.append(rel)
        for v in CBCL_VARS:
            if v in files:
                cbcl_data[v].append(d[v])
            else:
                cbcl_data[v].append(np.full(n, np.nan))

    if not rows_cov:
        raise FileNotFoundError(
            f"未找到 {task} 的特征文件。检查 {FEATURE_DIR} 下是否有 "
            f"{task}_features_R{{1..10}}.npz"
        )

    out = {
        "covmats": np.concatenate(rows_cov, axis=0),
        "subject_ids": np.concatenate(rows_sid, axis=0),
        "ages": np.concatenate(rows_age, axis=0),
        "sexes": np.concatenate(rows_sex, axis=0),
        "releases": np.concatenate(rows_rel, axis=0),
        "band_names": np.array(BAND_ORDER),
    }
    for v in CBCL_VARS:
        out[v] = np.concatenate(cbcl_data[v], axis=0)
    return out


# ── Riemannian tools ───────────────────────────────────────────────────────

def regularize_spd(mat: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """SPD 矩阵轻量正则化：保证最小特征值 ≥ eps。"""
    mat = 0.5 * (mat + mat.T)
    eigs = eigvalsh(mat)
    min_eig = eigs.min()
    if min_eig <= eps:
        mat = mat + (eps - min_eig + eps) * np.eye(mat.shape[0])
    return mat


def apply_flavor(cov: np.ndarray, flavor: str | None = None) -> np.ndarray:
    """把协方差矩阵变换到指定度量口径（审稿第二轮 N1）。支持批量 (..., p, p)。

    corr      相关矩阵 D^{-1/2} C D^{-1/2}：逐通道去尺度。主分析口径，
              MSS 只反映连接结构变化，与总功率无关。
    tracenorm trace 归一化：只去掉全局功率，保留通道间相对功率。
    nofloor   原始协方差（仅施加相对地板）。
    legacy    原管线绝对地板（V² 单位 1e-7），仅作对照。
    """
    from utils_geom import to_correlation, trace_normalize, rel_floor

    flavor = flavor or MATRIX_FLAVOR
    C = np.asarray(cov, dtype=float)
    if flavor == "corr":
        return to_correlation(C)
    if flavor == "tracenorm":
        return trace_normalize(C)
    if flavor == "nofloor":
        return rel_floor(C, REL_FLOOR)
    if flavor == "legacy":
        out = np.empty_like(C)
        flat = C.reshape(-1, C.shape[-2], C.shape[-1])
        oflat = out.reshape(-1, C.shape[-2], C.shape[-1])
        for i, m in enumerate(flat):
            oflat[i] = regularize_spd(m, eps=1e-7)
        return out
    raise ValueError(f"unknown matrix flavor: {flavor}")


def affine_invariant_distance(A: np.ndarray, B: np.ndarray) -> float:
    """AIRD(A, B) = sqrt(sum(log(eig(A^-1 B))^2))。

    实现改为广义特征值 eigvalsh(A, B)（谱宽时数值更稳），并施加相对地板
    eps = REL_FLOOR × trace/n（单位无关）。与旧实现（绝对 eps + 白化）
    在同一矩阵上数值等价（相对偏差 < 1e-10）。
    """
    from utils_geom import rel_floor
    A = rel_floor(np.asarray(A, dtype=float), REL_FLOOR)
    B = rel_floor(np.asarray(B, dtype=float), REL_FLOOR)
    eigs = eigvalsh(A, B)
    eigs = np.clip(eigs, 1e-300, None)
    return float(np.sqrt(np.sum(np.log(eigs) ** 2)))


def affine_invariant_distance_batch(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """成对 AIRD 的批量版本：A (n,p,p)、B (n,p,p) → (n,)。

    数值上与逐对 affine_invariant_distance 等价（相对偏差 < 1e-9），
    但显著更快（避免 n 次 scipy 广义特征值求解）。
    """
    from utils_geom import affine_invariant_distance_batch as _b
    return _b(np.asarray(A, dtype=float), np.asarray(B, dtype=float), REL_FLOOR)


def inv_sqrtm(mat: np.ndarray) -> np.ndarray:
    """矩阵的逆平方根。"""
    mat = regularize_spd(mat)
    eigs, vecs = np.linalg.eigh(mat)
    eigs = np.clip(eigs, 1e-15, None)
    return (vecs / np.sqrt(eigs)) @ vecs.T


def tangent_space_mapping(covmats: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """把 SPD 矩阵投影到参考点的切空间（Fisher-Geodesic）。

    covmats: (n, p, p)，ref: (p, p)
    返回：上三角展平后的 (n, p*(p+1)/2)

    注意：此处返回的是规范 log（M^{-1/2} C M^{-1/2} 的对数）的上三角，
    与原管线一致；真正的黎曼对数 Log_ref(C) = ref^{1/2} log(...) ref^{1/2}
    由调用方在需要时共轭回去（见 step19.riemlog_flat）。
    """
    n, p, _ = covmats.shape
    ref_inv_sqrt = inv_sqrtm(ref)
    log_mats = np.zeros((n, p, p))
    for i in range(n):
        M = ref_inv_sqrt @ regularize_spd(covmats[i]) @ ref_inv_sqrt
        log_mats[i] = _safe_logm(M)
    # 上三角展开
    iu = np.triu_indices(p)
    return log_mats[:, iu[0], iu[1]]


def _safe_logm(mat: np.ndarray) -> np.ndarray:
    """数值稳定的 logm：对角分解优先，失败回退 scipy.logm。"""
    import warnings
    try:
        w, v = np.linalg.eigh(mat)
        w = np.clip(w, 1e-15, None)
        return (v * np.log(w)) @ v.T
    except Exception:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                return np.real(logm(mat))
            except Exception:
                return np.zeros_like(mat)


def _safe_expm(mat: np.ndarray) -> np.ndarray:
    """数值稳定的 expm。"""
    import warnings
    try:
        w, v = np.linalg.eigh(0.5 * (mat + mat.T))
        return (v * np.exp(w)) @ v.T
    except Exception:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                return np.real(expm(mat))
            except Exception:
                return np.eye(mat.shape[0])


def geometric_mean(covmats: np.ndarray, max_iter: int = 200, tol: float = 1e-9,
                  eps: float | None = None) -> np.ndarray:
    """SPD 矩阵的仿射不变黎曼均值（Karcher / Fréchet 均值）。

    规范迭代：
        J  = mean_i log( M^{-1/2} C_i M^{-1/2} )
        M ← M^{1/2} exp(nu·J) M^{1/2}

    修正记录（审稿第二轮）：旧实现写成
        mean_sqrt @ _safe_expm(s) @ inv(mean_sqrt) = M^{-1/2} exp(s) M^{+1/2}
    两侧的夹心顺序相反（相似变换而非合同变换），不是该迭代的不动点，
    标量情形呈 2-周期振荡，50 轮不收敛且 C_ref 出现负特征值。

    现实现与 pyriemann.geometry.mean.mean_riemann 算法一致（自适应步长
    nu 回退），并用批量 eigh 提速；数值一致性相对偏差 < 1e-9。
    """
    from utils_geom import karcher_mean
    covmats = np.asarray(covmats, dtype=float)
    if covmats.ndim == 2:
        covmats = covmats[None]
    mean, _, _ = karcher_mean(covmats, tol=tol, maxiter=max_iter,
                              rel=REL_FLOOR if eps is None else eps)
    return mean


def geometric_mean_traj(covmats: np.ndarray, max_iter: int = 200,
                        tol: float = 1e-9) -> tuple[np.ndarray, int, float, list]:
    """同 geometric_mean，但额外返回迭代数、末次残差与收敛轨迹（诊断用）。"""
    from utils_geom import karcher_mean
    covmats = np.asarray(covmats, dtype=float)
    if covmats.ndim == 2:
        covmats = covmats[None]
    return karcher_mean(covmats, tol=tol, maxiter=max_iter, rel=REL_FLOOR,
                        return_traj=True)


# ── Statistics ──────────────────────────────────────────────────────────────

def fdr_correction(pvals: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg FDR。返回 (rejected, adj_pvals)。"""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * n / (np.arange(n) + 1)
    # 保证单调
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    out = np.empty_like(adj)
    out[order] = adj
    rej = out < alpha
    return rej, out


def bootstrap_ci(x: np.ndarray, statistic=np.mean, n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 42) -> tuple[float, float, float]:
    """Bootstrap 置信区间 + 点估计。"""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return np.nan, np.nan, np.nan
    point = statistic(x)
    boots = np.array([statistic(rng.choice(x, size=n, replace=True)) for _ in range(n_boot)])
    lo = float(np.percentile(boots, 100 * alpha / 2))
    hi = float(np.percentile(boots, 100 * (1 - alpha / 2)))
    return point, lo, hi


def compute_auc_ci(y_true: np.ndarray, y_score: np.ndarray,
                   n_boot: int = 2000, alpha: float = 0.05, seed: int = 42):
    """ROC AUC + DeLong-like bootstrap CI。"""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    point = roc_auc_score(y_true, y_score)
    n = len(y_true)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            boots[i] = point
        else:
            boots[i] = roc_auc_score(y_true[idx], y_score[idx])
    lo = float(np.percentile(boots, 100 * alpha / 2))
    hi = float(np.percentile(boots, 100 * (1 - alpha / 2)))
    return float(point), lo, hi


def compute_partial_corr(x: np.ndarray, y: np.ndarray, covars: np.ndarray):
    """偏相关。优先 pingouin，否则 scipy 自实现。"""
    try:
        import pingouin as pg
        df = pd.DataFrame({"x": x, "y": y})
        for i, c in enumerate(covars.T):
            df[f"c{i}"] = c
        r = pg.partial_corr(df, x="x", y="y", covar=[f"c{i}" for i in range(covars.shape[1])])
        return float(r["r"].iloc[0]), float(r["p-val"].iloc[0])
    except Exception:
        # 残差化后 t 检验：自由度扣协变量数（df = n - k - 2，与 pingouin 一致）。
        # 修订（2026-12-09，执行清单 2.2）：旧版直接 pearsonr（df = n-2，未扣 k）。
        from numpy.linalg import lstsq
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        covars = np.asarray(covars, dtype=float)
        if covars.ndim == 1:
            covars = covars.reshape(-1, 1)
        Xc = np.column_stack([np.ones_like(x), covars])
        rx = x - Xc @ lstsq(Xc, x, rcond=None)[0]
        ry = y - Xc @ lstsq(Xc, y, rcond=None)[0]
        r = float(np.corrcoef(rx, ry)[0, 1])
        dfree = len(x) - covars.shape[1] - 2
        if not np.isfinite(r) or dfree <= 0:
            return r, float("nan")
        t = r * np.sqrt(dfree / (1.0 - r * r))
        p = float(2.0 * stats.t.sf(abs(t), dfree))
        return r, p


def permutation_test(x: np.ndarray, y: np.ndarray, statistic=np.mean,
                     n_perm: int = 5000, seed: int = 42) -> tuple[float, float]:
    """两组独立样本的置换检验：返回 (observed_diff, p_value)。"""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    obs = statistic(x) - statistic(y)
    pooled = np.concatenate([x, y])
    nx = len(x)
    count = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        d = statistic(pooled[:nx]) - statistic(pooled[nx:])
        if abs(d) >= abs(obs):
            count += 1
    return float(obs), float((count + 1) / (n_perm + 1))


def fit_gam(y: np.ndarray, x: np.ndarray, n_splines: int = 5, alpha: float = 0.05):
    """拟合 GAM（statsmodels GLMGam，B-spline 含截距）。失败时 fallback 到线性回归。

    返回：F-stat, p-value, edof, 拟合曲线 (x_grid, y_grid, ci_low, ci_high)。
    检验：y 中心化后对全部平滑系数做联合 F 检验（H0: 无 age 效应）；
    曲线 CI 为点预测的 Wald 带。
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    if len(x) < 10:
        return np.nan, np.nan, np.nan, (None, None, None, None)

    try:
        from statsmodels.gam.api import GLMGam, BSplines
        from scipy.stats import norm
        y_mean = float(y.mean())
        x_grid = np.linspace(x.min(), x.max(), 100)
        bs = BSplines(x, df=n_splines, degree=3, include_intercept=True)
        gam = GLMGam(y - y_mean, smoother=bs, alpha=alpha).fit()
        coef = np.asarray(gam.params, dtype=float)
        cov = np.asarray(gam.cov_params(), dtype=float)
        ft = gam.f_test(np.eye(len(coef)))
        F = float(np.squeeze(ft.fvalue))
        p = float(np.squeeze(ft.pvalue))
        edof = float(np.sum(gam.edf))
        # 预测与 CI：statsmodels 0.14 的 predict 不接受 smoother kwarg，
        # 直接用训练 smoother 的基变换（结点与训练一致）
        B = np.asarray(bs.transform(x_grid), dtype=float)
        y_hat = B @ coef + y_mean
        se = np.sqrt(np.einsum("ij,jk,ik->i", B, cov, B))
        z = float(norm.ppf(0.975))
        return F, p, edof, (x_grid, y_hat, y_hat - z * se, y_hat + z * se)
    except Exception:
        # Fallback: 线性回归
        from numpy.linalg import lstsq
        X = np.column_stack([np.ones_like(x), x])
        coef, _, _, _ = lstsq(X, y, rcond=None)
        y_hat = coef[0] + coef[1] * x
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        n = len(x)
        F = (r2 / 1) / ((1 - r2) / (n - 2)) if r2 < 1 else np.inf
        from scipy.stats import f as fdist
        p = float(1 - fdist.cdf(F, 1, n - 2))
        xg = np.linspace(x.min(), x.max(), 100)
        yg = coef[0] + coef[1] * xg
        return float(F), p, float(1.0), (xg, yg, yg, yg)