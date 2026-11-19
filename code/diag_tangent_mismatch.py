# -*- coding: utf-8 -*-
r"""diag_tangent_mismatch.py — 定位 mdc_cosine_revised（存储切向量路径）与
mdc_cosine_karcher（协方差直接重算路径）的 MDC 差异来源。

两条路径在数学上应完全等价（C_ref 已证位级一致）：
  revised 路径: tan_npz 差 → riemlog_flat 回填+共轭+加权 → cos
  karcher 路径: 协方差 → log(ref^{-1/2} C ref^{-1/2}) → 共轭差 → cos
本脚本逐步比对，定位第一步出现数值分歧的位置。
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import ANALYSIS_DIR, BAND_ORDER, REST_TASK
from utils import apply_flavor, inv_sqrtm, regularize_spd, _safe_logm

P = 128
IU = np.triu_indices(P)
WEIGHT = np.where(IU[0] == IU[1], 1.0, np.sqrt(2.0))
SEQ = sys.argv[1] if len(sys.argv) > 1 else "seq6"
BAND_IDX = BAND_ORDER.index("alpha")
N_CHK = 3


def main() -> None:
    d = np.load(ANALYSIS_DIR / f"tangent_vectors_{SEQ}.npz", allow_pickle=True)
    sids = np.asarray(d["subject_ids"])
    tan_r, tan_t = d["tan_rest"], d["tan_task"]
    c_ref = np.load(ANALYSIS_DIR / f"c_ref_per_band_{SEQ}.npz")["c_ref"][BAND_IDX]

    # 特征侧：只装 seq6 任务集的前 N_CHK 个被试所在 release
    from config import FEATURE_DIR, RELEASES, RELEASES_WITH_TASK
    from step19_revision_manifold import SEQ_TASK
    want = {s: i for i, s in enumerate(sids[:N_CHK])}
    covs_r, covs_t = [], []
    for task, bucket in ((REST_TASK, covs_r), (SEQ_TASK[SEQ], covs_t)):
        for r in (list(RELEASES.keys()) if task == REST_TASK else RELEASES_WITH_TASK):
            path = FEATURE_DIR / f"{task}_features_R{r}.npz"
            if not path.exists():
                continue
            with np.load(path, allow_pickle=True) as f:
                ids = np.asarray(f["subject_ids"])
                hit = np.array([sid in want for sid in ids])
                if not hit.any():
                    continue
                cov = apply_flavor(f["covmats"][hit])
                for sid, c in zip(ids[hit], cov):
                    bucket.append((want[sid], c[BAND_IDX]))
    covs_r = [c for _, c in sorted(covs_r)]
    covs_t = [c for _, c in sorted(covs_t)]

    ref_isqrt = inv_sqrtm(regularize_spd(c_ref))
    ev, V = np.linalg.eigh(regularize_spd(c_ref))
    Ch = (V * np.sqrt(np.clip(ev, 1e-15, None))) @ V.T

    print(f"== {SEQ} band={BAND_ORDER[BAND_IDX]} n_chk={N_CHK} ==")
    for i in range(N_CHK):
        # (a) 存储切向量行 vs 按 tangent_space_mapping 公式重算
        S_r_re = _safe_logm(ref_isqrt @ regularize_spd(covs_r[i]) @ ref_isqrt)
        S_t_re = _safe_logm(ref_isqrt @ regularize_spd(covs_t[i]) @ ref_isqrt)
        d_r = np.abs(S_r_re[IU] - tan_r[i, BAND_IDX, :]).max()
        d_t = np.abs(S_t_re[IU] - tan_t[i, BAND_IDX, :]).max()
        # (b) 切向量两条还原路径互比
        flat = tan_t[i, BAND_IDX, :] - tan_r[i, BAND_IDX, :]
        mats = np.zeros((P, P))
        mats[IU[0], IU[1]] = flat
        mats = mats + mats.T
        diag_pos = np.where(IU[0] == IU[1])[0]
        mats[IU[0][diag_pos], IU[1][diag_pos]] -= flat[diag_pos]
        T_a = (Ch @ mats @ Ch)[IU] * WEIGHT
        T_b = (Ch @ (S_t_re - S_r_re) @ Ch)[IU] * WEIGHT
        d_T = np.abs(T_a - T_b).max()
        print(f"sub{j if False else i} sid={sids[i]}  "
              f"|S_re-tan_rest|max={d_r:.3e}  |S_re-tan_task|max={d_t:.3e}  "
              f"|T_riemlog-T_direct|max={d_T:.3e}")


if __name__ == "__main__":
    main()
